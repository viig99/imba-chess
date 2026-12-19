from dataclasses import replace
from pathlib import Path

import pytest
import torch

from imba_chess.self_play.config import LearningConfig, load_config
from imba_chess.self_play.dataset import reconstruct
from tests.test_self_play import ENCODER, VOCAB, mate_game


def test_v3_changes_only_main_target():
    old = load_config("config/self_play_preference_v2.toml")
    new = load_config("config/self_play_preference_v3.toml")
    assert old.identifier == "c60136efeae96834af4d563b76f1d32f33a274b8896c318c2edb880fea4137d6"
    assert old.identifier != new.identifier
    assert new == replace(old, learning=replace(
        old.learning, value_search_mix=.25, value_future_mix=.5, value_future_plies=8))
    for kwargs in (dict(value_future_mix=-.1), dict(value_future_mix=float("nan")),
                   dict(value_future_mix=.6, value_search_mix=.5),
                   dict(value_future_plies=0), dict(value_future_plies=True)):
        with pytest.raises(ValueError, match="value_future"):
            LearningConfig(**kwargs)


def test_v3_perspective_prefix_terminal_and_policy():
    game = mate_game(prefix=["f2f3"])
    for t, wdl in zip(game["targets"], [[0,1,0], [1,0,0], [0,1,0]], strict=True):
        t["improved_wdl"] = wdl
        t["root_log_priors"] = [0.] * len(t["policy"])
        t["visits"][0] = 1
    game["targets"][1]["policy_training_weight"] = 0.
    def sample(v):
        return reconstruct(game, move_vocab=VOCAB, encoder=ENCODER, max_positions=128,
                           learning=load_config(f"config/self_play_preference_v{v}.toml").learning)
    old, new = sample(2), sample(3)
    assert old.pop("value_target")[2:] == [[0,.5,.5],[1,0,0],[0,.5,.5]]
    # Black sees a white loss, a draw and six terminal wins over eight steps.
    assert new.pop("value_target") == [[0,0,0], [0,0,0], [0,5/16,11/16],
                                      [15/16,1/16,0], [0,1/4,3/4]]
    assert new == old
    assert new["policy_eligible"] == [True, False, True]
    assert "auxiliary_value_target" not in new
    del game["targets"][1]["improved_wdl"]
    with pytest.raises(ValueError, match="improved_wdl"):
        sample(3)


def test_future_window_excludes_current_and_ninth():
    from imba_chess.self_play.dataset import _future_wdl
    targets = [{"improved_wdl": [0,1,0]} for _ in range(10)]
    for i in (0,9):
        targets[i]["improved_wdl"] = [1,0,0]
    targets[8]["improved_wdl"] = [0,0,1]
    assert _future_wdl(targets, 0, "improved_wdl", 8, [1,0,0]) == [0,7/8,1/8]
    assert _future_wdl(targets, 9, "improved_wdl", 8, [0,1,0]) == [0,1,0]


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import preference_v3 as c
    real_hash = c.file_hash
    monkeypatch.setattr(c, "file_hash", lambda p: "fixture" if p.name == "stockfish" else real_hash(p))
    monkeypatch.setattr(c, "SOURCE", tmp_path / "v2")
    monkeypatch.setattr(c, "OUT", tmp_path / "v3")
    c.OUT.mkdir()
    src = c.SOURCE / "rl"
    (src / "replay").mkdir(parents=True)
    (src / "stream").mkdir()
    (c.SOURCE / "STOP").touch()
    (src / "stream/consumer.json").write_text("{}")
    c.atomic_json(src / "replay/manifest.json", {"active": ["g"]})
    (src / "replay/s.parquet").write_bytes(b"replay")
    old = load_config(c.PREVIOUS)
    actor = src / "actor-001601.pt"
    path = src / "state-001601-collect-000067000.pt"
    state = dict(iteration=1601, phase="collect", halted=False, config_id=old.identifier,
                 actor=str(actor), best=str(actor), checkpoint=str(path))
    c.atomic_json(src / "state.json", state)
    from dataclasses import asdict
    settings = asdict(old.learning)
    del settings["value_future_mix"], settings["value_future_plies"]
    saved = dict(stage2_schema=1, progress=state, config_id=old.identifier, learning_config=settings,
                 steps=67000, ema_model={"w": torch.tensor([3.])}, optimizer={"step": 67000},
                 replay_active=["g"], replay_shards=["s.parquet"])
    torch.save(saved, path)
    torch.save(saved, actor)
    return c


def test_stockfish_gates_fork_and_preserves_state(campaign, monkeypatch):
    c = campaign
    games = 700
    calls = []
    def fake_run(script, *args):
        calls.append(script)
        if script == "run_stockfish_eval":
            assert args[args.index("--games") + 1] == 750
            assert args[args.index("--gumbel-simulations") + 1] == 512
            out = args[args.index("--out") + 1]
            c.atomic_json(out / "results.json", {"aggregate": {
                "games": games, "wins": 400, "draws": 150, "losses": games - 550,
                "batches": games // 50}})
    monkeypatch.setattr(c, "run", fake_run)
    with pytest.raises(RuntimeError, match="Stockfish"):
        c.prepare()
    assert not (c.OUT / "rl").exists()
    games = 750
    c.prepare()
    assert calls.count("run_stockfish_eval") == 2
    state = c.read(c.OUT / "rl/state.json")
    saved = torch.load(state["checkpoint"], weights_only=False)
    assert saved["progress"] == state
    assert saved["config_id"] == state["config_id"] == load_config(c.CONFIG).identifier
    assert saved["learning_config"]["value_future_mix"] == .5
    assert saved["steps"] == saved["optimizer"]["step"] == 67000
    assert saved["ema_model"]["w"].item() == 3
    assert Path(state["actor"]).parent == c.OUT / "rl"
    for file in ("replay/s.parquet", "stream/consumer.json"):
        assert not (c.OUT / "rl" / file).samefile(c.SOURCE / "rl" / file)
    assert c.read(c.SOURCE / "rl/state.json")["config_id"] == load_config(c.PREVIOUS).identifier


def test_reject_early_v2_stop(campaign):
    c = campaign
    state = c.SOURCE / "rl/state.json"
    c.atomic_json(state, dict(c.read(state), iteration=1600))
    with pytest.raises(ValueError, match="1601"):
        c.prepare()
    assert not (c.OUT / "rl").exists()


def test_v3_resume_schedule(campaign, monkeypatch):
    c = campaign
    state = c.OUT / "rl/state.json"
    cfg = load_config(c.CONFIG)
    def save(i):
        c.atomic_json(state, dict(iteration=i, phase="collect", halted=False,
                                  config_id=cfg.identifier, checkpoint="saved.pt"))
    save(1626)
    calls = []
    def fake_run(script, *args):
        calls.append(script)
        if script == "run_self_play":
            save(args[args.index("--max-iterations") + 1])
        elif script == "preference_gate":
            assert args[args.index("--baseline") + 1] == 1601
    monkeypatch.setattr(c, "run", fake_run)
    c.campaign()
    assert calls[:2] == ["extract_ema", "preference_gate"]
    assert calls.count("run_self_play") == 5
    assert calls.count("preference_gate") == 6
    assert calls.count("preference_v3") == 2
    assert c.read(state)["iteration"] == 1751


def test_extension_schedule_and_stop(campaign, monkeypatch):
    import extend_preference_v3 as extension

    c = campaign
    state = c.OUT / "rl/state.json"
    cfg = load_config(c.CONFIG)

    def save(i):
        c.atomic_json(state, dict(iteration=i, phase="collect", halted=False,
                                  config_id=cfg.identifier, checkpoint="saved.pt"))

    save(1751)
    matches, benchmarks, blocks = [], [], []
    monkeypatch.setattr(c, "evaluate", lambda *args: None)
    monkeypatch.setattr(c, "stockfish", lambda i, *args: benchmarks.append(i))
    monkeypatch.setattr(extension.subprocess, "run", lambda cmd, check: matches.append(cmd[-2:]))

    def train(end):
        blocks.append(end)
        save(end)

    monkeypatch.setattr(c, "campaign", train)
    (c.OUT / "STOP").touch()
    extension.extend()
    assert not (matches or benchmarks or blocks)
    (c.OUT / "STOP").unlink()
    extension.extend()
    assert blocks == [1851, 1951]
    assert matches == [["1851", "1751"], ["1951", "1851"], ["1951", "1751"]]
    assert benchmarks == [1751, 1951]


def test_resume_with_preserved_benchmark_config(campaign, monkeypatch):
    c = campaign
    config = Path(load_config(c.CONFIG).base_config)
    frozen = c.OUT / "original.toml"
    frozen.write_bytes(config.read_bytes())
    ema = c.OUT / "ema-001751.pt"
    ema.write_bytes(b"ema")
    dest = c.OUT / "sf2600-001751"
    identity = dict(ema=c.file_hash(ema), model_config=c.file_hash(config), stockfish="fixture")
    c.atomic_json(c.SOURCE / "sf2600-001601/inputs.json", identity)
    c.atomic_json(dest / "inputs.json", identity)
    c.atomic_json(dest / "manifest.json", {"config": str(frozen)})

    def fake_run(script, *args):
        assert args[args.index("--config") + 1] == frozen
        c.atomic_json(dest / "results.json", {"aggregate": {
            "games": 750, "wins": 380, "draws": 192, "losses": 178, "batches": 15}})

    monkeypatch.setattr(c, "run", fake_run)
    c.stockfish(1751, ema, config)
    frozen.write_bytes(b"changed")
    with pytest.raises(ValueError, match="original model config"):
        c.stockfish(1751, ema, config)
