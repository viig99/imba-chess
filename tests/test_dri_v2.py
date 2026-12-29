"""Exercises the actual collection, sparse replay and learner used by DRI-V2."""
from dataclasses import asdict, replace
import math
from types import SimpleNamespace

import chess
import pytest
import torch

from imba_chess.data.self_play_store import SelfPlayStore
from imba_chess.eval.batch_scheduler import WorkRequest
from imba_chess.self_play.config import CollectionConfig, LearningConfig, SelfPlayConfig, load_config
from imba_chess.self_play.dataset import collate_self_play, reconstruct
from imba_chess.self_play.losses import self_play_loss
from tests.test_self_play import ENCODER, VOCAB, ScriptRuntime, mate_game, mate_starts
from tests.test_self_play_workers import workers_for


def default():
    from scripts.run_self_play import DEFAULT_CONFIG
    return load_config(DEFAULT_CONFIG)


def test_dri_default_and_legacy_config_identity():
    cfg = default()
    old = load_config("config/self_play_preference_beta15.toml")
    assert cfg.identifier != old.identifier
    assert replace(cfg, learning=replace(cfg.learning, dri_v2=None)) == old
    assert cfg.learning.preference_beta == 15 and cfg.learning.auxiliary_value_weight == 0
    assert asdict(cfg.learning.dri_v2) == dict(
        coefficient=.25, odds=2., min_gap=.05, full_gap=.10, lag=25,
        simulations=64, min_ply=16, max_ply=478,
    )
    assert LearningConfig(**asdict(cfg.learning)) == cfg.learning
    assert old.identifier == "dc3728aff432852c656093b9aff0b3e9b667c477cbe0a8d07e3f2cd3a8229821"
    assert load_config("config/self_play_preference_v3.toml").identifier == (
        "94aa5f60ba2c1a47f9e80b1598b00d8abafc37bb1f4e375012df28a2fc675d4b"
    )
    assert load_config("config/self_play_legacy.toml").identifier == (
        "6a8dd405d6fe23f03b1f10eff62bed8fb091d08bd38aa1ae2a64a1b97d827be6"
    )


@pytest.mark.parametrize("field,value", [
    ("coefficient", float("nan")), ("coefficient", -1), ("odds", 1), ("odds", True),
    ("min_gap", 0), ("min_gap", .11), ("full_gap", 1.1), ("full_gap", float("inf")),
    ("lag", 0), ("lag", True), ("simulations", 0), ("min_ply", -1), ("max_ply", 1),
])
def test_dri_invalid_config(field, value):
    recipe = default().learning.dri_v2
    with pytest.raises(ValueError):
        replace(recipe, **{field: value})
    with pytest.raises(ValueError):
        LearningConfig(dri_v2=recipe)


def tagged_game():
    game = mate_game()
    for row in game["targets"]:
        row["improved_wdl"] = [.25, .5, .25]
        row["root_log_priors"] = [-2.] + [-4.] * (len(row["policy"])-1)
        row["policy"] = [0., 1.] + [0.] * (len(row["policy"])-2)
        row["visits"][1] = 1
        row["qvalues"][1] = .8
    first, second, fast, _ = game["targets"]
    for t in (first, second):
        a, b = t["legal_ids"][:2]
        t["dri_v2"] = dict(old=a, new=b, checks=[[.6, .5], [.55, .5]],
                           lag=25, simulations=64, reference="prior", evaluations=256)
    second["dri_v2"]["checks"][0] = [.54, .50]
    fast["policy_training_weight"] = 0.
    return game


def sample(game, active=True):
    learning = default().learning
    v = replace(learning.dri_v2, min_ply=0) if active else None
    return reconstruct(game, move_vocab=VOCAB, encoder=ENCODER, max_positions=128,
                       learning=replace(learning, dri_v2=v))


def _loss(batch, outputs):
    return self_play_loss(outputs, batch, auxiliary_value_weight=0.)


def test_dri_matches_squared_gap_gradients_with_packed_legal_rows():
    game = tagged_game()
    baseline, ranked = [collate_self_play([sample(game, v)]*2) for v in (False, True)]
    assert ranked["dri_weight"].tolist() == [.5, 0., 0., 0.] * 2
    assert ranked["policy_eligible"].sum() == 6
    n = ranked["total_tokens"]
    logits = torch.zeros(n, len(VOCAB))
    ids = ranked["supervised_indices"][[0, 4]]
    a, b = game["targets"][0]["legal_ids"][:2]
    logits[ids[0], a] = math.log(10)
    logits[ids[1], b] = math.log(3)  # Already past the requested margin.
    logits.requires_grad_()
    out = dict(logits=logits, value_logits=torch.randn(n, 3, requires_grad=True))
    ranked["dri_weight"].requires_grad_()
    old, new = _loss(baseline, out), _loss(ranked, out)
    for k in ("value_loss", "policy_loss", "policy_anchor_kl", "policy_expected_gain"):
        torch.testing.assert_close(old[k], new[k])
    extra = .25 * .5 * math.log(20)**2 / 2 / 6
    assert float(new["dri_loss"].detach()) == pytest.approx(extra)
    assert float(new["dri_active_fraction"]) == pytest.approx(1/6)
    delta = new["loss"] - old["loss"]
    assert float(delta.detach()) == pytest.approx(extra, abs=2e-6)
    delta.backward()
    expected = torch.zeros_like(logits)
    expected[ids[0], a] = .25 * .5 * math.log(20) / 6
    expected[ids[0], b] = -expected[ids[0], a]
    torch.testing.assert_close(logits.grad, expected)
    assert ranked["dri_weight"].grad is None and not out["value_logits"].grad.any()


def test_dri_old_replay_and_fast_turns_keep_the_base_loss():
    game = tagged_game()
    for t in game["targets"]:
        t.pop("dri_v2", None)
    for fast in (False, True):
        if fast:
            for t in game["targets"]:
                t["policy_training_weight"] = 0.
        baseline, ranked = [collate_self_play([sample(game, v)]) for v in (False, True)]
        n = ranked["total_tokens"]
        out = dict(logits=torch.randn(n, len(VOCAB)), value_logits=torch.randn(n, 3))
        old, new = _loss(baseline, out), _loss(ranked, out)
        assert torch.equal(old["loss"], new["loss"])
        assert new["dri_loss"] == 0 and new["dri_active_fraction"] == 0
    with pytest.raises(ValueError):
        collate_self_play([sample(game), sample(game, False)])


@pytest.mark.parametrize("key,value", [
    ("old", -1), ("new", -1), ("checks", [[.5, .0]]),
    ("checks", [[.75, .4], [float("nan"), .2]]), ("checks", [[1.2, .4], [.9, .2]]),
])
def test_dri_rejects_corrupt_or_misaligned_evidence(key, value):
    game = tagged_game()
    game["targets"][0]["dri_v2"][key] = value
    with pytest.raises(ValueError):
        sample(game)


class ReplyRuntime(ScriptRuntime):
    """Play a fixed mate but recommend a different move from the actor's favorite."""

    def __init__(self, model=None):
        self.model = model if model is not None else torch.nn.Linear(1, 1)
        self.device = torch.device("cpu")
        self.executors = {"tick": lambda payloads: [float(next(self.model.parameters()).detach().flatten()[0])
                                                   for _ in payloads]}

    def search(self, **kwargs):
        result = yield from super().search(**kwargs)
        n = len(result.legal_ids)
        j = result.legal_ids.index(result.move_id)
        # On the first move the suggested move differs even from the sampled move.
        new = (j + 1) % n if not kwargs["board"].move_stack else j
        old = (new + 1) % n
        return replace(result, policy=[float(i == new) for i in range(n)],
                       root_log_priors=[0. if i == old else -2. for i in range(n)],
                       visits=[int(i == new) for i in range(n)], improved_wdl=(0., 1., 0.))

    def search_batch(self, *, board, batch, owner, config, noise, rng, should_stop):
        assert noise == 0 and config.simulations == 64
        assert int(batch["prev_move_id"].flatten()[-1]) == VOCAB.encode(board.peek().uci())
        assert batch["game_id"] == [owner[1]]
        assert not should_stop()
        w = yield WorkRequest("tick", None)
        move = next(iter(board.legal_moves))
        return SimpleNamespace(
            legal_ids=[VOCAB.encode(move.uci())], visits=[64], simulations=64, neural_evaluations=63,
            improved_wdl=(w, .1, .9 - w),
        )


def _reply_loader(config, path, device):
    return ReplyRuntime(), 128


def _runtime(w):
    model = ReplyRuntime()
    with torch.no_grad():
        model.model.weight.fill_(w)
    return model


def _config(**kwargs):
    cfg = default()
    return SelfPlayConfig(
        collection=CollectionConfig(concurrent_games=4, fresh_games=4, **kwargs),
        search=replace(cfg.search, max_depth=1),
        learning=replace(cfg.learning, dri_v2=replace(cfg.learning.dri_v2, min_ply=0, lag=1)),
    )


def test_dri_worker_models_legality_and_deduplication(tmp_path):
    cfg = _config()
    starts, _ = mate_starts(tmp_path / "stream", cfg)
    store = SelfPlayStore(tmp_path / "replay", flush_games=1)
    prev = tmp_path / "prior.pt"
    torch.save({"model": _runtime(.4).model.state_dict()}, prev)
    args = dict(runtime=_runtime(.2), config=cfg, actor_id="actor", store=store,
                max_positions=128, start_sampler=starts, game_count=4, iteration=1,
                dri_reference=dict(actor_id="prior", path=str(prev)))
    with workers_for(tmp_path, cfg, loader=_reply_loader) as workers:
        metrics = workers.collect(**args)
    games = [store.read_game(gid) for gid in store.game_ids()]
    assert len(games) == 4
    assert all(g["prefix_moves"] + g["moves"] == ["f2f3", "e7e5", "g2g4", "d8h4"] for g in games)
    labeled = {g["takeover_ply"]+i: row for g in games for i, row in enumerate(g["targets"])
               if "dri_v2" in row}
    assert len(labeled) == metrics.counts["dri_checked"] == 4
    assert metrics.counts["dri_duplicates"] == 6
    assert labeled[0]["dri_v2"]["new"] != labeled[0]["move_id"]
    for ply, t in labeled.items():
        e = t["dri_v2"]
        assert e["reference"] == "prior"
        assert e["checks"][0] == pytest.approx([1. if ply == 3 else .25, .25])
        assert e["checks"][1] == pytest.approx([1. if ply == 3 else .45, .45])
        assert e["evaluations"] == (126 if ply == 3 else 252)
    assert metrics.counts["dri_supported"] == 1
    # A restarted phase must count all already published training prefixes.
    from imba_chess.self_play.collector import CollectionPhase
    phase = CollectionPhase(config=cfg, actor_id="actor", store=store, max_positions=128,
                            start_sampler=starts, iteration=1, skip_ids=store.seen)
    replayed = dict(games[0], game_id="duplicate")
    phase.active["duplicate"] = {}
    phase.done("duplicate", replayed)
    assert not any("dri_v2" in row for row in replayed["targets"])


def test_dri_visited_mate_proves_opponent_win():
    from imba_chess.self_play.dri import _reply_score
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        board.push_uci(uci)
    before = board.fen()
    result = SimpleNamespace(simulations=64, improved_wdl=(.9, 0., .1), visits=[1, 63],
                             legal_ids=[VOCAB.encode("d8h4"), VOCAB.encode("a7a6")])
    assert _reply_score(board, result, VOCAB.decode, 64) == 0.
    assert board.fen() == before
    result.visits = [0, 64]
    assert _reply_score(board, result, VOCAB.decode, 64) == .9
    with pytest.raises(ValueError):
        _reply_score(board, result, VOCAB.decode, 96)


def test_dri_runner_migrates_warms_up_and_recovers(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import sys
    import scripts.run_self_play as runner
    from imba_chess.self_play import runtime
    from tests.test_self_play import tiny_model

    cfg = _config()
    cfg = replace(cfg, learning=replace(cfg.learning, gradient_accumulation=1, reuse=1.))
    old = replace(cfg, learning=replace(cfg.learning, dri_v2=None))

    def loader(config, checkpoint, device):
        model = tiny_model(dropout=0.)
        # A random policy can already satisfy the only supported pair in this fixture.
        with torch.no_grad():
            for parameter in model.prediction_head.parameters():
                parameter.zero_()
        if Path(checkpoint).exists():
            model.load_state_dict(torch.load(checkpoint, weights_only=False)["model"])
        result = ReplyRuntime(model)
        result.executors = {"tick": lambda payloads: [.2] * len(payloads)}
        return result, 128

    monkeypatch.setattr(runner, "load_config", lambda path: old if str(path) == "beta" else cfg)
    monkeypatch.setattr(runner, "load_runtime", loader)
    monkeypatch.setattr(runtime, "load_runtime", loader)
    monkeypatch.setattr(runner, "load_seeds", lambda *args, **kw: [None] * 300)
    monkeypatch.setattr(runner, "StreamingStarts", lambda directory, config, **kwargs:
                        mate_starts(directory, config, per_bucket=64, **kwargs)[0])
    manifest = tmp_path / "seeds"
    manifest.write_text("fixture")
    out = tmp_path / "run"

    def run(n, *args):
        monkeypatch.setattr(sys, "argv", [
            "run_self_play.py", "--device", "cpu", "--collect-workers", "1",
            "--seeds", str(manifest), "--output", str(out), "--max-iterations", str(n),
            "--save-every", "2", *args,
        ])
        runner.main()
        return json.loads((out / "state.json").read_text())

    baseline = run(1, "--config", "beta", "--initialize", str(tmp_path / "weights.pt"))
    with pytest.raises(ValueError, match="configuration or seed manifest changed"):
        run(2, "--resume")
    switched = run(1, "--resume", "--previous-config", "beta")
    assert switched["actor_id"] == baseline["actor_id"]
    assert switched["dri_start"] == 1 and switched["dri_history"] == []
    assert torch.load(switched["checkpoint"], weights_only=False)["config_id"] == cfg.identifier
    warm = run(2, "--resume")
    assert warm["dri_history"][0]["actor_id"] == baseline["actor_id"]
    assert warm["dri_history"][0]["iteration"] == 1
    active = run(3, "--resume")
    assert active["dri_history"][0]["actor_id"] == warm["actor_id"]
    assert active["dri_history"][0]["iteration"] == 2
    events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert any(e.get("dri_warmup_remaining") == 1 for e in events)
    assert any(e.get("dri_supported", 0) > 0 for e in events if e["iteration"] == 2)
    assert any(e.get("dri_loss", 0) > 0 for e in events if e["iteration"] == 2)
    assert not any(e.get("dri_loss", 0) for e in events if e["iteration"] < 2)
    last = run(6, "--resume")
    files = list((out / "dri-actors").glob("actor-*.pt"))
    assert len(files) <= 2  # Current and retained checkpoint, never an unbounded archive.
    entry = last["dri_history"][0]
    snapshot = out / "dri-actors" / f'actor-{entry["sha256"]}.pt'
    assert snapshot in files
    snapshot.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="DRI-V2"):
        run(7, "--resume")
    snapshot.unlink()
    with pytest.raises(FileNotFoundError):
        run(7, "--resume")


def test_dri_exact_default_lag_and_rollover(tmp_path):
    from scripts.run_self_play import _remember_actor, _dri_reference

    recipe = default().learning.dri_v2
    model = torch.nn.Linear(1, 1)
    state = dict(iteration=2601, phase="collect", dri_start=2601, dri_history=[])
    for i in range(28):
        state.update(actor_id=f"raw-{i}", iteration=2601+i)
        ref = _dri_reference(state, tmp_path, recipe)
        if i < 25:
            assert ref is None
        else:
            assert ref["actor_id"] == f"raw-{i-25}"
            assert torch.load(ref["path"], weights_only=True)["model"]["weight"].item() == i - 25
        with torch.no_grad():
            model.weight.fill_(i)
        _remember_actor(state, tmp_path, recipe, model)
    assert len(state["dri_history"]) == 25
    state["dri_history"].pop(2)
    with pytest.raises(ValueError, match="history"):
        _dri_reference(state, tmp_path, recipe)


def test_dri_documented_king_example():
    import json
    from pathlib import Path
    from imba_chess.self_play.dri import evidence_weight

    data = json.loads(Path(".ael/evidence/dri-v2-2026-12-29.json").read_text())
    ex = data["worked_example"]
    board = chess.Board(ex["fen"])
    a, b = ex["actor_favorite"], ex["search_favorite"]
    assert board.is_check() and {board.san(m) for m in board.legal_moves} == {a, b}
    ids = [VOCAB.encode(board.parse_san(m).uci()) for m in (a, b)]
    p = [ex["actor_probabilities"][m] for m in (a, b)]
    target = [ex["search_probabilities"][m] for m in (a, b)]
    cfg = default().learning.dri_v2
    checks = [ex["expected_points_by_checkpoint"][str(i)] for i in (ex["start"], ex["start"]-cfg.lag)]
    row = dict(legal_ids=ids, root_log_priors=list(map(math.log, p)), policy=target,
               dri_v2=dict(old=ids[0], new=ids[1], lag=cfg.lag, simulations=cfg.simulations,
                           reference="2276", checks=[[check[b], check[a]] for check in checks]))
    w = evidence_weight(row, ex["ply"], cfg)
    assert w == 1
    assert 2 * cfg.coefficient * w * math.log(cfg.odds * p[0] / p[1]) == pytest.approx(
        ex["extra_gradient_difference_at_actor"], abs=1e-6
    )
    assert evidence_weight(row, cfg.min_ply-1, cfg) == 0
    assert evidence_weight(row, cfg.max_ply+1, cfg) == 0
    assert evidence_weight(row, ex["ply"], replace(cfg, lag=1)) == 0
    assert evidence_weight(row, ex["ply"], replace(cfg, simulations=32)) == 0
    assert evidence_weight(dict(row, policy_training_weight=0.), ex["ply"], cfg) == 0


@pytest.mark.extended
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training parity")
def test_dri_compiled_loss_and_gradients_match_eager():
    compiled = torch.compile(_loss, fullgraph=True, dynamic=True)
    for count in (1, 3):
        batch = collate_self_play([sample(tagged_game())] * count)
        n = batch["total_tokens"]
        logits = torch.zeros(n, len(VOCAB), device="cuda", requires_grad=True)
        values = torch.zeros(n, 3, device="cuda", requires_grad=True)
        outputs = dict(logits=logits, value_logits=values)
        a, b = _loss(batch, outputs), compiled(batch, outputs)
        for key in ("loss", "dri_loss", "dri_supported_fraction", "dri_active_fraction", "value_loss"):
            torch.testing.assert_close(a[key], b[key], atol=2e-6, rtol=1e-5)
        assert b["dri_loss"] > 0
        g = [torch.autograd.grad(x["loss"], (logits, values)) for x in (a, b)]
        torch.testing.assert_close(g[0], g[1], atol=2e-6, rtol=1e-5)
