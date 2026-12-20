"""Fixed-beta continuation keeps V3 replay, targets and checkpoint identity intact."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from imba_chess.data.self_play_store import atomic_json
from imba_chess.self_play.config import LearningConfig, load_config
from imba_chess.self_play.dataset import collate_self_play, reconstruct
from imba_chess.self_play.losses import self_play_loss
from tests.test_self_play import ENCODER, VOCAB, mate_game

V3 = "config/self_play_preference_v3.toml"
FIXED = "config/self_play_preference_beta15.toml"


@pytest.fixture
def continuation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import preference_beta15 as c

    old, new = load_config(V3), load_config(FIXED)
    assert old.identifier != new.identifier
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(c, "SOURCE", Path("old"))
    monkeypatch.setattr(c, "OUT", Path("new"))
    monkeypatch.setattr(c, "load_config", lambda p: old if p == c.PREVIOUS else new)
    src = c.SOURCE / "rl"
    (src / "stream").mkdir(parents=True)
    (src / "replay").mkdir()
    c.OUT.mkdir()
    (c.SOURCE / "STOP").touch()
    atomic_json(src / "stream/consumer.json", {"identity": "cursor"})
    atomic_json(src / "replay/manifest.json", {"active": ["game"]})
    (src / "replay/shard").write_bytes(b"unchanged")
    (src / "actor.pt").touch()
    (src / "best.pt").touch()
    state = {
        "iteration": c.START,
        "phase": "collect",
        "config_id": old.identifier,
        "halted": False,
        "actor": str(src / "actor.pt"),
        "best": str(src / "best.pt"),
        "stream_identity": "cursor",
        "checkpoint": str(src / "state.pt"),
    }
    atomic_json(src / "state.json", state)
    torch.save(
        {
            "progress": state,
            "stage2_schema": 1,
            "config_id": old.identifier,
            "replay_active": ["game"],
            "replay_shards": ["shard"],
            "learning_config": asdict(old.learning),
            "model": {"p": torch.ones(2)},
            "ema_model": {"p": torch.zeros(2)},
            "steps": 321,
            "scheduler": {"last_epoch": 321},
            "optimizer": {"moment": 42},
        },
        state["checkpoint"],
    )
    return c, old, new


def test_beta_handoff(continuation):
    c, old, new = continuation
    c.prepare()
    state = c.read(c.OUT / "rl/state.json")
    saved = torch.load(state["checkpoint"], weights_only=False)
    assert state == saved["progress"]
    assert saved["config_id"] == state["config_id"] == new.identifier
    assert saved["learning_config"]["preference_beta"] == 15
    assert saved["steps"] == saved["scheduler"]["last_epoch"] == 321
    assert saved["optimizer"]["moment"] == 42
    assert saved["model"]["p"].sum() == 2 and not saved["ema_model"]["p"].any()
    assert (c.OUT / "rl/replay/shard").read_bytes() == b"unchanged"
    assert c.read(c.OUT / "rl/stream/consumer.json") == {"identity": "cursor"}
    assert c.read(c.SOURCE / "rl/state.json")["config_id"] == old.identifier
    assert not torch.load(c.ema(c.START), weights_only=True)["model"]["p"].any()


def test_beta_rejects_early_transition(continuation):
    c, _, _ = continuation
    path = c.SOURCE / "rl/state.json"
    atomic_json(path, {**c.read(path), "iteration": c.START - 1})
    with pytest.raises(ValueError, match="paused"):
        c.prepare()
    assert not (c.OUT / "rl").exists()


def test_beta_schedule(continuation, monkeypatch):
    c, _, _ = continuation
    c.prepare()
    path = c.OUT / "rl/state.json"
    trained, matched, evaluated = [], [], []

    def run(script, *args):
        if script == "run_self_play":
            assert "--resume" in args and c.CONFIG in args
            end = args[args.index("--max-iterations") + 1]
            trained.append(end)
            atomic_json(path, {**c.read(path), "iteration": end})
        elif script == "extract_ema":
            Path(args[-1]).touch()
        elif script == "preference_gate":
            evaluated.append(args[args.index("--iteration") + 1])
        elif script == "preference_beta15":
            matched.append(args[-1])
        else:
            pytest.fail(script)

    monkeypatch.setattr(c, "run", run)
    sf = []
    monkeypatch.setattr(c, "stockfish", lambda i, *args: sf.append(i))
    c.campaign()
    assert trained == evaluated == [2136, 2151]
    assert set(matched) == {1601, 1951, 2051, 2126}
    assert sf == [2151]
    (c.OUT / "STOP").touch()
    c.campaign()
    assert sf == [2151]


def test_beta_config_is_the_only_change():
    old, new = load_config(V3), load_config(FIXED)
    assert (
        old.identifier
        == "94aa5f60ba2c1a47f9e80b1598b00d8abafc37bb1f4e375012df28a2fc675d4b"
    )
    assert old.learning.preference_beta == 10
    assert new == replace(old, learning=replace(old.learning, preference_beta=15))
    assert new.identifier != old.identifier
    for invalid in (0, -1, float("inf"), float("nan"), True, "15"):
        with pytest.raises(ValueError, match="preference_beta"):
            LearningConfig(preference_transfer=True, preference_beta=invalid)
    with pytest.raises(ValueError, match="preference_transfer"):
        LearningConfig(preference_beta=15)


def test_replay_applies_beta_only_to_quality():
    game = mate_game()
    for target in game["targets"]:
        target["improved_wdl"] = [0.25, 0.5, 0.25]
        target["root_log_priors"] = [0.0] * len(target["policy"])
        target["visits"][0] = 1
        target["qvalues"][0] = 0.8
    game["targets"][1]["policy_training_weight"] = 0.0
    old, new = [
        reconstruct(
            game,
            move_vocab=VOCAB,
            encoder=ENCODER,
            max_positions=128,
            learning=load_config(path).learning,
        )
        for path in (V3, FIXED)
    ]
    with pytest.raises(ValueError, match="mixed preference"):
        collate_self_play([old, new])
    baseline, batch = [collate_self_play([s]) for s in (old, new)]
    assert batch["preference_beta"] == 15
    for key in ("policy", "completed_q", "value_target", "policy_eligible"):
        torch.testing.assert_close(baseline[key], batch[key])
    rows = len(new["seq_token_id"])
    logits = torch.zeros(rows, int(batch["legal_ids"].max()) + 1)
    logits[batch["supervised_indices"], batch["legal_ids"][:, 0]] = 2.0
    out = {
        "logits": logits.requires_grad_(),
        "value_logits": torch.zeros(rows, 3, requires_grad=True),
    }

    def loss(b):
        return self_play_loss(out, b, auxiliary_value_weight=0)

    first, second = loss(baseline), loss(batch)
    assert first["policy_expected_gain"].item() > 0
    expected = first["loss"] - 2.5 * first["policy_expected_gain"]
    torch.testing.assert_close(second["loss"], expected)
    actual_grads = torch.autograd.grad(second["loss"], tuple(out.values()))
    expected_grads = torch.autograd.grad(expected, tuple(out.values()))
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want)
    assert not actual_grads[0][batch["supervised_indices"][1]].any()
