import json
import math
from pathlib import Path
import chess
import pytest
import torch

from imba_chess.data.board_state import BoardStateEncoder
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.data.self_play_store import SelfPlayStore
from imba_chess.eval.gumbel_search import GumbelConfig, GumbelResult
from imba_chess.eval.batch_scheduler import BatchScheduler, WorkRequest
from imba_chess.self_play.collector import play_game
from imba_chess.self_play.dataset import reconstruct, collate_self_play
from imba_chess.self_play.losses import self_play_loss
from imba_chess.self_play.seeds import Seed, source_split
from imba_chess.self_play.config import LearningConfig
from imba_chess.self_play.trainer import Stage2Trainer
from imba_chess.model import HSTUChessConfig, HSTUChessModel


VOCAB = MoveVocab.load("artifacts/move_vocab_static_uci.json")
ENCODER = BoardStateEncoder()


class ScriptRuntime:
    move_vocab = VOCAB
    encoder = ENCODER

    def search(self, *, board, **kwargs):
        yield WorkRequest("tick", None)
        uci = ["f2f3", "e7e5", "g2g4", "d8h4"][len(board.move_stack)]
        ids = [VOCAB.encode(m.uci()) for m in board.legal_moves]
        return GumbelResult(
            uci,
            VOCAB.encode(uci),
            ids,
            [1 / len(ids)] * len(ids),
            0.0,
            (0.0, 1.0, 0.0),
            [0] * len(ids),
            [0.0] * len(ids),
            1,
            1,
            0,
            0,
            1,
        )


def mate_game(gid="g", prefix=None):
    prefix = [] if prefix is None else prefix
    source = "train-source"
    while source_split(source) != "train":
        source += "x"
    seed = Seed("s", source, prefix, len(prefix), "train", "c")
    gen = play_game(
        seed=seed,
        game_id=gid,
        actor_id="a",
        runtime=ScriptRuntime(),
        search_config=GumbelConfig(simulations=1, max_depth=1),
        max_positions=128,
    )
    try:
        next(gen)
        while True:
            gen.send(None)
    except StopIteration as stop:
        return stop.value


def test_full_trajectory_alignment_and_prefix_mask():
    game = mate_game(prefix=["f2f3", "e7e5"])
    assert game["status"] == "completed" and game["outcome_white"] == -1
    sample = reconstruct(game, move_vocab=VOCAB, encoder=ENCODER, max_positions=128)
    assert sample["supervised_indices"] == [3, 4]
    assert sample["has_value_target"] == [False, False, False, True, True]
    assert sample["value_target"][3:] == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    assert sample["target_move_id"] == [-100] * 5
    batch = collate_self_play([sample, sample])
    assert batch["supervised_indices"].tolist() == [3, 4, 8, 9]
    assert (
        len(sample["seq_token_id"]) == 5
    )  # BOS + 4 pre-move boards, no terminal board


def test_limits_do_not_fabricate_outcomes():
    seed = Seed("s", "train-source", [], 0, source_split("train-source"), "c")
    gen = play_game(
        seed=seed,
        game_id="x",
        actor_id="a",
        runtime=ScriptRuntime(),
        search_config=GumbelConfig(),
        max_positions=2,
    )
    with pytest.raises(StopIteration) as exc:
        next(gen)
    assert exc.value.value["status"] == "unfinished"
    assert exc.value.value["outcome_white"] is None
    assert exc.value.value["targets"] == []
    gen = play_game(
        seed=seed,
        game_id="x",
        actor_id="a",
        runtime=ScriptRuntime(),
        search_config=GumbelConfig(max_depth=1),
        max_positions=128,
        max_game_plies=4,
    )
    try:
        next(gen)
        while True:
            gen.send(None)
    except StopIteration as exc:
        assert exc.value["status"] == "completed"  # mate before administrative cap


def test_replay_recovery_dedup_eviction(tmp_path):
    store = SelfPlayStore(tmp_path, window_positions=8, flush_games=1)
    for i in range(3):
        store.add(mate_game(str(i)))
    assert store.game_ids() == ["1", "2"]
    assert not store.add(mate_game("0"))
    assert store.read_game("1")["moves"] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    store.flush()  # A phase end publishes the manifest.
    (tmp_path / "orphan.tmp").write_text("bad")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["shards"].pop()
    manifest["active"] = ["1"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    recovered = SelfPlayStore(tmp_path, window_positions=8)
    assert recovered.game_ids() == ["1", "2"]
    assert not recovered.add(mate_game("2"))
    recovered.collect_garbage(pinned_shards=[])
    assert len(list(tmp_path.glob("shard-*.parquet"))) == 2
    # Collection forgets the shards it deletes; games of kept shards stay deduplicated.
    reopened = SelfPlayStore(tmp_path, window_positions=8)
    assert "0" not in reopened.seen and not reopened.add(mate_game("1"))
    assert [s["file"] for s in reopened.manifest["shards"]] == sorted(
        p.name for p in tmp_path.glob("shard-*.parquet"))


def test_automatic_flushes_leave_the_manifest_to_explicit_flushes(tmp_path):
    store = SelfPlayStore(tmp_path, window_positions=8, flush_games=1)
    store.add(mate_game("0"))
    store.flush()
    manifest = tmp_path / "manifest.json"
    published = manifest.read_bytes()
    for i in range(1, 4):
        store.add(mate_game(str(i)))
    # Every add wrote an fsynced shard, but only explicit flushes rewrite the index.
    assert len(list(tmp_path.glob("shard-*.parquet"))) == 4
    assert manifest.read_bytes() == published
    assert store.game_ids() == ["2", "3"]
    assert store.read_game("3")["game_id"] == "3"
    # A crash here loses no games: reopening indexes the unpublished shards and
    # trims to the same window.
    recovered = SelfPlayStore(tmp_path, window_positions=8)
    assert recovered.manifest == store.manifest
    assert not recovered.add(mate_game("1"))
    store.flush()
    assert json.loads(manifest.read_text()) == store.manifest


def test_garbage_collection_forgets_deleted_shards_but_keeps_pinned(tmp_path):
    store = SelfPlayStore(tmp_path, window_positions=4, flush_games=1)
    for i in range(4):
        store.add(mate_game(str(i)))
    assert store.game_ids() == ["3"]
    pinned = store.index["1"][0]
    store.collect_garbage(pinned_shards=[pinned])
    on_disk = sorted(p.name for p in tmp_path.glob("shard-*.parquet"))
    assert on_disk == sorted({pinned, store.index["3"][0]})
    # A pinned shard (a checkpoint's replay) keeps its games indexed for rollback and recovery.
    assert set(store.index) == store.seen == {"1", "3"}
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert sorted(s["file"] for s in manifest["shards"]) == on_disk
    # Shard numbers keep increasing although the manifest now lists fewer shards.
    store.add(mate_game("4"))
    assert store.index["4"][0].startswith("shard-00000004-")
    assert SelfPlayStore(tmp_path, window_positions=4).manifest["next_shard"] == 5


def test_writer_prunes_a_legacy_manifest_once(tmp_path):
    store = SelfPlayStore(tmp_path, window_positions=4, flush_games=1)
    for i in range(3):
        store.add(mate_game(str(i)))
    first = store.index["0"][0]
    store.flush()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    del manifest["next_shard"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / first).unlink()  # deleted by an older collector that kept its entry
    reader = SelfPlayStore(tmp_path, read_only=True)
    assert "0" in reader.seen and reader.manifest["next_shard"] == 3
    writer = SelfPlayStore(tmp_path, window_positions=4, flush_games=1)
    assert "0" not in writer.seen and "0" not in writer.index
    assert first not in {s["file"] for s in json.loads((tmp_path / "manifest.json").read_text())["shards"]}
    writer.add(mate_game("3"))
    writer.flush()
    assert writer.index["3"][0].startswith("shard-00000003-")
    (tmp_path / writer.index["3"][0]).unlink()  # the window's only game
    with pytest.raises(FileNotFoundError, match="active replay shard missing"):
        SelfPlayStore(tmp_path, window_positions=4)


def test_completion_order_option():
    def game(n):
        for _ in range(n):
            yield WorkRequest("tick", n)
        return [n]

    output = []
    BatchScheduler(
        game_factory=iter([("slow", game(5)), ("fast", game(1)), ("refill", game(1))]),
        executors={"tick": lambda ps: ps},
        concurrent_games=2,
        completion_order=True,
        on_game_done=lambda gid, r: output.append(gid),
        on_game_error=lambda *a: None,
    ).run()
    assert output == ["fast", "refill", "slow"]


def test_sparse_loss_by_hand_and_finite_gradients():
    logits = torch.tensor(
        [[900.0, 0.0, 0.0], [900.0, math.log(3), 0.0]], requires_grad=True
    )
    value = torch.zeros((2, 3), requires_grad=True)
    batch = dict(
        supervised_indices=torch.tensor([0, 1]),
        legal_ids=torch.tensor([[1, 2], [1, 0]]),
        legal_mask=torch.tensor([[True, True], [True, False]]),
        policy=torch.tensor([[0.25, 0.75], [1.0, 0.0]]),
        value_target=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    loss = self_play_loss(dict(logits=logits, value_logits=value), batch, auxiliary_value_weight=0.0)
    assert loss["policy_loss"].item() == pytest.approx(math.log(2) / 2)
    assert loss["value_loss"].item() == pytest.approx(math.log(3))
    assert loss["model_policy_entropy"].item() == pytest.approx(math.log(2) / 2)
    assert loss["policy_entropy"].item() == pytest.approx(
        -(0.25 * math.log(0.25) + 0.75 * math.log(0.75)) / 2
    )
    loss["loss"].backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(value.grad).all()
    assert logits.grad[:, 0].tolist() == [0, 0]
    torch.testing.assert_close(
        logits.grad, torch.tensor([[0.0, 0.125, -0.125], [0.0, 0.0, 0.0]])
    )
    # Draw logits must not affect conditional win/loss discrimination.
    for draw_logit in (0.0, 100.0):
        values = torch.tensor([[0.0, draw_logit, math.log(3)]]).repeat(2, 1)
        metrics = self_play_loss(dict(logits=logits, value_logits=values), batch, auxiliary_value_weight=0.0)
        assert metrics["decisive_positions"] == 1
        assert metrics["conditional_wl_accuracy"] == 1
        assert metrics["conditional_wl_loss"].item() == pytest.approx(-math.log(.75))
    batch["value_target"][:] = torch.tensor([0.0, 1.0, 0.0])
    metrics = self_play_loss(dict(logits=logits, value_logits=value), batch, auxiliary_value_weight=0.0)
    assert metrics["decisive_positions"] == 0
    assert metrics["conditional_wl_loss"] == 0  # No decisive samples; ignore this batch.


def tiny_model(**overrides):
    return HSTUChessModel(
        HSTUChessConfig(
            move_vocab_size=len(VOCAB),
            model_dim=16,
            linear_hidden_dim=4,
            attention_dim=4,
            num_heads=2,
            num_layers=1,
            max_position_embeddings=128,
            enable_value_head=True,
            **overrides,
        )
    )


def test_trainer_overfit_and_exact_resume(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    store = SelfPlayStore(tmp_path / "replay", flush_games=1)
    store.add(mate_game())
    model = tiny_model()
    config = LearningConfig(auxiliary_value_weight=0.0, lr=0.01)

    def trainer(model):
        return Stage2Trainer(
            model=model,
            config=config,
            move_vocab=VOCAB,
            encoder=ENCODER,
            device=torch.device("cpu"),
            max_positions=128,
        )

    a = trainer(model)
    a.begin_phase(store)
    records = []
    a.train(store, exposure_budget=80, on_step=records.append)
    assert records[-1]["loss"] < records[0]["loss"] * 0.8
    a.checkpoint(
        tmp_path / "state.pt", progress={"phase": "train"}, store=store, config_id="cfg"
    )
    a.train(store, exposure_budget=88)
    b = trainer(tiny_model())
    assert b.resume(tmp_path / "state.pt", store=store, config_id="cfg") == {
        "phase": "train"
    }
    b.train(store, exposure_budget=88)
    assert a.exposures == b.exposures == 88
    for x, y in zip(a.model.parameters(), b.model.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_paired_evaluation_gates():
    from imba_chess.self_play.evaluation import paired_interval, decision

    rows = [
        dict(
            pair=i,
            candidate_white=white,
            status="completed",
            outcome_white=1 if white else -1,
        )
        for i in range(5)
        for white in (True, False)
    ]
    interval = paired_interval(rows, pairs=5, samples=100)
    assert interval["score"] == interval["lower"] == interval["upper"] == 1
    assert decision(interval, interval) == "promote"
    assert decision({"upper": 0.44}) == "rollback_stop"
    assert decision({"upper": 0.6}) == "retain_best"
    with pytest.raises(ValueError, match="every planned"):
        paired_interval(rows[:-1], pairs=5)


def test_root_executor_token_bound(monkeypatch):
    from imba_chess.eval import merged_executors as module
    from imba_chess.eval.position_evaluator import _SequenceHistory

    batches = []
    for moves in [[], ["e2e4"], ["e2e4", "e7e5"]]:
        history = _SequenceHistory(move_vocab=VOCAB, board_state_encoder=ENCODER)
        board = chess.Board()
        for uci in moves:
            history.append_observed_position(board)
            history.record_played_move(uci)
            board.push_uci(uci)
        batches.append(history.build_batch_for_current_position(board))
    sizes = []

    def forward(**kwargs):
        size = kwargs["batch"]["total_tokens"]
        sizes.append(size)
        return dict(
            logits=torch.zeros(size, 2),
            value_logits=torch.zeros(size, 3),
            kv_caches=[(torch.zeros(1, size, 1), torch.zeros(1, size, 1))],
        )

    monkeypatch.setattr(module, "_forward_model", forward)
    out = module._make_root_eval_executor(
        model=None,
        device=torch.device("cpu"),
        dtype=torch.float32,
        stats=None,
        max_tokens=5,
    )(batches)
    assert sizes == [5, 4]
    assert [x["logits"].shape[0] for x in out] == [2, 3, 4]
    with pytest.raises(ValueError, match="token limit"):
        module._make_root_eval_executor(
            model=None,
            device=torch.device("cpu"),
            dtype=torch.float32,
            stats=None,
            max_tokens=3,
        )(batches)


def test_run_lock_and_stop_budget(tmp_path):
    from imba_chess.self_play.runtime import run_lock, StopBudget

    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="already locked"):
            with run_lock(tmp_path):
                pass
    with StopBudget(seconds=100, reserve_seconds=20, drain_seconds=10) as budget:
        assert budget.launch() and not budget.stop_collection()
        budget._signal(None, None)
        assert not budget.launch() and budget.stop() and not budget.stop_collection()
        budget._signal(None, None)
        assert budget.stop_collection()



def test_continuous_stop_budget_remains_interruptible():
    from imba_chess.self_play.runtime import StopBudget

    with StopBudget(seconds=float("inf"), drain_seconds=10) as budget:
        assert budget.timer is None
        assert budget.launch() and not budget.stop()
        budget._signal(None, None)
        assert not budget.launch() and budget.stop()
        assert not budget.stop_collection()
        budget._signal(None, None)
        assert budget.stop_collection()


def test_corrupt_outcome_rejected():
    game = mate_game()
    game["outcome_white"] = 1
    with pytest.raises(ValueError, match="actual terminal"):
        reconstruct(game, move_vocab=VOCAB, encoder=ENCODER, max_positions=128)


class IdentifiedRuntime(ScriptRuntime):
    def __init__(self, model):
        self.model = model
        self.device = torch.device("cpu")
        self.executors = {"tick": lambda payloads: payloads}

    def search(self, *, board, actor_id, game_id, **kwargs):
        owner = (actor_id, game_id)
        identity, _ = yield WorkRequest("tick", (owner, None))
        assert identity == owner
        uci = ["f2f3", "e7e5", "g2g4", "d8h4"][len(board.move_stack)]
        ids = [VOCAB.encode(m.uci()) for m in board.legal_moves]
        return GumbelResult(
            uci,
            VOCAB.encode(uci),
            ids,
            [1 / len(ids)] * len(ids),
            0.0,
            (0.0, 1.0, 0.0),
            [0] * len(ids),
            [0.0] * len(ids),
            1,
            1,
            0,
            0,
            1,
        )


@pytest.mark.parametrize("failure_stage", ["screen", "confirmation"])
@pytest.mark.parametrize("screen_mode", ["games", "seconds"])
def test_multiple_iterations_and_runner_resume(tmp_path, monkeypatch, failure_stage, screen_mode):
    import sys
    import scripts.run_self_play as runner
    from imba_chess.self_play.config import (
        SelfPlayConfig,
        RunConfig,
        CollectionConfig,
        ReplayConfig,
    )

    def runtime(cfg, checkpoint, device):
        model = tiny_model()
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, weights_only=False)["model"])
        return IdentifiedRuntime(model), 128

    cfg = SelfPlayConfig(
        learning=LearningConfig(auxiliary_value_weight=0.0),
        search=GumbelConfig(simulations=1, max_depth=1),
        collection=CollectionConfig(concurrent_games=2, fresh_positions=2),
        replay=ReplayConfig(window_positions=20, flush_games=2),
        run=RunConfig(screen_pairs=1, confirmation_pairs=1),
    )
    source = "monitor"
    while source_split(source) != "monitor":
        source += "x"
    monitor = [Seed("monitor", source, ["f2f3", "e7e5", "g2g4"], 3, "monitor", "c")]
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text("test")
    monkeypatch.setattr(runner, "load_config", lambda path: cfg)
    monkeypatch.setattr(runner, "load_runtime", runtime)
    monkeypatch.setattr(runner, "load_seeds", lambda path, split: monitor)
    monkeypatch.setattr(
        runner,
        "StreamingStarts",
        lambda directory, config, should_stop, durable_launches: mate_starts(
            directory, config, per_bucket=64, should_stop=should_stop,
            durable_launches=durable_launches
        )[0],
    )
    output = tmp_path / "run"
    base = [
        "run_self_play.py",
        "--config",
        "unused",
        "--seeds",
        str(seed_path),
        "--output",
        str(output),
        "--device",
        "cpu",
        "--collect-workers",
        "1",
        "--no-continuous",
        "--no-observe-only-screen",
    ]
    every = ["--screen-games", "1"]
    monkeypatch.setattr(
        sys,
        "argv",
        base + ["--initialize", str(tmp_path / "weights.pt"), "--max-iterations", "2"] + every,
    )
    runner.main()
    state = json.loads((output / "state.json").read_text())
    assert state["iteration"] == 2 and state["phase"] == "collect"
    checkpoint = torch.load(state["checkpoint"], weights_only=False)
    assert checkpoint["exposures"] >= 8
    assert len(list(output.glob("*.pt"))) <= 3
    monkeypatch.setattr(sys, "argv", base + ["--resume", "--max-iterations", "3"] + every)
    runner.main()
    state = json.loads((output / "state.json").read_text())
    assert state["iteration"] == 3 and not state["halted"]
    replay = SelfPlayStore(output / "replay", window_positions=20)
    assert sum(replay.index[g][1]["positions"] for g in replay.game_ids(None)) <= 20

    # Operational screen cadence changes must preserve optimizer/config resume.
    per_iteration = [
        row["completed_games"]
        for row in map(json.loads, (output / "metrics.jsonl").read_text().splitlines())
        if "completed_games" in row
    ]
    threshold = max(per_iteration) + 1  # never reached in a single iteration
    original_evaluate = runner.evaluate_pair_checkpoints
    calls = []

    def deferred_confirmation(**kwargs):
        calls.append(kwargs["output"].name)
        assert kwargs["output"].name.startswith("screen-")
        return dict(score=0.6, lower=0.45, upper=0.75)

    monkeypatch.setattr(runner, "evaluate_pair_checkpoints", deferred_confirmation)
    monkeypatch.setattr(
        sys,
        "argv",
        base
        + [
            "--resume",
            "--max-iterations",
            "6",
            "--checkpoint-seconds",
            "3600",
            "--keep-recovery-checkpoints",
            "2",
            "--defer-confirmation",
        ] + (["--screen-seconds", "10800"] if screen_mode == "seconds" else ["--screen-games", str(threshold)]),
    )
    runner.main()
    state = json.loads((output / "state.json").read_text())
    assert state["iteration"] == 6 and not state["halted"]
    expected, since = [], 0
    for row in map(json.loads, (output / "metrics.jsonl").read_text().splitlines()):
        if "completed_games" in row and 3 <= row["iteration"] < 6:
            since += row["completed_games"]
            if since >= threshold:
                expected.append(f"screen-{row['iteration']:06d}.json")
                since = 0
    assert calls == ([] if screen_mode == "seconds" else expected)
    if screen_mode == "games":
        assert 0 < len(expected) < 3  # the threshold spans iterations
        assert state["games_since_screen"] == since
    assert len(list(output.glob("state-*.pt"))) == 2
    for key in ("actor", "best", "checkpoint"):
        assert Path(state[key]).exists()
    assert state["best"].endswith("actor-000000.pt")
    # Research screens remain observable without halting or promoting best.
    for upper, limit in ((0.40, 7), (0.80, 8)):
        monkeypatch.setattr(
            runner, "evaluate_pair_checkpoints",
            lambda **kw: dict(score=upper - .05, lower=upper - .1, upper=upper),
        )
        monkeypatch.setattr(sys, "argv", base + [
            "--resume", "--max-iterations", str(limit), "--observe-only-screen",
        ] + every)
        runner.main()
        state = json.loads((output / "state.json").read_text())
        assert state["iteration"] == limit and not state["halted"]
        assert state["best"].endswith("actor-000000.pt")
        assert state["actor"] != state["best"]
    assert '"recommended_decision": "rollback_stop"' in (output / "metrics.jsonl").read_text()
    monkeypatch.setattr(runner, "evaluate_pair_checkpoints", original_evaluate)

    def failed_evaluation(**kwargs):
        if failure_stage == "confirmation" and kwargs["output"].name.startswith(
            "screen-"
        ):
            return dict(score=0.75, lower=0.5, upper=1.0)
        raise runner.EvaluationProtocolError("game_limit")

    monkeypatch.setattr(runner, "evaluate_pair_checkpoints", failed_evaluation)
    monkeypatch.setattr(sys, "argv", base + ["--resume", "--max-iterations", "9"] + every)
    runner.main()
    state = json.loads((output / "state.json").read_text())
    assert state["halted"] and state["halt_reason"] == "evaluation_protocol"
    assert state["phase"] == "evaluate" and state["iteration"] == 8
    assert state["actor"] != state["best"]
    assert all(Path(state[key]).exists() for key in ("actor", "best", "checkpoint"))
    assert "protocol_stop" in (output / "metrics.jsonl").read_text()
    with pytest.raises(RuntimeError, match="automatic learning was halted"):
        runner.main()


def test_runner_accepts_previous_config_and_screens_ema(tmp_path, monkeypatch):
    import sys
    from dataclasses import replace
    import scripts.run_self_play as runner
    from imba_chess.self_play.config import (
        SelfPlayConfig, RunConfig, CollectionConfig, ReplayConfig,
    )

    def runtime(cfg, checkpoint, device):
        model = tiny_model()
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, weights_only=False)["model"])
        return IdentifiedRuntime(model), 128

    plain = SelfPlayConfig(
        learning=LearningConfig(auxiliary_value_weight=0.0),
        search=GumbelConfig(simulations=1, max_depth=1),
        collection=CollectionConfig(concurrent_games=2, fresh_positions=2),
        replay=ReplayConfig(window_positions=20, flush_games=2),
        run=RunConfig(screen_pairs=1, confirmation_pairs=1),
    )
    ema = replace(plain, learning=replace(plain.learning, ema_decay=0.5))
    source = "monitor"
    while source_split(source) != "monitor":
        source += "x"
    monitor = [Seed("monitor", source, ["f2f3", "e7e5", "g2g4"], 3, "monitor", "c")]
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text("test")
    cfg = [plain]
    monkeypatch.setattr(
        runner, "load_config", lambda path: plain if str(path) == "previous" else cfg[0])
    monkeypatch.setattr(runner, "load_runtime", runtime)
    monkeypatch.setattr(runner, "load_seeds", lambda path, split: monitor)
    monkeypatch.setattr(
        runner, "StreamingStarts",
        lambda directory, config, should_stop, durable_launches: mate_starts(
            directory, config, per_bucket=64, should_stop=should_stop,
            durable_launches=durable_launches)[0],
    )
    screens = []

    def screen(**kwargs):
        screens.append((kwargs["output"].name, kwargs["candidate_id"]))
        return dict(score=0.6, lower=0.45, upper=0.75)

    monkeypatch.setattr(runner, "evaluate_pair_checkpoints", screen)
    output = tmp_path / "run"
    base = ["run_self_play.py", "--config", "unused", "--seeds", str(seed_path),
            "--output", str(output), "--device", "cpu", "--screen-games", "1",
            "--collect-workers", "1"]

    def run(*extra):
        monkeypatch.setattr(sys, "argv", base + list(extra))
        runner.main()
        return json.loads((output / "state.json").read_text())

    run("--initialize", str(tmp_path / "weights.pt"), "--max-iterations", "1")
    assert [name for name, _ in screens] == ["screen-000000.json"]
    start = json.loads((output / "metrics.jsonl").read_text().splitlines()[0])
    assert start["continuous"] and start["observe_only_screen"]  # the defaults
    cfg[0] = ema
    with pytest.raises(ValueError, match="configuration .*changed"):
        run("--resume", "--max-iterations", "2")
    cfg[0] = replace(ema, search=replace(ema.search, simulations=2))
    with pytest.raises(ValueError, match="only in learning, replay and the playout-cap"):
        run("--resume", "--previous-config", "previous", "--max-iterations", "2")
    cfg[0] = replace(ema, collection=replace(ema.collection, concurrent_games=3))
    with pytest.raises(ValueError, match="only in learning, replay and the playout-cap"):
        run("--resume", "--previous-config", "previous", "--max-iterations", "2")
    # Switching on fast play-out of decided games keeps the run and its buffer.
    cfg[0] = replace(
        ema,
        replay=replace(ema.replay, window_positions=30),
        collection=replace(
            ema.collection, playout_cap=True, full_search_probability=1.0,
            fast_simulations=1, fast_top_m=1,
        ),
    )
    state = run("--resume", "--previous-config", "previous", "--max-iterations", "2")
    assert state["config_id"] == cfg[0].identifier
    assert state["ema_actor"].endswith("ema-000002.pt") and Path(state["ema_actor"]).exists()
    assert screens[1:] == [("screen-000001.json", state["actor_id"]),
                           ("screen-ema-000001.json", state["ema_actor_id"])]
    assert "ema_model" in torch.load(state["checkpoint"], weights_only=False)
    # The flag is a no-op once upgraded, and older EMA actors are removed.
    state = run("--resume", "--previous-config", "previous", "--max-iterations", "3")
    state = run("--resume", "--max-iterations", "4")
    assert sorted(p.name for p in output.glob("ema-*.pt")) == ["ema-000004.pt"]
    assert [name for name, _ in screens[-2:]] == ["screen-000003.json", "screen-ema-000003.json"]


def test_runner_resumes_a_crash_before_the_first_full_save(tmp_path, monkeypatch):
    import sys
    import scripts.run_self_play as runner
    from imba_chess.self_play.config import (
        SelfPlayConfig, RunConfig, CollectionConfig, ReplayConfig,
    )

    def runtime(cfg, checkpoint, device):
        model = tiny_model()
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, weights_only=False)["model"])
        return IdentifiedRuntime(model), 128

    cfg = SelfPlayConfig(
        learning=LearningConfig(auxiliary_value_weight=0.0),
        search=GumbelConfig(simulations=1, max_depth=1),
        collection=CollectionConfig(concurrent_games=2, fresh_positions=2),
        replay=ReplayConfig(window_positions=20, flush_games=2),
        run=RunConfig(screen_pairs=1, confirmation_pairs=1),
    )
    source = "monitor"
    while source_split(source) != "monitor":
        source += "x"
    monitor = [Seed("monitor", source, ["f2f3", "e7e5", "g2g4"], 3, "monitor", "c")]
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text("test")
    monkeypatch.setattr(runner, "load_config", lambda path: cfg)
    monkeypatch.setattr(runner, "load_runtime", runtime)
    monkeypatch.setattr(runner, "load_seeds", lambda path, split: monitor)
    monkeypatch.setattr(
        runner, "StreamingStarts",
        lambda directory, config, should_stop, durable_launches: mate_starts(
            directory, config, per_bucket=64, should_stop=should_stop,
            durable_launches=durable_launches)[0],
    )
    output = tmp_path / "run"
    base = ["run_self_play.py", "--config", "unused", "--seeds", str(seed_path),
            "--output", str(output), "--device", "cpu", "--collect-workers", "1",
            "--no-continuous", "--screen-games", "1000"]

    def run(*extra):
        monkeypatch.setattr(sys, "argv", base + list(extra))
        runner.main()
        return json.loads((output / "state.json").read_text())

    initial = run("--initialize", str(tmp_path / "weights.pt"), "--max-iterations", "0")
    assert initial["checkpoint"].endswith("actor-000000.pt")
    # A crash after the first iterations but before the first full save leaves state.json
    # ahead of the initial actor, whose saved progress predates its own actor_id.
    (output / "state.json").write_text(json.dumps(dict(initial, iteration=1, actor_id="later")))
    state = run("--resume", "--max-iterations", "2")
    assert state["iteration"] == 2 and not state["halted"]


def test_hard_budget_exits_process():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from imba_chess.self_play.runtime import StopBudget; import time\nwith StopBudget(seconds=.1,hard_exit=True): time.sleep(10)",
        ],
        timeout=10,
    )
    assert result.returncode == 124


def mate_starts(directory, cfg=None, *, per_bucket=4, plies=(1, 2, 3), **kwargs):
    """Streamed starts whose human prefixes all lie on ScriptRuntime's mate line.
    plies: the prefix length of each human bucket's seeds (the line mates in 4)."""
    from dataclasses import asdict
    from imba_chess.data.self_play_store import atomic_json
    from imba_chess.self_play.config import SelfPlayConfig
    from imba_chess.self_play.streaming import StreamingStarts

    cfg = cfg or SelfPlayConfig(search=GumbelConfig(simulations=1, max_depth=1))
    starts = StreamingStarts(directory, cfg, start_worker=False, **kwargs)
    block = starts.directory / "block-00000000.json"
    if block.exists():  # A resumed run reuses its journaled block.
        return starts, cfg
    groups = []
    for ply in plies:
        group = []
        for i in range(per_bucket):
            source = f"mate-{ply}-{i}"
            while source_split(source) != "train":
                source += "x"
            moves = ["f2f3", "e7e5", "g2g4"][:ply]
            group.append(asdict(Seed(f"s{ply}{i}", source, moves, ply, "train", "c")))
        groups.append(group)
    atomic_json(
        block, dict(identity=starts.identity, number=0, exhausted=True, groups=groups)
    )
    return starts, cfg


def test_batched_launch_journal_covers_every_published_game(tmp_path):
    """Without per-launch saves, collection journals before every replay flush:
    every game in a shard has its launch on disk (pending, or acknowledged by a
    later save), so a crash never rewinds the stream past a published game."""
    import json as _json
    from imba_chess.self_play.collector import collect

    runtime = ScriptRuntime()
    runtime.executors = {"tick": lambda ps: ps}
    starts, cfg = mate_starts(tmp_path / "stream", per_bucket=8, durable_launches=False)
    store = SelfPlayStore(tmp_path / "replay", flush_games=2)
    saves, flush = [], store.flush

    def checked_flush(*args, **kwargs):
        before = set(store.seen)
        flush(*args, **kwargs)
        journal = _json.loads((tmp_path / "stream" / "consumer.json").read_text())
        for gid in set(store.seen) - before:
            # Journaled before the shard was written; acknowledged only later.
            assert gid in journal["pending"]
        saves.append(journal["sequence"])

    store.flush = checked_flush
    collect(runtime=runtime, config=cfg, actor_id="actor", store=store,
            max_positions=128, game_count=7, concurrent_games=3, start_sampler=starts)
    assert len(store.game_ids()) == 7 and len(saves) >= 4
    restored = mate_starts(tmp_path / "stream", cfg, durable_launches=False)[0]
    # The phase end acknowledged every published game.
    assert not set(restored.state["pending"]) & store.seen
    assert restored.state["sequence"] == 7


def test_collection_concurrency_invariance_and_executor_failure(tmp_path):
    from imba_chess.self_play.collector import collect, CollectionMetrics

    runtime = ScriptRuntime()
    runtime.executors = {"tick": lambda ps: ps}

    def run(name, **kwargs):
        starts, cfg = mate_starts(tmp_path / name / "stream")
        store = SelfPlayStore(tmp_path / name / "replay", flush_games=16)
        collect(
            runtime=runtime,
            config=cfg,
            actor_id="actor",
            store=store,
            max_positions=128,
            game_count=6,
            start_sampler=starts,
            **kwargs,
        )
        return store

    sequential = run("sequential", concurrent_games=1)
    concurrent = run("concurrent", concurrent_games=3)
    ids = sorted(sequential.game_ids())
    assert len(ids) == 6 and ids == sorted(concurrent.game_ids())
    assert [sequential.read_game(g) for g in ids] == [
        concurrent.read_game(g) for g in ids
    ]

    def fail(payloads):
        raise RuntimeError("inference failed")

    runtime.executors = {"tick": fail}
    starts, cfg = mate_starts(tmp_path / "failed" / "stream")
    metrics = CollectionMetrics()
    unfinished = []
    with pytest.raises(RuntimeError, match="inference failed"):
        collect(
            runtime=runtime,
            config=cfg,
            actor_id="actor",
            store=SelfPlayStore(tmp_path / "failed" / "replay"),
            max_positions=128,
            game_count=1,
            concurrent_games=1,
            start_sampler=starts,
            metrics=metrics,
            on_game=unfinished.append,
        )
    assert metrics.counts["unfinished_games"] == 1
    assert unfinished[0]["targets"] == []
    assert "inference failed" in unfinished[0]["error"]
    # A failed launch stays journaled for reissue with the same game ID.
    assert unfinished[0]["game_id"] in starts.state["pending"]


@pytest.mark.parametrize("where", ["search", "before_game_loop"])
def test_collection_stops_on_game_errors_and_retries_original_launches(tmp_path, monkeypatch, where):
    from imba_chess.self_play import collector

    runtime = ScriptRuntime()
    runtime.executors = {"tick": lambda ps: ps}
    starts, cfg = mate_starts(tmp_path / "stream")
    store = SelfPlayStore(tmp_path / "replay")
    metrics, games = collector.CollectionMetrics(), []

    def fail(*args, **kwargs):
        raise ValueError("invalid evaluation WDL")

    with monkeypatch.context() as patch:
        if where == "search":
            patch.setattr(runtime, "search", fail)
        else:
            patch.setattr(collector, "_SequenceHistory", fail)
        with pytest.raises((ValueError, collector.CollectionError), match="invalid evaluation WDL"):
            collector.collect(runtime=runtime, config=cfg, actor_id="actor", store=store,
                              max_positions=128, concurrent_games=3, start_sampler=starts,
                              metrics=metrics, on_game=games.append)
    assert len(games) == len(starts.state["pending"]) == 3
    assert metrics.counts["training_positions"] == 0 and not store.seen
    assert all(g["targets"] == [] and g["outcome_white"] is None for g in games)
    assert all("invalid evaluation WDL" in g["error"] for g in games)
    pending = set(starts.state["pending"])
    collector.collect(runtime=runtime, config=cfg, actor_id="actor", store=store,
                      max_positions=128, concurrent_games=3, game_count=3, start_sampler=starts)
    assert store.seen == pending and not starts.state["pending"]


def test_phase_recovery_uses_indexed_summaries_including_evicted_games(tmp_path, monkeypatch):
    from imba_chess.self_play.collector import CollectionMetrics
    from imba_chess.data import self_play_store

    store = SelfPlayStore(tmp_path, window_positions=4, flush_games=2)
    expected = CollectionMetrics()
    for number in range(5):
        game = mate_game(str(number))
        game.update(iteration=0 if number == 0 else 1, starting_bucket=number % 4)
        store.add(game)
        if number:
            expected.done(game)
    store.flush()
    recovered = SelfPlayStore(tmp_path, window_positions=4)

    def no_read(*args, **kwargs):
        pytest.fail("phase recovery must not read trajectories with indexed summaries")

    monkeypatch.setattr(recovered, "read_game", no_read)
    monkeypatch.setattr(self_play_store.pq, "ParquetFile", no_read)
    metrics = CollectionMetrics()
    for summary in recovered.phase_summaries(iteration=1, actor_id="a"):
        metrics.done(summary)
    assert metrics.counts == expected.counts
    assert metrics.terminations == expected.terminations
    assert metrics.buckets == expected.buckets
    assert metrics.counts["completed_games"] == 4
    assert recovered.phase_summaries(iteration=1, actor_id="other") == []


def test_legacy_phase_summary_migration_reads_each_shard_once(tmp_path, monkeypatch):
    from imba_chess.data import self_play_store

    store = SelfPlayStore(tmp_path, flush_games=2)
    for number in range(4):
        game = mate_game(str(number))
        game["iteration"] = 7
        store.add(game)
    store.flush()
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    for shard in manifest["shards"]:
        for entry in shard["games"]:
            for key in list(entry):
                if key not in ("id", "positions", "split"):
                    del entry[key]
    path.write_text(json.dumps(manifest))
    before = path.read_bytes()
    reader = SelfPlayStore(tmp_path, read_only=True)
    assert len(reader.phase_summaries(iteration=7, actor_id="a")) == 4
    assert path.read_bytes() == before
    writer = SelfPlayStore(tmp_path)
    opened = []
    parquet_file = self_play_store.pq.ParquetFile

    def counted(filename):
        opened.append(filename)
        return parquet_file(filename)

    monkeypatch.setattr(self_play_store.pq, "ParquetFile", counted)
    assert len(writer.phase_summaries(iteration=7, actor_id="a")) == 4
    assert len(writer.phase_summaries(iteration=7, actor_id="a")) == 4
    assert len(opened) == 2
    reloaded = SelfPlayStore(tmp_path, read_only=True)
    assert len(reloaded.phase_summaries(iteration=7, actor_id="a")) == 4
    assert len(opened) == 2


def test_read_only_replay_preserves_published_snapshot(tmp_path):
    writer = SelfPlayStore(tmp_path, flush_games=1)
    writer.add(mate_game("first"))
    writer.flush()
    manifest = tmp_path / "manifest.json"
    before = manifest.read_bytes()
    stamp = manifest.stat().st_mtime_ns
    # Opening with different defaults must not trim or republish a writer's window.
    reader = SelfPlayStore(tmp_path, read_only=True, window_positions=1)
    assert reader.game_ids() == ["first"]
    assert manifest.read_bytes() == before
    assert manifest.stat().st_mtime_ns == stamp
    writer.add(mate_game("second"))
    writer.flush()
    updated = manifest.read_bytes()
    assert reader.read_game("first")["game_id"] == "first"
    for operation in (
        lambda: reader.add(mate_game("third")),
        reader.flush,
        lambda: reader.collect_garbage(pinned_shards=[]),
        reader._publish,
    ):
        with pytest.raises(PermissionError, match="read-only"):
            operation()
    assert manifest.read_bytes() == updated
    assert SelfPlayStore(tmp_path, read_only=True).game_ids() == ["first", "second"]
    # A reader also leaves recovery to the writer; unindexed shards stay invisible.
    manifest.write_bytes(before)
    assert SelfPlayStore(tmp_path, read_only=True).game_ids() == ["first"]
    assert manifest.read_bytes() == before
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        SelfPlayStore(missing, read_only=True)
    assert not missing.exists()


@pytest.mark.parametrize("reason", ["game_limit", "context_limit"])
def test_evaluation_permanent_caps_do_not_retry(tmp_path, monkeypatch, reason):
    from types import SimpleNamespace
    import imba_chess.self_play.evaluation as evaluation
    from imba_chess.self_play.config import SelfPlayConfig

    calls = []

    def capped(**kwargs):
        calls.append(kwargs["game_id"])
        yield from ()
        return dict(status="unfinished", termination=reason, outcome_white=None)

    monkeypatch.setattr(evaluation, "play_game", capped)
    runtime = SimpleNamespace(executors={})
    output = tmp_path / "eval.json"
    args = dict(
        candidate=runtime,
        best=runtime,
        candidate_id="a",
        best_id="b",
        seeds=[Seed("s", "source", [], 0, "monitor", "c")],
        config=SelfPlayConfig(),
        max_positions=128,
        output=output,
        pairs=1,
    )
    with pytest.raises(evaluation.EvaluationProtocolError, match=reason):
        evaluation.evaluate_pair_checkpoints(**args)
    state = json.loads(output.read_text())
    assert state["protocol_failure"] and "interval" not in state
    assert all(r["outcome_white"] is None for r in state["results"].values())
    count = len(calls)
    # Also exercise recovery of old progress without the new failure marker.
    del state["protocol_failure"]
    output.write_text(json.dumps(state))
    with pytest.raises(evaluation.EvaluationProtocolError, match=reason):
        evaluation.evaluate_pair_checkpoints(**args)
    assert len(calls) == count


def test_observe_only_screen_adjudicates_permanent_limits_as_draws(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import imba_chess.self_play.evaluation as evaluation
    from imba_chess.self_play.config import SelfPlayConfig

    def game(**kwargs):
        yield from ()
        if kwargs["game_id"] == first:
            return dict(status="unfinished", termination="context_limit", outcome_white=None)
        return dict(status="completed", termination="checkmate", outcome_white=1)

    monkeypatch.setattr(evaluation, "play_game", game)
    runtime = SimpleNamespace(executors={})
    args = dict(
        candidate=runtime, best=runtime, candidate_id="a", best_id="b",
        seeds=[Seed("s", "source", [], 0, "monitor", "c")], config=SelfPlayConfig(),
        max_positions=128, output=tmp_path / "eval.json", pairs=1, adjudicate_limits=True,
    )
    identity = dict(candidate="a", best="b", config=SelfPlayConfig().identifier, seeds=["s"], pairs=1)
    first = evaluation.stable_hash(str(dict(identity, inference=dict(
        candidate={}, best={}, algorithm="gumbel", simulations=SelfPlayConfig().search.simulations,
        exploration="zero_gumbel_noise", precision="float32", tf32=False),
        limit_adjudication="draw")) + "0:1")
    interval = evaluation.evaluate_pair_checkpoints(**args)
    state = json.loads(args["output"].read_text())
    assert state["results"]["0:1"]["status"] == "adjudicated"
    assert state["results"]["0:1"]["outcome_white"] == 0
    # Candidate draws as White (adjudicated) and loses as Black (White mates): 0.25.
    assert interval["score"] == 0.25 and interval["adjudicated"] == 1
    assert "protocol_failure" not in state


def test_evaluation_interruption_remains_resumable(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import imba_chess.self_play.evaluation as evaluation
    from imba_chess.self_play.config import SelfPlayConfig

    interrupted = True
    calls = []

    def game(**kwargs):
        calls.append(kwargs["game_id"])
        yield from ()
        return dict(
            status="unfinished" if interrupted else "completed",
            termination="interrupted" if interrupted else "checkmate",
            outcome_white=None if interrupted else 1,
        )

    monkeypatch.setattr(evaluation, "play_game", game)
    runtime = SimpleNamespace(executors={})
    output = tmp_path / "eval.json"
    args = dict(
        candidate=runtime,
        best=runtime,
        candidate_id="a",
        best_id="b",
        seeds=[Seed("s", "source", [], 0, "monitor", "c")],
        config=SelfPlayConfig(),
        max_positions=128,
        output=output,
        pairs=1,
    )
    assert evaluation.evaluate_pair_checkpoints(**args) is None
    interrupted = False
    assert evaluation.evaluate_pair_checkpoints(**args)["score"] == 0.5
    assert calls[:2] == calls[2:]
    assert "protocol_failure" not in json.loads(output.read_text())


def test_zero_value_weight_freezes_head_across_training_and_resume(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    store = SelfPlayStore(tmp_path / 'replay', flush_games=1)
    store.add(mate_game())
    config = LearningConfig(auxiliary_value_weight=0.0, lr=0.01, value_weight=0, weight_decay=0.1)

    def make_trainer():
        return Stage2Trainer(model=tiny_model(), config=config, move_vocab=VOCAB,
                             encoder=ENCODER, device=torch.device('cpu'), max_positions=128)

    a = make_trainer()
    initial = {k: v.clone() for k, v in a.model.state_dict().items()}
    head_ids = {id(p) for p in a.model.value_head.parameters()}
    assert all(not p.requires_grad for p in a.model.value_head.parameters())
    assert not head_ids.intersection(id(p) for g in a.optimizer.param_groups for p in g['params'])
    a.begin_phase(store)
    a.train(store, exposure_budget=16)
    a.checkpoint(tmp_path / 'state.pt', progress={'phase': 'train'}, store=store, config_id='zero')
    a.train(store, exposure_budget=24)
    b = make_trainer()
    b.resume(tmp_path / 'state.pt', store=store, config_id='zero')
    b.train(store, exposure_budget=24)
    for k, v in a.model.state_dict().items():
        assert torch.equal(v, b.model.state_dict()[k])
        if k.startswith('value_head.'):
            assert torch.equal(v, initial[k])
    assert any(not torch.equal(v, initial[k]) for k, v in a.model.state_dict().items()
               if not k.startswith('value_head.'))
    assert all(p.grad is None for p in b.model.value_head.parameters())


@pytest.mark.parametrize('weight', [-1, float('nan'), float('inf')])
def test_invalid_value_weight(weight):
    with pytest.raises(ValueError, match='value_weight'):
        LearningConfig(auxiliary_value_weight=0.0, value_weight=weight)


def test_policy_only_default_configs():
    from imba_chess.self_play.config import load_config
    assert LearningConfig().value_weight == 1
    assert LearningConfig().auxiliary_value_weight == 1
    assert LearningConfig().auxiliary_value_lambda == .95
    for path in Path('config').glob('self_play*.toml'):
        assert load_config(path).learning.value_weight == 1
        if path.name in {"self_play.toml", "self_play_preference_v2.toml", "self_play_preference_v3.toml",
                         "self_play_preference_beta15.toml"}:
            assert load_config(path).learning.auxiliary_value_weight == 0
        else:
            assert load_config(path).learning.auxiliary_value_weight > 0


def test_joint_value_gradients_and_independent_clipping(tmp_path):
    from imba_chess.self_play.trainer import _training_loss
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = tiny_model()
    trainer = Stage2Trainer(model=model, config=LearningConfig(auxiliary_value_weight=0.0, value_weight=1),
                            move_vocab=VOCAB, encoder=ENCODER,
                            device=torch.device('cpu'), max_positions=128)
    sample = reconstruct(mate_game(), move_vocab=VOCAB, encoder=ENCODER, max_positions=128)
    batch = collate_self_play([sample])
    model.eval()
    losses = _training_loss(model, batch, 1, auxiliary_value_weight=0.0)
    losses['value_loss'].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainer.policy_parameters)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainer.value_parameters)
    model.zero_grad(set_to_none=True)
    _training_loss(model, batch, 1, auxiliary_value_weight=0.0)['weighted_policy_loss'].backward()
    assert all(p.grad is None for p in trainer.value_parameters)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainer.policy_parameters)
    before = {k:v.clone() for k,v in model.state_dict().items()}
    model.zero_grad(set_to_none=True)
    _training_loss(model, batch, 1, auxiliary_value_weight=0.0)['loss'].backward()
    trainer._clip_gradients()
    trainer.optimizer.step()
    assert any(not torch.equal(v, before[k]) for k,v in model.state_dict().items() if k.startswith('value_head.'))
    assert any(not torch.equal(v, before[k]) for k,v in model.state_dict().items() if not k.startswith('value_head.'))
    clipped = []
    for magnitude in (1., 1000000.):
        for p in trainer.policy_parameters: p.grad = torch.ones_like(p)
        for p in trainer.value_parameters: p.grad = torch.full_like(p, magnitude)
        trainer._clip_gradients()
        clipped.append([p.grad.clone() for p in trainer.policy_parameters])
    assert all(torch.equal(a,b) for a,b in zip(*clipped))


def test_gradient_accumulation_matches_single_step_and_resumes(tmp_path):
    from dataclasses import replace
    from imba_chess.self_play.config import SelfPlayConfig

    torch.set_num_threads(1)
    store = SelfPlayStore(tmp_path / "replay", flush_games=1)
    store.add(mate_game())
    positions = store.index["g"][1]["positions"]

    def trainer(accumulation, seed=42):
        torch.manual_seed(seed)
        config = LearningConfig(auxiliary_value_weight=0.0, lr=0.01,
                                gradient_accumulation=accumulation)
        # Dropout-free, as in production, so repeated microbatches match.
        t = Stage2Trainer(model=tiny_model(dropout=0.0), config=config, move_vocab=VOCAB,
                          encoder=ENCODER, device=torch.device("cpu"), max_positions=128)
        t.begin_phase(store)
        return t

    # With one stored game every microbatch is identical, so averaging two
    # halves of the same gradient must reproduce the single-microbatch step.
    single, double = trainer(1), trainer(2)
    records = []
    single.train(store, exposure_budget=1)
    double.train(store, exposure_budget=1, on_step=records.append)
    assert single.steps == double.steps == 1
    assert double.exposures == 2 * single.exposures == 2 * positions
    assert records[0]["microbatches"] == 2
    assert records[0]["supervised_positions"] == 2 * positions
    for x, y in zip(single.model.parameters(), double.model.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)

    double.checkpoint(tmp_path / "state.pt", progress={"phase": "train"},
                      store=store, config_id="cfg")
    double.train(store, exposure_budget=6 * positions)
    resumed = trainer(2, seed=7)
    resumed.resume(tmp_path / "state.pt", store=store, config_id="cfg")
    resumed.train(store, exposure_budget=6 * positions)
    assert resumed.steps == double.steps == 3
    for x, y in zip(double.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)

    with pytest.raises(ValueError, match="gradient_accumulation"):
        LearningConfig(gradient_accumulation=0)
    cfg = SelfPlayConfig()
    assert cfg.identifier == replace(
        cfg, learning=replace(cfg.learning, gradient_accumulation=1)).identifier
    assert cfg.identifier != replace(
        cfg, learning=replace(cfg.learning, gradient_accumulation=16)).identifier


def test_samples_prepared_during_collection_train_identically(tmp_path):
    torch.set_num_threads(1)
    store = SelfPlayStore(tmp_path / "replay", flush_games=2)
    games = []
    for i, prefix in enumerate([[], ["f2f3"], ["f2f3", "e7e5"], []]):
        game = mate_game(str(i), prefix=prefix)
        game["iteration"] = 0 if i == 3 else 1
        store.add(game)
        games.append(game)
    store.flush()

    def trainer():
        torch.manual_seed(42)
        config = LearningConfig(auxiliary_value_weight=0.0, lr=0.01)
        return Stage2Trainer(model=tiny_model(dropout=0.0), config=config, move_vocab=VOCAB,
                             encoder=ENCODER, device=torch.device("cpu"), max_positions=128)

    budget = sum(len(g["moves"]) for g in games[:3])
    plain, prepared = trainer(), trainer()
    # Fresh games (one left unprepared) plus an old game outside this phase's queue.
    for game in games[:2] + games[3:]:
        prepared.prepare(game)
    plain.begin_phase(store, iteration=1, exposure_budget=budget)
    prepared.begin_phase(store, iteration=1, exposure_budget=budget)
    assert set(prepared.prepared) == {"0", "1"}  # Bounded by the phase's queue.
    reads = []
    read_game = store.read_game
    store.read_game = lambda gid: reads.append(gid) or read_game(gid)
    prepared.train(store, exposure_budget=budget)
    assert reads == ["2"] and not prepared.prepared
    store.read_game = read_game
    plain.train(store, exposure_budget=budget)
    assert plain.steps == prepared.steps and plain.exposures == prepared.exposures
    for x, y in zip(plain.model.parameters(), prepared.model.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_ema_tracks_weights_checkpoints_and_upgrades_resume(tmp_path):
    from dataclasses import replace
    from dataclasses import asdict
    import hashlib
    from pathlib import Path
    from imba_chess.self_play.config import SelfPlayConfig

    torch.set_num_threads(1)
    store = SelfPlayStore(tmp_path / "replay", flush_games=1)
    store.add(mate_game())
    positions = store.index["g"][1]["positions"]

    def trainer(decay, seed=42):
        torch.manual_seed(seed)
        config = LearningConfig(auxiliary_value_weight=0.0, lr=0.01, ema_decay=decay)
        t = Stage2Trainer(model=tiny_model(dropout=0.0), config=config, move_vocab=VOCAB,
                          encoder=ENCODER, device=torch.device("cpu"), max_positions=128)
        t.begin_phase(store)
        return t

    # One step: ema = d * w0 + (1 - d) * w1.
    a = trainer(0.9)
    before = [p.detach().clone() for p in a.model.parameters()]
    a.train(store, exposure_budget=positions)
    for w0, w1, e in zip(before, a.model.parameters(), a.ema):
        torch.testing.assert_close(e, 0.9 * w0 + 0.1 * w1.detach())
    averaged = a.ema_state_dict()
    assert averaged.keys() == a.model.state_dict().keys()
    loaded = tiny_model(dropout=0.0)
    loaded.load_state_dict(averaged, strict=True)

    # The average resumes exactly.
    a.checkpoint(tmp_path / "ema.pt", progress={}, store=store, config_id="cfg")
    a.train(store, exposure_budget=3 * positions)
    b = trainer(0.9, seed=7)
    b.resume(tmp_path / "ema.pt", store=store, config_id="cfg")
    b.train(store, exposure_budget=3 * positions)
    for x, y in zip(a.ema, b.ema):
        torch.testing.assert_close(x, y, rtol=0, atol=0)

    # A checkpoint without EMA resumes under EMA only when asked, starting
    # the average from its weights.
    plain = trainer(0.0)
    assert plain.ema is None
    plain.train(store, exposure_budget=positions)
    plain.checkpoint(tmp_path / "plain.pt", progress={}, store=store, config_id="cfg")
    with pytest.raises(ValueError, match="configuration changed"):
        trainer(0.9).resume(tmp_path / "plain.pt", store=store, config_id="cfg")
    upgraded = trainer(0.9, seed=7)
    upgraded.resume(tmp_path / "plain.pt", store=store, config_id="cfg",
                    previous_learning=plain.config)
    for p, e in zip(upgraded.model.parameters(), upgraded.ema):
        torch.testing.assert_close(e, p.detach(), rtol=0, atol=0)
    # An lr change through previous_learning reaches the restored optimizer and schedule.
    torch.manual_seed(7)
    faster = Stage2Trainer(
        model=tiny_model(dropout=0.0), move_vocab=VOCAB, encoder=ENCODER,
        device=torch.device("cpu"), max_positions=128,
        config=LearningConfig(auxiliary_value_weight=0.0, lr=0.02, ema_decay=0.9))
    faster.resume(tmp_path / "plain.pt", store=store, config_id="cfg",
                  previous_learning=plain.config)
    faster.begin_phase(store)
    records = []
    faster.train(store, exposure_budget=2 * positions, on_step=records.append)
    assert [r["learning_rate"] for r in records] == [0.02, 0.02]
    assert all(g["lr"] == 0.02 for g in faster.optimizer.param_groups)

    with pytest.raises(ValueError, match="ema_decay"):
        LearningConfig(ema_decay=1.0)
    cfg = SelfPlayConfig()
    # Disabled EMA keeps the identity runs had before the option existed.
    settings = asdict(cfg)
    del settings["collection"]["inference_dtype"], settings["learning"]["ema_decay"]
    del settings["learning"]["value_search_source"]
    del settings["learning"]["preference_transfer"], settings["learning"]["preference_beta"]
    del settings["learning"]["value_future_mix"], settings["learning"]["value_future_plies"]
    del settings["learning"]["dri_v2"]
    for key in ("playout_cap", "full_search_probability", "fast_simulations", "fast_top_m",
                "decided_value", "decided_plies", "carry_over_games", "fresh_games"):
        del settings["collection"][key]
    assert cfg.identifier == hashlib.sha256(json.dumps(dict(
        settings=settings,
        base_sha256=hashlib.sha256(Path(cfg.base_config).read_bytes()).hexdigest(),
    ), sort_keys=True).encode()).hexdigest()
    assert cfg.identifier != replace(
        cfg, learning=replace(cfg.learning, ema_decay=0.995)).identifier


def test_fresh_first_phase_trains_every_new_game_and_fills_with_old(tmp_path):
    from collections import Counter

    store = SelfPlayStore(tmp_path / "replay", window_positions=10**6, flush_games=1)
    for i in range(12):
        game = mate_game(f"g{i}")
        game["iteration"] = 5 if i < 3 else i % 3
        store.add(game)
    positions = store.index["g0"][1]["positions"]
    t = Stage2Trainer(model=tiny_model(dropout=0.0),
                      config=LearningConfig(auxiliary_value_weight=0.0, reuse=2.0),
                      move_vocab=VOCAB, encoder=ENCODER, device=torch.device("cpu"),
                      max_positions=128)
    t.begin_phase(store, iteration=5, exposure_budget=2 * 3 * positions)
    queued = Counter(t.queue)
    # All three fresh games once, plus as many old positions, each old game at most once.
    assert {g for g in queued if store.index[g][1]["iteration"] == 5} == {"g0", "g1", "g2"}
    assert len(t.queue) == 6 and max(queued.values()) == 1
    with pytest.raises(ValueError, match="no training trajectories from iteration 9"):
        t.begin_phase(store, iteration=9, exposure_budget=positions)
    with pytest.raises(ValueError, match="exposure budget"):
        t.begin_phase(store, iteration=5)
    # A budget below the fresh positions queues no old games.
    t.begin_phase(store, iteration=5, exposure_budget=positions)
    assert sorted(t.queue) == ["g0", "g1", "g2"]


def test_inference_dtype_identity_and_validation(tmp_path):
    from dataclasses import replace
    from imba_chess.self_play.config import SelfPlayConfig, load_config

    cfg = SelfPlayConfig()
    bf16 = replace(cfg, collection=replace(cfg.collection, inference_dtype="bfloat16"))
    # Default float32 keeps the identity runs had before the option existed.
    assert cfg.identifier == replace(
        cfg, collection=replace(cfg.collection, inference_dtype="float32")).identifier
    assert cfg.identifier != bf16.identifier
    base = tmp_path / "model.toml"
    base.write_text("")
    path = tmp_path / "self_play.toml"
    path.write_text(f'base_config = "{base}"\n[collection]\ninference_dtype = "float16"\n')
    with pytest.raises(ValueError, match="inference_dtype"):
        load_config(path)
    path.write_text(f'base_config = "{base}"\n[collection]\ninference_dtype = "bfloat16"\n')
    assert load_config(path).collection.inference_dtype == "bfloat16"


SCHOLAR = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"]


class PlayoutRuntime:
    """Plays the scholar's mate with scripted root values; records each search's settings."""
    move_vocab = VOCAB
    encoder = ENCODER

    def __init__(self, values):
        self.values, self.calls = values, []

    def search(self, *, board, config, noise=None, **kwargs):
        yield WorkRequest("tick", None)
        ply = len(board.move_stack)
        self.calls.append((config.simulations, config.top_m, noise))
        uci = SCHOLAR[ply]
        ids = [VOCAB.encode(m.uci()) for m in board.legal_moves]
        policy = [1 / len(ids)] * len(ids)
        return GumbelResult(uci, VOCAB.encode(uci), ids, policy, self.values[ply], (0.0, 1.0, 0.0),
                            [0] * len(ids), [0.0] * len(ids), config.simulations, config.simulations,
                            0, 0, 1, [math.log(p) for p in policy], (0.2, 0.3, 0.5))


def playout_game(runtime, collection, gid="g"):
    seed = Seed("s", "train-source", [], 0, "train", "c")
    gen = play_game(seed=seed, game_id=gid, actor_id="a", runtime=runtime,
                    search_config=GumbelConfig(simulations=256, top_m=16, max_depth=4),
                    max_positions=128, playout_cap=collection)
    try:
        next(gen)
        while True:
            gen.send(None)
    except StopIteration as stop:
        return stop.value


def test_playout_cap_decided_games_use_the_fast_search_without_policy_targets():
    from imba_chess.self_play.config import CollectionConfig

    collection = CollectionConfig(playout_cap=True, full_search_probability=1.0,
                                  decided_value=0.98, decided_plies=2)
    runtime = PlayoutRuntime([0.1, 0.99, -0.99, 0.99, 0.2, 0.99, 0.99])
    game = playout_game(runtime, collection)
    assert game["status"] == "completed" and game["outcome_white"] == 1
    kinds = [t["search_kind"] for t in game["targets"]]
    # Decided once the previous two root values are both |v| >= 0.98; undecided again after 0.2.
    assert kinds == ["full", "full", "full", "decided", "decided", "full", "full"]
    fast, full = (64, 8, 0.0), (256, 16, None)
    assert runtime.calls == [full, full, full, fast, fast, full, full]
    assert [t.get("policy_training_weight", 1.0) for t in game["targets"]] == [1, 1, 1, 0, 0, 1, 1]
    learning = LearningConfig(auxiliary_value_weight=0.0, policy_surprise_enabled=True)
    sample = reconstruct(game, move_vocab=VOCAB, encoder=ENCODER, max_positions=128, learning=learning)
    assert sample["policy_eligible"] == [True, True, True, False, False, True, True]
    assert sample["policy_training_weight"][3:5] == [0.0, 0.0]
    assert sample["has_value_target"] == [False] + [True] * 7  # every move keeps its value target


def test_playout_cap_decided_needs_both_players_to_agree_on_the_winner():
    from imba_chess.self_play.config import CollectionConfig

    collection = CollectionConfig(playout_cap=True, full_search_probability=1.0,
                                  decided_value=0.98, decided_plies=2)
    # Side-to-move values: each player in turn is sure it is winning, so never decided.
    runtime = PlayoutRuntime([0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99])
    game = playout_game(runtime, collection)
    assert {t["search_kind"] for t in game["targets"]} == {"full"}


def test_playout_cap_coin_flips_are_seeded_per_game():
    from imba_chess.self_play.config import CollectionConfig

    collection = CollectionConfig(playout_cap=True, full_search_probability=0.5, decided_value=1.0)
    kinds = lambda gid: [t["search_kind"] for t in playout_game(PlayoutRuntime([0.0] * 7), collection, gid)["targets"]]
    assert kinds("g1") == kinds("g1")
    seen = {k for gid in range(8) for k in kinds(f"g{gid}")}
    assert seen == {"full", "fast"}


def test_policy_diagnostics_skip_positions_without_policy_targets():
    logits = torch.tensor([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]], requires_grad=True)
    value = torch.zeros((2, 3), requires_grad=True)
    batch = dict(
        supervised_indices=torch.tensor([0, 1]),
        legal_ids=torch.tensor([[1, 2], [1, 2]]),
        legal_mask=torch.tensor([[True, True], [True, True]]),
        policy=torch.tensor([[0.5, 0.5], [0.0, 1.0]]),
        value_target=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        policy_training_weight=torch.tensor([1.0, 0.0]),
        policy_eligible=torch.tensor([True, False]),
        actor_prior_available=torch.tensor([True, True]),
        actor_log_priors=torch.tensor([[math.log(0.5)] * 2, [math.log(0.9), math.log(0.1)]]),
    )
    loss = self_play_loss(dict(logits=logits, value_logits=value), batch, auxiliary_value_weight=0.0)
    assert loss["policy_loss"].item() == pytest.approx(math.log(2))
    assert loss["policy_entropy"].item() == pytest.approx(math.log(2))
    assert loss["search_prior_kl"].item() == pytest.approx(0.0, abs=1e-6)
    assert loss["actor_prior_positions"].item() == 1
    assert loss["value_loss"].item() == pytest.approx(math.log(3))  # both positions
    loss["loss"].backward()
    assert logits.grad[1].abs().sum() == 0  # no policy gradient from the fast move


def test_playout_cap_identity_and_validation(tmp_path):
    from dataclasses import replace
    from imba_chess.self_play.config import SelfPlayConfig, load_config

    cfg = SelfPlayConfig()
    off = replace(cfg, collection=replace(cfg.collection, fast_simulations=32, decided_plies=5))
    assert cfg.identifier == off.identifier  # settings of a disabled feature do not change the run
    on = replace(cfg, collection=replace(cfg.collection, playout_cap=True))
    assert on.identifier != cfg.identifier
    base = tmp_path / "model.toml"
    base.write_text("")
    path = tmp_path / "self_play.toml"
    path.write_text(f'base_config = "{base}"\n[search]\nsimulations = 64\n[collection]\nplayout_cap = true\n')
    with pytest.raises(ValueError, match="fast search must be smaller"):
        load_config(path)
    path.write_text(f'base_config = "{base}"\n[search]\nsimulations = 256\n[collection]\nplayout_cap = true\n')
    assert load_config(path).collection.playout_cap
    with pytest.raises(ValueError, match="full_search_probability"):
        replace(cfg.collection, full_search_probability=0.0)
    with pytest.raises(ValueError, match="playout_cap needs"):
        playout_game(PlayoutRuntime([0.0] * 7), cfg.collection)


def test_weights_stay_in_memory_between_saves_and_crash_rollback(tmp_path, monkeypatch):
    """Actor, EMA and full trainer state are saved together every N iterations;
    in between only screens save the actor and EMA they evaluate. A crash
    resumes from the last full state; a graceful stop loses nothing."""
    import sys
    import scripts.run_self_play as runner
    from imba_chess.self_play.config import (
        SelfPlayConfig, RunConfig, CollectionConfig, ReplayConfig,
    )
    from imba_chess.self_play.seeds import file_hash

    def runtime(cfg, checkpoint, device):
        model = tiny_model()
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, weights_only=False)["model"])
        return IdentifiedRuntime(model), 128

    cfg = SelfPlayConfig(
        learning=LearningConfig(auxiliary_value_weight=0.0, ema_decay=0.5),
        search=GumbelConfig(simulations=1, max_depth=1),
        collection=CollectionConfig(concurrent_games=2, fresh_positions=2),
        replay=ReplayConfig(window_positions=20, flush_games=2),
        run=RunConfig(screen_pairs=1, confirmation_pairs=1),
    )
    source = "monitor"
    while source_split(source) != "monitor":
        source += "x"
    monitor = [Seed("monitor", source, ["f2f3", "e7e5", "g2g4"], 3, "monitor", "c")]
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text("test")
    monkeypatch.setattr(runner, "load_config", lambda path: cfg)
    monkeypatch.setattr(runner, "load_runtime", runtime)
    monkeypatch.setattr(runner, "load_seeds", lambda path, split: monitor)
    monkeypatch.setattr(
        runner, "StreamingStarts",
        lambda directory, config, should_stop, durable_launches: mate_starts(
            directory, config, per_bucket=64, should_stop=should_stop,
            durable_launches=durable_launches)[0],
    )
    crash_at = [None]

    def screen(**kwargs):
        if kwargs["output"].name == crash_at[0]:
            raise RuntimeError("simulated crash")
        return dict(score=0.6, lower=0.45, upper=0.75)

    monkeypatch.setattr(runner, "evaluate_pair_checkpoints", screen)

    def run(output, *extra):
        monkeypatch.setattr(sys, "argv", [
            "run_self_play.py", "--config", "unused", "--seeds", str(seed_path),
            "--output", str(output), "--device", "cpu", "--collect-workers", "1",
            "--save-every", "2", *extra])
        runner.main()
        return json.loads((output / "state.json").read_text())

    def full(path):
        return "optimizer" in torch.load(path, weights_only=False, mmap=True)

    # Deferred screens: only every second actor reaches the disk, as a full state that
    # holds its EMA; no separate EMA file is written.
    quiet = tmp_path / "quiet"
    state = run(quiet, "--initialize", str(tmp_path / "weights.pt"),
                "--max-iterations", "5", "--screen-games", "100000")
    assert state["iteration"] == 5
    assert sorted(p.name for p in quiet.glob("actor-*.pt")) == ["actor-000000.pt", "actor-000004.pt"]
    assert not list(quiet.glob("ema-*.pt"))
    assert full(quiet / "actor-000004.pt")
    import importlib.util
    spec = importlib.util.spec_from_file_location("extract_ema", "scripts/extract_ema.py")
    extract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extract)
    monkeypatch.setattr(sys, "argv", ["extract_ema.py", "--checkpoint", str(quiet / "actor-000004.pt"),
                                      "--output", str(tmp_path / "ema-000004.pt")])
    extract.main()
    saved = torch.load(quiet / "actor-000004.pt", weights_only=False, mmap=True)["ema_model"]
    written = torch.load(tmp_path / "ema-000004.pt", weights_only=False)["model"]
    assert saved.keys() == written.keys() and all(torch.equal(saved[k], written[k]) for k in saved)
    # The graceful stop left a current full resume point.
    saved = torch.load(state["checkpoint"], weights_only=False, mmap=True)["progress"]
    assert (saved["iteration"], saved["phase"]) == (state["iteration"], state["phase"])
    assert run(quiet, "--resume", "--max-iterations", "6", "--screen-games", "100000")["iteration"] == 6

    # Screens save the actor they evaluate (a copy of the in-memory weights).
    output = tmp_path / "run"
    crash_at[0] = "screen-000004.json"
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(output, "--initialize", str(tmp_path / "weights.pt"),
            "--max-iterations", "8", "--screen-games", "1")
    state = json.loads((output / "state.json").read_text())
    assert (state["iteration"], state["phase"]) == (4, "evaluate")
    assert state["actor"].endswith("actor-000005.pt") and not full(state["actor"])
    assert file_hash(state["actor"]) == state["actor_id"]
    assert state["checkpoint"].endswith("actor-000004.pt") and full(state["checkpoint"])
    saved = torch.load(state["checkpoint"], weights_only=False, mmap=True)["progress"]
    assert (saved["iteration"], saved["phase"]) == (3, "evaluate")
    # Resume rolls back to iteration 3's full state and redoes the training since.
    crash_at[0] = None
    state = run(output, "--resume", "--max-iterations", "6", "--screen-games", "1")
    assert state["iteration"] == 6 and not state["halted"]
    assert all(Path(state[k]).exists() for k in ("actor", "best", "checkpoint", "ema_actor"))
    assert len(list(output.glob("*.pt"))) <= 6


def test_phase_size_in_games(tmp_path, monkeypatch):
    """fresh_games sizes a phase by completed training games instead of positions;
    either size may change on resume, and only the one in effect is identity."""
    import sys
    from dataclasses import replace
    import scripts.run_self_play as runner
    from imba_chess.self_play.config import (
        SelfPlayConfig, RunConfig, CollectionConfig, ReplayConfig,
    )

    base = SelfPlayConfig()
    games = replace(base, collection=replace(base.collection, fresh_games=640))
    assert games.identifier != base.identifier
    # With fresh_games set, fresh_positions no longer matters, and vice versa.
    assert games.identifier == replace(
        games, collection=replace(games.collection, fresh_positions=7)).identifier
    assert {"fresh_positions", "fresh_games"} <= set(CollectionConfig.RESUMABLE_FIELDS)
    with pytest.raises(ValueError, match="fresh_games"):
        CollectionConfig(fresh_games=-1)
    assert CollectionConfig(fresh_games=3).phase_complete({"training_games": 3, "training_positions": 0})
    assert not CollectionConfig(fresh_games=3).phase_complete({"training_games": 2, "training_positions": 10**6})

    def runtime(cfg, checkpoint, device):
        model = tiny_model()
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, weights_only=False)["model"])
        return IdentifiedRuntime(model), 128

    cfg = SelfPlayConfig(
        learning=LearningConfig(auxiliary_value_weight=0.0),
        search=GumbelConfig(simulations=1, max_depth=1),
        collection=CollectionConfig(concurrent_games=2, fresh_games=5),
        replay=ReplayConfig(window_positions=200, flush_games=2),
        run=RunConfig(screen_pairs=1, confirmation_pairs=1),
    )
    source = "monitor"
    while source_split(source) != "monitor":
        source += "x"
    monitor = [Seed("monitor", source, ["f2f3", "e7e5", "g2g4"], 3, "monitor", "c")]
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text("test")
    monkeypatch.setattr(runner, "load_config", lambda path: cfg)
    monkeypatch.setattr(runner, "load_runtime", runtime)
    monkeypatch.setattr(runner, "load_seeds", lambda path, split: monitor)
    monkeypatch.setattr(
        runner, "StreamingStarts",
        lambda directory, config, should_stop, durable_launches: mate_starts(
            directory, config, per_bucket=64, should_stop=should_stop,
            durable_launches=durable_launches)[0],
    )
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "run_self_play.py", "--config", "unused", "--seeds", str(seed_path),
        "--output", str(output), "--device", "cpu", "--collect-workers", "1",
        "--no-continuous", "--screen-games", "100000", "--max-iterations", "2",
        "--initialize", str(tmp_path / "weights.pt")])
    runner.main()
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    phases = [row for row in rows if "training_games" in row]
    assert len(phases) == 2
    # Launching stops at five completed games; at most the two in flight finish after.
    assert all(5 <= row["training_games"] <= 5 + 2 for row in phases)
