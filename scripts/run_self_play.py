"""Collect, train and evaluate with restartable phases. The default is DRI-V2
on Square768. See docs/dri-v2.md for the objective and migration instructions.

The external nightly schedule is deliberately not installed by this command.
"""

import argparse
from contextlib import ExitStack
import hashlib
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
import shutil
from pathlib import Path
import time
import torch
from imba_chess.data.self_play_store import SelfPlayStore, atomic_json, sync_directory
from imba_chess.self_play.collector import collect, CollectionMetrics
from imba_chess.self_play.config import CollectionConfig, load_config
from imba_chess.self_play.evaluation import (
    evaluate_pair_checkpoints,
    decision,
    EvaluationProtocolError,
)
from imba_chess.self_play.runtime import load_runtime, run_lock, StopBudget
from imba_chess.self_play.seeds import file_hash, load_seeds
from imba_chess.self_play.streaming import StreamingStarts
from imba_chess.self_play.trainer import Stage2Trainer, atomic_checkpoint
from imba_chess.self_play.workers import CollectionWorkers, split_games

# DRI-V2 with continuous, observe-only screens.
DEFAULT_CONFIG = Path("config/self_play.toml")
DEFAULT_SEEDS = Path("artifacts/corpus/v4_self_play_seeds_4096.json")
# Strength screens are observe-only by default.
DEFAULT_SCREEN_GAMES = 100000

def _dri_reference(state, directory, recipe):
    """Resolve the exact predecessor or record a bounded startup period."""
    end = state["iteration"] + int(state["phase"] != "collect")
    start, history = state.get("dri_start"), state.get("dri_history")
    if (type(start) is not int or not 0 <= start <= end or not isinstance(history, list)
            or [entry["iteration"] for entry in history] != list(range(max(start, end - recipe.lag), end))):
        raise ValueError("incomplete DRI-V2 actor history")
    for entry in history:
        digest = entry["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid DRI-V2 actor digest")
        path = directory / f"actor-{digest}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"missing DRI-V2 actor {path}")
    if len(history) < recipe.lag:
        return None
    prior = history[0]
    path = directory / f'actor-{prior["sha256"]}.pt'
    if file_hash(path) != prior["sha256"]:
        raise ValueError(f"DRI-V2 actor checksum mismatch for {path}")
    return dict(actor_id=prior["actor_id"], path=str(path))


def _remember_actor(state, directory, recipe, model):
    # Raw collection weights only. A content address allows old recovery
    # checkpoints to keep their exact history even if an iteration is retried.
    staged = directory / "pending.pt"
    atomic_checkpoint(staged, dict(model=model.state_dict()))
    digest = file_hash(staged)
    os.replace(staged, directory / f"actor-{digest}.pt")
    sync_directory(directory)
    entry = dict(iteration=state["iteration"], actor_id=state["actor_id"], sha256=digest)
    state["dri_history"] = (state["dri_history"] + [entry])[-recipe.lag:]


def _dri_files(progress):
    return {f'actor-{e["sha256"]}.pt' for e in progress.get("dri_history", ())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"default {DEFAULT_CONFIG}")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--initialize", type=Path)
    source.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--initialize-optimizer", action="store_true",
        help="Carry the initialize checkpoint's optimizer and schedule into self-play: a supervised "
             "OneCycleLR checkpoint, or a self-play checkpoint (with its EMA weights)",
    )
    parser.add_argument(
        "--screen-best",
        type=Path,
        help="With --initialize, screen against this checkpoint (copied into the run) instead of "
             "the initial actor, e.g. to keep a restarted run's screens on the original baseline",
    )
    parser.add_argument(
        "--stream-from", type=Path, nargs="+", default=[], metavar="RUN_DIR",
        help="With --initialize, continue the Lichess start stream after the furthest point any of "
             "these runs reached (each RUN_DIR/stream), instead of restarting the corpus at row 0 "
             "and replaying the parent's starts",
    )
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS, help=f"default {DEFAULT_SEEDS}")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--no-compile-training", dest="compile_training", action="store_false",
        help="Run training eagerly; CUDA compilation is enabled by default (execution-only)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=1,
        help="torch intra-op CPU threads; overrides OMP_NUM_THREADS. Search CPU tensors are "
             "tiny, and idle OpenMP workers spin on every core and slow the single search thread",
    )
    parser.add_argument(
        "--continuous", action=argparse.BooleanOptionalAction,
        help="Run until interrupted (the default unless --until is given); --no-continuous stops "
             "after the config's [run] hours",
    )
    parser.add_argument("--max-iterations", type=int, default=100000, help="Stop after this iteration")
    parser.add_argument(
        "--previous-config",
        type=Path,
        help="With --resume, continue a run started under this config when only its "
             "[learning] and [replay] sections and the playout-cap/carry-over fields of [collection] "
             "differ from --config (an EMA switched on starts from the current weights); "
             "a no-op once the run has been upgraded",
    )
    parser.add_argument(
        "--checkpoint-seconds",
        type=int,
        default=60,
        help="Training recovery-save interval; phase boundaries always save",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=5,
        help="Iterations between saves of the full trainer state (actor-NNNNNN.pt), which "
             "holds the actor and EMA weights; scripts/extract_ema.py writes its EMA out for "
             "evaluation. Between saves weights stay in memory (workers get them through "
             "RAM); screens save the actor and EMA they evaluate, and graceful stops save "
             "the full state. A crash resumes from the last full state",
    )
    parser.add_argument(
        "--keep-recovery-checkpoints",
        type=int,
        default=1,
        help="Recent recovery checkpoints to retain in addition to actor and best",
    )
    parser.add_argument(
        "--screen-seconds",
        type=int,
        help="Screen at phase boundaries after this interval instead of by completed games",
    )
    parser.add_argument(
        "--screen-games",
        type=int,
        help=f"Screen at the first phase boundary after this many completed games "
             f"(default {DEFAULT_SCREEN_GAMES})",
    )
    parser.add_argument(
        "--collect-workers",
        type=int,
        help="Collection processes sharing the GPU (default 3 for DRI-V2, 5 for older recipes). "
             "--concurrent-games is split across them. This preserves resume config identity.",
    )
    parser.add_argument(
        "--concurrent-games",
        type=int,
        help="Collection slots; execution-only override preserves resume config identity",
    )
    parser.add_argument("--worker-startup-timeout", type=float, default=900.0,
                        help="Seconds allowed for collection workers to load (execution-only)")
    parser.add_argument("--worker-progress-timeout", type=float, default=300.0,
                        help="Maximum seconds without worker progress (execution-only)")
    parser.add_argument("--worker-shutdown-timeout", type=float, default=5.0,
                        help="Seconds to stop workers cooperatively before killing them (execution-only)")
    parser.add_argument(
        "--until",
        type=datetime.fromisoformat,
        help="Absolute deadline with timezone; overrides the configured duration",
    )
    parser.add_argument(
        "--defer-confirmation",
        action="store_true",
        help="Keep the evaluated best and defer 500-game promotion confirmation",
    )
    parser.add_argument(
        "--observe-only-screen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record strength screens without rollback or best promotion (default); "
             "--no-observe-only-screen gates the actor on them",
    )
    args = parser.parse_args()
    if args.initialize_optimizer and not args.initialize:
        parser.error("--initialize-optimizer requires --initialize")
    if args.screen_best and not args.initialize:
        parser.error("--screen-best requires --initialize")
    if args.stream_from and not args.initialize:
        parser.error("--stream-from requires --initialize")
    if args.concurrent_games is not None and args.concurrent_games < 1:
        parser.error("--concurrent-games must be positive")
    if args.collect_workers is not None and args.collect_workers < 1:
        parser.error("--collect-workers must be positive")
    if any(not math.isfinite(value) or value <= 0 for value in
           (args.worker_startup_timeout, args.worker_progress_timeout, args.worker_shutdown_timeout)):
        parser.error("worker timeouts must be finite and positive")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.checkpoint_seconds < 1:
        parser.error("--checkpoint-seconds must be positive")
    if args.save_every < 1:
        parser.error("--save-every must be positive")
    if args.keep_recovery_checkpoints < 1:
        parser.error("--keep-recovery-checkpoints must be positive")
    if args.screen_seconds is not None and args.screen_seconds < 1:
        parser.error("--screen-seconds must be positive")
    if args.screen_games is not None and args.screen_seconds is not None:
        parser.error("--screen-games cannot be combined with --screen-seconds")
    if args.screen_seconds is None and args.screen_games is None:
        args.screen_games = DEFAULT_SCREEN_GAMES
    if args.screen_games is not None and args.screen_games < 1:
        parser.error("--screen-games must be positive")
    if args.until is not None and args.until.tzinfo is None:
        parser.error("--until needs an explicit timezone")
    if args.continuous and args.until is not None:
        parser.error("--continuous cannot be combined with --until")
    if args.continuous is None:
        args.continuous = args.until is None
    torch.set_num_threads(args.cpu_threads)
    cfg = load_config(args.config)
    dri = cfg.learning.dri_v2
    actor_directory = args.output / "dri-actors"
    if args.collect_workers is None:
        args.collect_workers = 3 if dri else 5
    if args.collect_workers > 1:
        try:
            split_games(args.concurrent_games or cfg.collection.concurrent_games, args.collect_workers)
        except ValueError as exc:
            parser.error(str(exc))
    elif cfg.collection.inference_dtype != "float32":
        # The in-process runtime is also the FP32 training model.
        parser.error("collection.inference_dtype other than float32 needs --collect-workers > 1")
    elif cfg.collection.carry_over_games:
        parser.error("collection.carry_over_games needs --collect-workers > 1")
    if cfg.collection.carry_over_games and cfg.regret is not None:
        parser.error("collection.carry_over_games does not support regret restarts")
    monitor =load_seeds(args.seeds, split="monitor")
    if len(monitor) < max(cfg.run.screen_pairs, cfg.run.confirmation_pairs):
        parser.error(
            "seed manifest needs enough distinct monitoring prefixes for screen and confirmation"
        )
    seconds = float("inf") if args.continuous else (
        cfg.run.hours * 3600
        if args.until is None
        else args.until.timestamp() - time.time()
    )
    if seconds <= cfg.run.reserve_minutes * 60:
        parser.error("deadline must leave time beyond the configured reserve")
    state_path = args.output / "state.json"
    with (
        run_lock(args.output),
        ExitStack() as resources,
        StopBudget(
            seconds=seconds,
            reserve_seconds=cfg.run.reserve_minutes * 60,
            drain_seconds=cfg.run.drain_minutes * 60,
            hard_exit=not args.continuous,
        ) as budget,
    ):
        saved_config_id, previous_learning = cfg.identifier, None
        if args.resume:
            state = json.loads(state_path.read_text())
            if args.previous_config and state["config_id"] != cfg.identifier:
                previous = load_config(args.previous_config)
                changed = sorted(
                    k for k, v in asdict(cfg).items() if asdict(previous)[k] != v
                )
                # Playout-cap fields only change how each new move is searched, so a run
                # can switch them on (e.g. fast play-out of decided games) and keep its buffer.
                collection = sorted(
                    k for k, v in asdict(cfg.collection).items()
                    if asdict(previous.collection)[k] != v
                )
                if not set(changed) <= {"learning", "replay", "collection"} or not set(
                    collection
                ) <= set(CollectionConfig.RESUMABLE_FIELDS):
                    raise ValueError(
                        "--previous-config may differ only in learning, replay and the "
                        f"playout-cap/carry-over collection fields: {changed} {collection}"
                    )
                saved_config_id, previous_learning = previous.identifier, previous.learning
            if state["config_id"] != saved_config_id or state[
                "seed_manifest"
            ] != file_hash(args.seeds):
                raise ValueError("run configuration or seed manifest changed")
            state["config_id"] = cfg.identifier
            if state.get("halted"):
                raise RuntimeError(
                    "automatic learning was halted; investigate the recorded failure before starting another run"
                )
            checkpoint = Path(state["checkpoint"])
        else:
            if state_path.exists():
                raise FileExistsError("run exists; use --resume")
            checkpoint = args.initialize
            state = dict(
                schema_version=1,
                config_id=cfg.identifier,
                seed_manifest=file_hash(args.seeds),
                iteration=0,
                phase="collect",
                halted=False,
            )
        switching_dri = previous_learning is not None and previous_learning.dri_v2 != dri
        if not args.resume and dri:
            state.update(dri_start=0, dri_history=[])
        if args.resume and not (args.output / "stream" / "consumer.json").exists():
            raise FileNotFoundError("stream consumer state missing; refusing source rewind")
        start_sampler = resources.enter_context(
            StreamingStarts(
                args.output / "stream", cfg, should_stop=lambda: not budget.launch(),
                # Collection journals launches before each replay flush instead.
                durable_launches=cfg.regret is not None,
                **({"continue_from": [d / "stream" for d in args.stream_from]} if args.stream_from else {}),
            )
        )
        if args.resume and state.get("stream_identity") != start_sampler.identity:
            raise ValueError("run and stream identities disagree")
        start_sampler.warm()
        state["stream_identity"] = start_sampler.identity
        runtime, max_positions = load_runtime(cfg, checkpoint, args.device)
        workers = None
        if args.collect_workers > 1:
            workers = resources.enter_context(
                CollectionWorkers(
                    count=args.collect_workers,
                    config=cfg,
                    checkpoint=checkpoint,
                    device=args.device,
                    directory=args.output / "collect-workers",
                    cpu_threads=args.cpu_threads,
                    startup_timeout=args.worker_startup_timeout,
                    progress_timeout=args.worker_progress_timeout,
                    shutdown_timeout=args.worker_shutdown_timeout,
                    should_stop=budget.stop,
                )
            )
        if args.resume and state.get("frozen_evaluator_id"):
            raise ValueError("frozen-evaluator runs are no longer supported")
        store = SelfPlayStore(args.output / "replay", **asdict(cfg.replay))
        trainer = Stage2Trainer(
            model=runtime.model,
            config=cfg.learning,
            move_vocab=runtime.move_vocab,
            encoder=runtime.encoder,
            device=runtime.device,
            max_positions=max_positions,
            run_seed=cfg.run.seed,
            compile_model=args.compile_training,
        )
        if args.resume:
            restored = trainer.resume(
                checkpoint,
                store=store,
                config_id=saved_config_id,
                previous_learning=previous_learning,
            )
            order = ("collect", "train", "evaluate")
            saved_at = (restored["iteration"], order.index(restored["phase"]))
            published_at = (state["iteration"], order.index(state["phase"]))
            if saved_at > published_at:
                raise ValueError("checkpoint and published phase disagree")
            if saved_at < published_at:
                # Only full trainer states are resume points; after a crash the run
                # redoes the training since the last one. Replay data and the start
                # stream stay as they are; the current best remains the screen anchor.
                print(
                    f"Resuming from the last full checkpoint (iteration "
                    f"{restored['iteration']}, {restored['phase']}); state.json was at "
                    f"iteration {state['iteration']}, {state['phase']}",
                    flush=True,
                )
                kept = {k: state[k] for k in ("best", "best_id") if k in state}
                if kept and not Path(kept["best"]).exists():
                    kept = {}
                state = dict(restored, config_id=cfg.identifier, **kept)
                if "actor_id" not in state:
                    # The initial actor-000000.pt is saved before its own hash is known;
                    # initialization then sets actor_id to that file's hash.
                    state["actor_id"] = file_hash(checkpoint)
                ema_actor = state.get("ema_actor")
                if ema_actor and not Path(ema_actor).exists():
                    # Pruned since; the full state holds the same EMA weights.
                    atomic_checkpoint(ema_actor, dict(model=trainer.ema_state_dict()))
                    state["ema_actor_id"] = file_hash(ema_actor)
                if not switching_dri:
                    atomic_json(state_path, state)
            if switching_dri:
                if state["phase"] != "collect" or saved_at != published_at:
                    raise ValueError("switch DRI-V2 at a fully checkpointed collection boundary")
                if not dri:
                    state.pop("dri_start", None)
                    state.pop("dri_history", None)
                elif not previous_learning.dri_v2 or previous_learning.dri_v2.lag != dri.lag:
                    state.update(dri_start=state["iteration"], dri_history=[])
            elif dri and any(restored.get(k) != state.get(k) for k in ("dri_history", "dri_start")):
                raise ValueError("DRI-V2 history differs from the full checkpoint")
            if dri:
                _dri_reference(state, actor_directory, dri)
        else:
            if args.initialize_optimizer:
                trainer.initialize_optimization(checkpoint)
            actor = args.output / "actor-000000.pt"
            state.update(actor=str(actor), best=str(actor), checkpoint=str(actor))
            trainer.checkpoint(
                actor, progress=state, store=store, config_id=cfg.identifier
            )
            state["actor_id"] = file_hash(actor)
            state["best_id"] = state["actor_id"]
            if args.screen_best:
                best = args.output / "best-000000.pt"
                shutil.copyfile(args.screen_best, best)
                state.update(best=str(best), best_id=file_hash(best))
            atomic_json(state_path, state)

        # (iteration, phase) of the newest full trainer state on disk.
        full_at = [(state["iteration"], state["phase"])]
        # The current actor's weights, serialized once in RAM: their hash is the
        # actor id, and a saved actor file is a copy of these bytes.
        staging_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else args.output
        key = hashlib.sha1(str(args.output.resolve()).encode()).hexdigest()[:12]
        staged = staging_root / f"imba-chess-actor-{key}.pt"
        resources.callback(staged.unlink, missing_ok=True)

        def stage_actor():
            atomic_checkpoint(staged, dict(model=trainer.model.state_dict()))
            state["actor_id"] = file_hash(staged)

        def save_actor():
            """Write the evaluate-phase actor (weights for the next iteration) and
            its EMA to the run directory, if they are not there already."""
            actor = args.output / f"actor-{state['iteration'] + 1:06d}.pt"
            if state.get("actor") != str(actor):
                if not staged.exists():
                    stage_actor()  # Lost with RAM across a restart; same weights.
                temporary = actor.with_name(actor.name + ".tmp")
                shutil.copyfile(staged, temporary)
                with temporary.open("rb+") as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary, actor)
                state["actor"] = str(actor)
            save_ema()
            atomic_json(state_path, state)

        def save_ema():
            if trainer.ema is None:
                return
            ema_actor = args.output / f"ema-{state['iteration'] + 1:06d}.pt"
            if state.get("ema_actor") != str(ema_actor):
                atomic_checkpoint(ema_actor, dict(model=trainer.ema_state_dict()))
                state.update(ema_actor=str(ema_actor), ema_actor_id=file_hash(ema_actor))

        def publish_checkpoint(suffix=""):
            path = (
                args.output
                / f"state-{state['iteration']:06d}-{state['phase']}-{trainer.steps:09d}{suffix}.pt"
            )
            state["checkpoint"] = str(path)
            trainer.checkpoint(
                path, progress=dict(state), store=store, config_id=cfg.identifier
            )
            atomic_json(state_path, state)
            full_at[0] = (state["iteration"], state["phase"])
            prune()

        def prune():
            keep = {
                str(Path(state[k]).resolve())
                for k in ("actor", "best", "checkpoint", "ema_actor")
                if k in state
            }
            recovery = sorted(
                args.output.glob("state-*.pt"),
                key=lambda p: (p.stat().st_mtime_ns, p.name),
                reverse=True,
            )
            keep.update(
                (str(p.resolve()) for p in recovery[: args.keep_recovery_checkpoints])
            )
            for old in args.output.glob("*.pt"):
                if str(old.resolve()) not in keep:
                    old.unlink()

        def log(metrics):
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            iteration=state["iteration"],
                            phase=state["phase"],
                            **metrics,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
            print(metrics, flush=True)

        if switching_dri:
            # Publish the new optimizer/config pairing before any more collection.
            # A distinct path leaves the old state usable until the atomic switch.
            publish_checkpoint(suffix=f"-recipe-{cfg.identifier[:12]}")

        log(
            dict(
                event="run_start",
                dri_v2=asdict(dri) if dri else None,
                concurrent_games=args.concurrent_games
                or cfg.collection.concurrent_games,
                inference_options=getattr(runtime, "options", {}),
                training_compiled=trainer.compile_enabled,
                cpu_threads=torch.get_num_threads(),
                collect_workers=args.collect_workers,
                worker_startup_timeout=args.worker_startup_timeout,
                worker_progress_timeout=args.worker_progress_timeout,
                worker_shutdown_timeout=args.worker_shutdown_timeout,
                until=args.until.isoformat() if args.until else None,
                continuous=args.continuous,
                checkpoint_seconds=args.checkpoint_seconds,
                save_every=args.save_every,
                keep_recovery_checkpoints=args.keep_recovery_checkpoints,
                screen_seconds=args.screen_seconds,
                screen_games=args.screen_games,
                defer_confirmation=args.defer_confirmation,
                observe_only_screen=args.observe_only_screen,
            )
        )

        def finish_iteration():
            state.update(iteration=state["iteration"] + 1, phase="collect")
            atomic_json(state_path, state)
            prune()
            pinned = set(store.active_shards())
            actors = _dri_files(state)
            for path in args.output.glob("*.pt"):
                # Memory-mapped: only the shard list is read, not the tensors.
                saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
                pinned.update(saved.get("replay_shards", []))
                actors.update(_dri_files(saved.get("progress", {})))
                del saved
            for path in actor_directory.glob("actor-" + "[0-9a-f]" * 64 + ".pt"):
                if path.name not in actors:
                    path.unlink()
            store.collect_garbage(pinned_shards=pinned)

        next_screen = time.monotonic() + (args.screen_seconds or 0)
        while state["iteration"] < args.max_iterations and (not budget.stop()):
            if state["phase"] == "collect":
                if not budget.launch():
                    break
                metrics = CollectionMetrics()
                for summary in store.phase_summaries(
                    iteration=state["iteration"], actor_id=state["actor_id"]
                ):
                    metrics.done(summary)

                def record_game(game):
                    if game["status"] == "completed":
                        trainer.prepare(game)
                    else:
                        log(
                            dict(
                                game_id=game["game_id"],
                                status=game["status"],
                                reason=game["termination"],
                                searched_positions=game.get("searched_positions", 0),
                                error=game.get("error"),
                            )
                        )

                reference = _dri_reference(state, actor_directory, dri) if dri else None
                if dri:
                    log(dict(event="dri_reference",
                             dri_warmup_remaining=dri.lag - len(state["dri_history"]),
                             dri_actor=reference["actor_id"] if reference else None))
                metrics = (workers.collect if workers else collect)(
                    **({"dri_reference": reference} if dri else {}),
                    runtime=runtime,
                    config=cfg,
                    actor_id=state["actor_id"],
                    store=store,
                    max_positions=max_positions,
                    should_launch=budget.launch,
                    should_stop=budget.stop_collection,
                    iteration=state["iteration"],
                    skip_ids=store.seen,
                    metrics=metrics,
                    on_game=record_game,
                    start_sampler=start_sampler,
                    **{"concurrent_games": args.concurrent_games}
                    if args.concurrent_games is not None
                    else {},
                )
                log(metrics.report())
                log(start_sampler.report())
                if not cfg.collection.phase_complete(metrics.counts):
                    publish_checkpoint()
                    break
                if dri:
                    _remember_actor(state, actor_directory, dri, runtime.model)
                start_sampler.finish_phase(keep=workers.carried_ids if workers else frozenset())
                # Counted once, persisted with the collect -> train transition.
                state["games_since_screen"] = (
                    state.get("games_since_screen", 0) + metrics.counts["completed_games"]
                )
                exposure_budget = int(
                    metrics.counts["training_positions"] * cfg.learning.reuse
                )
                if cfg.learning.gradient_accumulation > 1:
                    # An accumulated step can overshoot a phase's budget by up
                    # to one step; charge that overshoot to the next phase so
                    # long-run reuse matches the configuration.
                    exposure_budget -= state.get("exposure_carry", 0)
                trainer.begin_phase(
                    store, iteration=state["iteration"], exposure_budget=exposure_budget
                )
                state.update(phase="train", exposure_budget=exposure_budget)
                atomic_json(state_path, state)
            if state["phase"] == "train":
                last_save = time.monotonic()

                def step(metrics):
                    nonlocal last_save
                    log(metrics)
                    if time.monotonic() - last_save >= args.checkpoint_seconds:
                        publish_checkpoint()
                        last_save = time.monotonic()

                trainer.train(
                    store,
                    exposure_budget=state["exposure_budget"],
                    should_stop=lambda: budget.stop()
                    or (
                        time.monotonic() >= budget.deadline - 60
                        if args.until is not None
                        else not budget.launch()
                    ),
                    on_step=step,
                )
                if torch.cuda.is_available():
                    # Return training activation memory before collection workers restart.
                    torch.cuda.empty_cache()
                if trainer.phase_exposures < state["exposure_budget"]:
                    publish_checkpoint()
                    break
                if cfg.learning.gradient_accumulation > 1:
                    state["exposure_carry"] = (
                        trainer.phase_exposures - state["exposure_budget"]
                    )
                state["phase"] = "evaluate"
                stage_actor()
                if (state["iteration"] + 1) % args.save_every == 0:
                    actor = args.output / f"actor-{state['iteration'] + 1:06d}.pt"
                    state.update(actor=str(actor), checkpoint=str(actor))
                    # The full state holds the EMA too (scripts/extract_ema.py writes it
                    # out for evaluation); only screens write their own EMA file.
                    trainer.checkpoint(
                        actor, progress=dict(state), store=store, config_id=cfg.identifier
                    )
                    full_at[0] = (state["iteration"], state["phase"])
                atomic_json(state_path, state)
            if state["phase"] == "evaluate":
                screen_path = args.output / f"screen-{state['iteration']:06d}.json"
                screen_deferred = (
                    time.monotonic() < next_screen
                    if args.screen_seconds is not None
                    else state.get("games_since_screen", 0) < args.screen_games
                )
                if screen_deferred and (not screen_path.exists()):
                    log(
                        dict(
                            decision="screen_deferred",
                            screen_seconds=args.screen_seconds,
                            screen_games=args.screen_games,
                            games_since_screen=state.get("games_since_screen", 0),
                        )
                    )
                    finish_iteration()
                    continue
                save_actor()
                best, _ = load_runtime(cfg, Path(state["best"]), args.device)
                common = dict(
                    candidate=runtime,
                    best=best,
                    candidate_id=state["actor_id"],
                    best_id=state["best_id"],
                    seeds=monitor,
                    config=cfg,
                    max_positions=max_positions,
                    # Observe-only screens never promote, so a game that hits the context
                    # or ply limit is scored as a draw rather than halting the run.
                    adjudicate_limits=args.observe_only_screen,
                    should_stop=(lambda: budget.stop() or not budget.launch())
                    if args.until
                    else budget.stop,
                )
                try:
                    screen = evaluate_pair_checkpoints(
                        **common, output=screen_path, pairs=cfg.run.screen_pairs
                    )
                    ema_actor = args.output / f"ema-{state['iteration'] + 1:06d}.pt"
                    ema_screen = None
                    if screen is not None and state.get("ema_actor") == str(ema_actor):
                        # Observation only: the EMA never replaces the collecting actor.
                        # Free the raw screen's decode workspace before the EMA builds its own.
                        getattr(runtime, "clear_caches", lambda: None)()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        ema_runtime, _ = load_runtime(cfg, ema_actor, args.device)
                        ema_screen = evaluate_pair_checkpoints(
                            **dict(common, candidate=ema_runtime,
                                   candidate_id=state["ema_actor_id"]),
                            output=args.output / f"screen-ema-{state['iteration']:06d}.json",
                            pairs=cfg.run.screen_pairs,
                        )
                        getattr(ema_runtime, "clear_caches", lambda: None)()
                        del ema_runtime
                        if ema_screen is None:
                            del best, common
                            break
                    confirmation = None
                    if (
                        screen
                        and screen["score"] > 0.5
                        and (screen["upper"] >= 0.45)
                        and (not args.defer_confirmation)
                        and (not args.observe_only_screen)
                    ):
                        confirmation = evaluate_pair_checkpoints(
                            **common,
                            output=args.output
                            / f"confirmation-{state['iteration']:06d}.json",
                            pairs=cfg.run.confirmation_pairs,
                        )
                        if confirmation is None:
                            del best, common
                            break
                except EvaluationProtocolError as exc:
                    state.update(
                        halted=True, halt_reason="evaluation_protocol", error=str(exc)
                    )
                    atomic_json(state_path, state)
                    log(dict(error=str(exc), decision="protocol_stop"))
                    del best, common
                    break
                del best, common
                # Return screen search memory (the decode workspace arena) before
                # collection workers restart, as the workers do after each phase.
                getattr(runtime, "clear_caches", lambda: None)()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if screen is None:
                    break
                recommended_action = decision(screen, confirmation)
                action = (
                    "observe_only" if args.observe_only_screen else recommended_action
                )
                log(
                    dict(
                        screen=screen,
                        **({"ema_screen": ema_screen} if ema_screen is not None else {}),
                        confirmation=confirmation,
                        decision=action,
                        recommended_decision=recommended_action,
                        confirmation_deferred=bool(
                            args.defer_confirmation and screen["score"] > 0.5
                        ),
                    )
                )
                if action == "rollback_stop":
                    state.update(
                        actor=state["best"], actor_id=state["best_id"], halted=True
                    )
                    atomic_json(state_path, state)
                    break
                if action == "promote":
                    state.update(best=state["actor"], best_id=state["actor_id"])
                next_screen = time.monotonic() + (args.screen_seconds or 0)
                state["games_since_screen"] = 0
                finish_iteration()
        if full_at[0] != (state["iteration"], state["phase"]):
            # Graceful stops never lose training: save the current full state.
            publish_checkpoint()
        print(
            f"Stopped at iteration {state['iteration']}, phase {state['phase']}; "
            + (
                "halted: investigate recorded failure"
                if state.get("halted")
                else "resume with --resume"
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
