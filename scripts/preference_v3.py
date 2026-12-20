"""Pause V2 with its STOP marker at 1601, benchmark its EMA, then continue to 1751.

Run from the repository root. A repeat resumes completed Stockfish batches or
the published V3 run. Place STOP in artifacts/preference-v3/long to pause
before the next training block. V2 remains independently resumable.
"""
import argparse
from dataclasses import asdict, replace
import fcntl
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from imba_chess.data.self_play_store import atomic_json, sync_directory
from imba_chess.self_play.config import LearningConfig, load_config
from imba_chess.self_play.runtime import run_lock
from imba_chess.self_play.seeds import file_hash
from imba_chess.self_play.trainer import atomic_checkpoint
from preference_campaign import paired_match, read, run

SOURCE = Path("artifacts/preference-v2/long")
OUT = Path("artifacts/preference-v3/long")
PREVIOUS = Path("config/self_play_preference_v2.toml")
CONFIG = Path("config/self_play_preference_v3.toml")
START, END = 1601, 1751


def benchmark(saved, previous):
    """Extract the exact averaged weights once and bind recoverable batches to them."""
    ema = SOURCE / f"ema-{START:06}.pt"
    if not ema.exists():
        atomic_checkpoint(ema, dict(model=saved["ema_model"]))
    else:
        weights = torch.load(ema, map_location="cpu", weights_only=True, mmap=True)["model"]
        if weights.keys() != saved["ema_model"].keys() or any(
                not torch.equal(t, saved["ema_model"][k]) for k, t in weights.items()):
            raise ValueError("Existing EMA differs from the V2 checkpoint")
    stockfish(START, ema, previous.base_config)
    if not (SOURCE / f"golden-{START:06}.json").exists():
        run("preference_gate", "golden", "--iteration", START)
    return ema


def stockfish(iteration, ema, base_config):
    dest = ema.parent / f"sf2600-{iteration:06}"
    identity = dict(ema=file_hash(ema), stockfish=file_hash(Path("/usr/bin/stockfish")),
                    model_config=file_hash(Path(base_config)))
    if iteration != START:
        reference = read(SOURCE / f"sf2600-{START:06}/inputs.json")
        if any(identity[key] != reference[key] for key in ("model_config", "stockfish")):
            raise ValueError("Stockfish or model config changed since V2")
    path = dest / "inputs.json"
    if path.exists():
        if read(path) != identity:
            raise ValueError("Stockfish benchmark inputs changed")
    elif (dest / "manifest.json").exists():
        raise ValueError("Existing Stockfish match lacks input hashes")
    else:
        atomic_json(path, identity)
    # The evaluation manifest also checks absolute paths. A preserved training
    # snapshot can hold the original copy of the same config.
    manifest = dest / "manifest.json"
    if manifest.exists():
        original = Path(read(manifest)["config"])
        if original != Path(base_config).resolve():
            if not original.is_file() or file_hash(original) != identity["model_config"]:
                raise ValueError("Restore the benchmark's original model config")
            base_config = original
    run("run_stockfish_eval", "--checkpoint", ema, "--config", base_config,
        "--out", dest, "--games", 750, "--batch-games", 50, "--seed-base", 1042,
        "--elo", 2600, "--nodes", 40000, "--concurrent-games", 8,
        "--", "--gumbel-simulations", 512)
    result = read(dest / "results.json")["aggregate"]
    if (result["games"] != 750 or result["batches"] != 15
            or sum(result[k] for k in ("wins", "draws", "losses")) != 750):
        raise RuntimeError("Incomplete Stockfish evaluation")
    print("Stockfish result", iteration, result, flush=True)


def prepare():
    """Wait for the V2 campaign lock, then hold both source locks through publication."""
    src = SOURCE / "rl"
    if not (SOURCE / "STOP").exists():
        raise ValueError("Request V2 pause before the handoff")
    print(f"Waiting for V2 lock release at iteration {START}", flush=True)
    with (SOURCE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with run_lock(src):
            state = read(src / "state.json")
            previous, current = load_config(PREVIOUS), load_config(CONFIG)
            if (state["iteration"] != START or state["phase"] != "collect" or state["halted"]
                    or state["config_id"] != previous.identifier or not (SOURCE / "STOP").exists()):
                raise ValueError(f"Expected paused V2 at iteration {START}")
            expected = replace(previous.learning, value_search_mix=.25, value_future_mix=.5,
                               value_future_plies=8)
            if current != replace(previous, learning=expected):
                raise ValueError("Only the main value assignment may change")
            saved = torch.load(state["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
            if (saved["stage2_schema"] != 1 or saved["progress"] != state
                    or saved["config_id"] != previous.identifier
                    or LearningConfig(**saved["learning_config"]) != previous.learning
                    or saved["replay_active"] != read(src / "replay/manifest.json")["active"]
                    or not all((src / "replay" / f).is_file() for f in saved["replay_shards"])
                    or not (src / "stream/consumer.json").is_file()):
                raise ValueError("V2 checkpoint, replay or stream mismatch")
            ema = benchmark(saved, previous)
            if (OUT / "STOP").exists():
                return
            publish(src, state, saved, current, ema)


def publish(src, state, saved, current, ema, *, destination=None):
    """Copy the complete state. Only destination paths and learning metadata change."""
    destination = OUT if destination is None else destination
    run_dir = destination / "rl"
    with TemporaryDirectory(dir=destination) as scratch:
        tmp = Path(scratch) / "rl"
        for folder in ("stream", "replay"):
            shutil.copytree(src / folder, tmp / folder)
        for key in ("actor", "best", "checkpoint"):
            original = Path(state[key])
            if key != "checkpoint":
                shutil.copy2(original, tmp / original.name)
            state[key] = str(run_dir / original.name)
        state["config_id"] = saved["config_id"] = current.identifier
        saved["learning_config"] = asdict(current.learning)
        saved["progress"] = state
        atomic_checkpoint(tmp / Path(state["checkpoint"]).name, saved)
        atomic_json(tmp / "state.json", state)
        shutil.copy2(ema, Path(scratch) / ema.name)
        (Path(scratch) / ema.name).replace(destination / ema.name)
        tmp.rename(run_dir)
        sync_directory(destination)
    print(destination, "initialized at optimizer step", saved["steps"], flush=True)


def evaluate(i, checkpoint):
    ema = OUT / f"ema-{i:06}.pt"
    if not ema.exists():
        run("extract_ema", "--checkpoint", checkpoint, "--output", ema)
    if not (OUT / f"golden-{i:06}.json").exists():
        run("preference_gate", "golden", "--iteration", i, "--baseline", START, "--ema-dir", OUT)
    if (i - START) % 100 == 50:
        report = OUT / f"h2h-{i:06}.json"
        if not report.exists() or "interval" not in read(report):
            run("preference_v3", "--match", i)


def campaign(end=END):
    run_dir = OUT / "rl"
    if not run_dir.exists() and not (OUT / "STOP").exists():
        prepare()
    while not (OUT / "STOP").exists():
        state = read(run_dir / "state.json")
        i = state["iteration"]
        if state["halted"] or not START <= i <= end or state["config_id"] != load_config(CONFIG).identifier:
            raise ValueError("Unexpected V3 campaign state")
        if i > START and (i - START) % 25 == 0 and state["phase"] == "collect":
            evaluate(i, state["checkpoint"])
        if i == end or (OUT / "STOP").exists():
            return
        target = i + 25 - (i - START) % 25
        run("run_self_play", "--config", CONFIG, "--resume", "--output", run_dir,
            "--collect-workers", 3, "--concurrent-games", 96, "--screen-games", 1000000000,
            "--save-every", 1, "--max-iterations", target)
        if read(run_dir / "state.json")["iteration"] < target:
            raise RuntimeError("V3 trainer returned before its scheduled boundary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=int)
    args = parser.parse_args()
    if args.match:
        paired_match(OUT / f"ema-{args.match:06}.pt", OUT / f"ema-{START:06}.pt",
                     CONFIG, OUT / f"h2h-{args.match:06}.json")
    else:
        with run_lock(OUT):
            campaign()
