"""Continue V3 from 2126 with fixed beta 15. Repeat this command to resume.

Request a block-boundary pause with the source campaign's STOP file first.
The destination has its own STOP file and never updates the V3 checkpoints.
"""

import argparse
import fcntl
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from preference_campaign import paired_match, read, run
from preference_v3 import publish, stockfish

from imba_chess.self_play.config import LearningConfig, load_config
from imba_chess.self_play.runtime import run_lock
from imba_chess.self_play.trainer import atomic_checkpoint

SOURCE = Path("artifacts/preference-v3/long")
OUT = Path("artifacts/preference-beta15/long")
PREVIOUS = Path("config/self_play_preference_v3.toml")
CONFIG = Path("config/self_play_preference_beta15.toml")
START, END = 2126, 2151
OPPONENTS = (START, 2051, 1951, 1601)


def ema(i):
    return (OUT if i >= START else SOURCE) / f"ema-{i:06}.pt"


def report(opponent):
    return OUT / f"h2h-{END:06}-vs-{opponent:06}.json"


def prepare():
    src = SOURCE / "rl"
    stop = SOURCE / "STOP"
    if not stop.exists():
        raise ValueError("Request a V3 pause before starting beta 15")
    print(f"Waiting for V3 to finish iteration {START}", flush=True)
    with (SOURCE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with run_lock(src):
            if (OUT / "STOP").exists():
                return
            old, new = load_config(PREVIOUS), load_config(CONFIG)
            if new != replace(
                old, learning=replace(old.learning, preference_beta=15.0)
            ):
                raise ValueError("Only preference_beta may change")
            state = read(src / "state.json")
            if (
                state["iteration"] != START
                or state["phase"] != "collect"
                or state["halted"]
                or state["config_id"] != old.identifier
                or not stop.exists()
            ):
                raise ValueError(f"Expected paused V3 at {START}")
            saved = torch.load(
                state["checkpoint"], map_location="cpu", mmap=True, weights_only=False
            )
            if (
                saved["stage2_schema"] != 1
                or saved["progress"] != state
                or saved["config_id"] != old.identifier
                or LearningConfig(**saved["learning_config"]) != old.learning
                or saved["replay_active"]
                != read(src / "replay/manifest.json")["active"]
                or not all(
                    (src / "replay" / f).is_file() for f in saved["replay_shards"]
                )
                or read(src / "stream/consumer.json")["identity"]
                != state["stream_identity"]
            ):
                raise ValueError("V3 checkpoint, replay or stream mismatch")
            with TemporaryDirectory(dir=OUT) as scratch:
                baseline = Path(scratch) / ema(START).name
                atomic_checkpoint(baseline, {"model": saved["ema_model"]})
                publish(src, state, saved, new, baseline, destination=OUT)


def campaign():
    stop = OUT / "STOP"
    directory = OUT / "rl"
    if not directory.exists() and not stop.exists():
        prepare()
    if stop.exists():
        return
    cfg = load_config(CONFIG)
    state_path = directory / "state.json"
    for target in (START + 10, END):
        state = read(state_path)
        if (
            state["config_id"] != cfg.identifier
            or state["halted"]
            or not START <= state["iteration"] <= END
        ):
            raise ValueError("Unexpected beta 15 run")
        if stop.exists():
            return
        if state["iteration"] > target:
            continue
        if state["iteration"] < target:
            run(
                "run_self_play",
                "--config",
                CONFIG,
                "--resume",
                "--output",
                directory,
                "--collect-workers",
                3,
                "--concurrent-games",
                96,
                "--screen-games",
                1000000000,
                "--save-every",
                1,
                "--max-iterations",
                target,
            )
            state = read(state_path)
        if stop.exists():
            return
        if (
            state["iteration"] != target
            or state["phase"] != "collect"
            or state["halted"]
            or state["config_id"] != cfg.identifier
        ):
            raise RuntimeError("Trainer returned before evaluation boundary")
        if not ema(target).exists():
            run(
                "extract_ema",
                "--checkpoint",
                state["checkpoint"],
                "--output",
                ema(target),
            )
        if not (OUT / f"golden-{target:06}.json").exists():
            run(
                "preference_gate",
                "golden",
                "--iteration",
                target,
                "--baseline",
                START,
                "--ema-dir",
                OUT,
            )
    for opponent in OPPONENTS:
        if stop.exists():
            return
        if not report(opponent).exists() or "interval" not in read(report(opponent)):
            run("preference_beta15", "--match", opponent)
    if not stop.exists():
        stockfish(END, ema(END), cfg.base_config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=int, choices=OPPONENTS)
    args = parser.parse_args()
    if args.match:
        paired_match(ema(END), ema(args.match), CONFIG, report(args.match))
    else:
        with run_lock(OUT):
            campaign()
