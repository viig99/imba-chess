"""Fork the stopped V2 checkpoint once, then run 500 Preference Transfer V1 iterations.

Run from the repository root. Repeating the command resumes the same campaign.
Create artifacts/preference-v1/long/STOP to pause after the current block.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from imba_chess.data.self_play_store import atomic_json
from imba_chess.self_play.config import load_config
from imba_chess.self_play.evaluation import evaluate_pair_checkpoints
from imba_chess.self_play.runtime import load_runtime, run_lock
from imba_chess.self_play.seeds import file_hash, load_seeds
from imba_chess.self_play.trainer import atomic_checkpoint

SOURCE = Path("artifacts/square768_v2/rl")
OUT = Path("artifacts/preference-v1/long")
RUN = OUT / "rl"
PREVIOUS = Path("config/self_play_square768_v2.toml")
CONFIG = Path("config/self_play_preference_v1.toml")
SEEDS = Path("artifacts/corpus/v4_self_play_seeds_4096.json")
START = 1251
END = START + 500


def read(path):
    return json.loads(path.read_text())


def ema(i):
    return OUT / f"ema-{i:06}.pt"


def fork():
    """Copy replay, stream cursor and full optimizer state without sharing writable files."""
    tmp = OUT / "initializing"
    with run_lock(SOURCE):
        state = read(SOURCE / "state.json")
        previous = load_config(PREVIOUS)
        if (state["iteration"] != START or state["phase"] != "collect" or state["halted"]
                or state["config_id"] != previous.identifier):
            raise ValueError("Expected the paused V2 collection at iteration 1251")
        expected = replace(previous, learning=replace(
            previous.learning, preference_transfer=True, policy_surprise_enabled=False))
        if expected != load_config(CONFIG):
            raise ValueError("Only the policy objective should change")
        saved = torch.load(state["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
        if saved["progress"] != state or saved["steps"] != 52900:
            raise ValueError("Checkpoint and published phase disagree")
        tmp.mkdir()
        for name in ("stream", "replay"):
            shutil.copytree(SOURCE / name, tmp / name)
        for key in ("actor", "best", "checkpoint"):
            src = Path(state[key])
            state[key] = str(RUN / src.name)
            if key != "checkpoint":
                shutil.copy2(src, tmp / src.name)
        saved["progress"] = state
        atomic_checkpoint(tmp / Path(state["checkpoint"]).name, saved)
        atomic_checkpoint(ema(START), dict(model=saved["ema_model"]))
        atomic_json(tmp / "state.json", state)
        tmp.rename(RUN)


def match(i):
    torch.set_num_threads(1)
    cfg = load_config(CONFIG)
    cfg = replace(cfg, collection=replace(cfg.collection, concurrent_games=16))
    a, n = load_runtime(cfg, ema(i), "cuda")
    b, m = load_runtime(cfg, ema(START), "cuda")
    result = evaluate_pair_checkpoints(
        candidate=a, best=b, candidate_id=file_hash(ema(i)), best_id=file_hash(ema(START)),
        seeds=load_seeds(SEEDS, "monitor"), config=cfg, max_positions=min(n, m),
        output=OUT / f"h2h-{i:06}.json", pairs=200, adjudicate_limits=True)
    if result is None:
        raise RuntimeError("Incomplete match")
    print(result, flush=True)


def run(script, *args):
    cmd = [sys.executable, "-u", f"scripts/{script}.py", *map(str, args)]
    print("Running", *cmd, flush=True)
    subprocess.run(cmd, check=True)


def evaluate(i):
    if not ema(i).exists():
        run("extract_ema", "--checkpoint", RUN / f"actor-{i:06}.pt", "--output", ema(i))
    if not (OUT / f"golden-{i:06}.json").exists():
        run("preference_gate", "golden", "--iteration", i)
    if (i - START) % 100 == 0:
        report = OUT / f"h2h-{i:06}.json"
        if not report.exists() or "interval" not in read(report):
            run("preference_campaign", "--match", i)
    if i == END:
        dest = OUT / f"sf2600-{i:06}"
        if not (dest / "results.json").exists():
            run("run_stockfish_eval", "--checkpoint", ema(i), "--config", load_config(CONFIG).base_config,
                "--out", dest, "--games", 750, "--batch-games", 50, "--seed-base", 1042,
                "--elo", 2600, "--nodes", 40000, "--concurrent-games", 8, "--", "--gumbel-simulations", 512)


def campaign():
    if not RUN.exists():
        fork()
    while not (OUT / "STOP").exists():
        state = read(RUN / "state.json")
        i = state["iteration"]
        if state["halted"] or not START <= i <= END:
            raise RuntimeError("Unexpected campaign state")
        if i > START and (i - START) % 25 == 0 and state["phase"] == "collect":
            evaluate(i)
        if i == END or (OUT / "STOP").exists():
            return
        target = i + 25 - (i - START) % 25
        run("run_self_play", "--config", CONFIG, "--previous-config", PREVIOUS, "--resume",
            "--output", RUN, "--collect-workers", 3, "--concurrent-games", 96,
            "--screen-games", 1000000000, "--save-every", 1, "--max-iterations", target)
        if read(RUN / "state.json")["iteration"] < target:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=int)
    args = parser.parse_args()
    if args.match:
        match(args.match)
    else:
        with run_lock(OUT):
            campaign()
