"""Continue Preference Transfer from V1 at 1301 to 1751 with only the main value loss.

Run from the repository root. Repeating the command resumes the same campaign.
Create artifacts/preference-v2/long/STOP to pause after the current block.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from imba_chess.config import load_repo_config
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.data.self_play_store import atomic_json
from imba_chess.model import build_chess_model, build_hstu_chess_config
from imba_chess.optim import build_decay_param_groups
from imba_chess.self_play.config import LearningConfig, load_config
from imba_chess.self_play.evaluation import evaluate_pair_checkpoints
from imba_chess.self_play.runtime import load_runtime, run_lock
from imba_chess.self_play.seeds import file_hash, load_seeds
from imba_chess.self_play.trainer import atomic_checkpoint

SOURCE = Path("artifacts/preference-v1/long/rl")
OUT = Path("artifacts/preference-v2/long")
RUN = OUT / "rl"
PREVIOUS = Path("config/self_play_preference_v1.toml")
CONFIG = Path("config/self_play_preference_v2.toml")
SEEDS = Path("artifacts/corpus/v4_self_play_seeds_4096.json")
START = 1301
END = 1751


def read(path):
    return json.loads(path.read_text())


def ema(i):
    return OUT / f"ema-{i:06}.pt"


def drop_auxiliary_moments(model, optimizer, learning):
    """Project the old optimizer groups onto the trainable parameters by identity.

    PyTorch restores moments by group order. The auxiliary weight and bias are
    in different groups and neither is guaranteed to be the last entry.
    """
    before = build_decay_param_groups(model, weight_decay=learning.weight_decay)
    frozen = {id(p) for p in model.auxiliary_value_head.parameters()}
    removed = set()
    for group, source in zip(optimizer["param_groups"], before, strict=True):
        keep = []
        for key, param in zip(group["params"], source["params"], strict=True):
            moments = optimizer["state"].get(key, {})
            for name in ("exp_avg", "exp_avg_sq"):
                if name in moments and moments[name].shape != param.shape:
                    raise ValueError("V1 optimizer parameter order mismatch")
            if id(param) in frozen:
                removed.add(id(param))
                optimizer["state"].pop(key, None)
            else:
                keep.append(key)
        group["params"] = keep
    if not frozen or removed != frozen:
        raise ValueError("Missing V1 auxiliary parameters")


def fork():
    """Copy replay, stream cursor and full optimizer state without sharing writable files."""
    tmp = OUT / "initializing"
    with run_lock(SOURCE):
        state = read(SOURCE / "state.json")
        previous = load_config(PREVIOUS)
        if (state["iteration"] != START or state["phase"] != "collect" or state["halted"]
                or state["config_id"] != previous.identifier):
            raise ValueError("Expected the paused V1 collection at iteration 1301")
        current = load_config(CONFIG)
        if replace(previous, learning=replace(previous.learning, auxiliary_value_weight=0.0)) != current:
            raise ValueError("Only the auxiliary value weight should change")
        saved = torch.load(state["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
        if (saved["progress"] != state or saved["config_id"] != previous.identifier
                or LearningConfig(**saved["learning_config"]) != previous.learning):
            raise ValueError("Checkpoint and published phase disagree")
        repo = load_repo_config(previous.base_config)
        vocab = MoveVocab.load(repo.vocab.path)
        model = build_chess_model(build_hstu_chess_config(repo.model, move_vocab_size=len(vocab)), vocab=vocab)
        model.load_state_dict(saved["model"], strict=True)
        drop_auxiliary_moments(model, saved["optimizer"], previous.learning)
        state["config_id"] = saved["config_id"] = current.identifier
        saved["learning_config"] = asdict(current.learning)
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
    paired_match(ema(i), ema(START), CONFIG, OUT / f"h2h-{i:06}.json")


def paired_match(candidate, baseline, config, output):
    torch.set_num_threads(1)
    cfg = load_config(config)
    cfg = replace(cfg, collection=replace(cfg.collection, concurrent_games=16))
    a, n = load_runtime(cfg, candidate, "cuda")
    b, m = load_runtime(cfg, baseline, "cuda")
    result = evaluate_pair_checkpoints(
        candidate=a, best=b, candidate_id=file_hash(candidate), best_id=file_hash(baseline),
        seeds=load_seeds(SEEDS, "monitor"), config=cfg, max_positions=min(n, m),
        output=output, pairs=200, adjudicate_limits=True)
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
    if (END - i) % 100 == 0:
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
        run("run_self_play", "--config", CONFIG, "--resume",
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
