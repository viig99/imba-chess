"""Continue V3 through 1951. Run from the repository root after preference_v3.py.

Repeat to resume. The original V2 benchmark pins the engine and model config.
A STOP file in the V3 run directory pauses at a block boundary.
"""
import argparse
import subprocess
import sys

import preference_v3 as c


def ema(i):
    return c.OUT / f"ema-{i:06}.pt"


def report(i, opponent):
    return c.OUT / f"h2h-{i:06}-vs-{opponent:06}.json"


def extend():
    state_path = c.OUT / "rl/state.json"
    stop = c.OUT / "STOP"
    state = c.read(state_path)
    cfg = c.load_config(c.CONFIG)
    if (not c.END <= state["iteration"] <= 1951 or state["config_id"] != cfg.identifier
            or state["halted"]):
        raise ValueError("Unexpected V3 run")
    if stop.exists():
        return
    if state["iteration"] == c.END:
        if state["phase"] != "collect":
            raise ValueError("Finish the 1751 evaluation before extending V3")
        c.evaluate(c.END, state["checkpoint"])
    c.stockfish(c.END, ema(c.END), cfg.base_config)
    for end, opponents in ((1851, [1751]), (1951, [1851, 1751])):
        if c.read(state_path)["iteration"] > end:
            continue
        if stop.exists():
            return
        c.campaign(end=end)
        if stop.exists():
            return
        state = c.read(state_path)
        if state["iteration"] != end or state["phase"] != "collect" or state["halted"]:
            raise RuntimeError("Stopped before the next evaluation boundary")
        for opponent in opponents:
            if stop.exists():
                return
            path = report(end, opponent)
            if not path.exists() or "interval" not in c.read(path):
                subprocess.run([sys.executable, "-u", __file__, "--match", str(end), str(opponent)],
                               check=True)
    if not stop.exists():
        c.stockfish(1951, ema(1951), cfg.base_config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", nargs=2, type=int)
    args = parser.parse_args()
    if args.match:
        i, opponent = args.match
        c.paired_match(ema(i), ema(opponent), c.CONFIG, report(i, opponent))
    else:
        with c.run_lock(c.OUT):
            extend()
