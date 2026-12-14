"""Durable full-validation early stopping for supervised continuation runs."""
import json
import math
from pathlib import Path

import torch


def fresh_plateau(games):
    return dict(iteration=0, games=games, tokens=None, patience=3, stale=0, stopped=False,
                thresholds=dict(loss_ce=-.002, value_loss=-.001, top1_acc=.001, top10_acc=.0005),
                anchor={}, best_loss=None, best_iteration=0, history=[])


def update_plateau(state, metrics, iteration):
    """Accumulate small gains against each metric's last significant improvement."""
    if iteration <= state["iteration"]:
        raise ValueError("Expected a new full validation")
    if state["tokens"] is None:
        state = dict(state, tokens=int(metrics["token_count"]))
    if int(metrics["game_count"]) != state["games"] or int(metrics["token_count"]) != state["tokens"]:
        raise ValueError("Validation split changed")
    anchor = state["anchor"].copy()
    gains = []
    values = {}
    for key, threshold in state["thresholds"].items():
        value = float(metrics[key])
        if not math.isfinite(value) or not math.isfinite(threshold) or threshold == 0:
            raise ValueError(f"Invalid metric or threshold for {key}")
        values[key] = value
        if key not in anchor or (value - anchor[key]) / threshold >= 1:
            anchor[key] = value
            gains.append(key)
    stale = 0 if gains else state["stale"] + 1
    best = state["best_loss"] is None or values["loss_ce"] < state["best_loss"]
    return dict(state, iteration=iteration, anchor=anchor, stale=stale,
                best_loss=values["loss_ce"] if best else state["best_loss"],
                best_iteration=iteration if best else state["best_iteration"],
                stopped=stale >= state["patience"],
                history=[*state["history"], dict(iteration=iteration, improved=gains, **values)])


def record_validation(path: Path, metrics, iteration, model):
    state = update_plateau(json.loads(path.read_text()), metrics, iteration)
    if state["best_iteration"] == iteration:
        best = path.parent / "best_policy.pt"
        tmp = best.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), iteration=iteration), tmp)
        tmp.replace(best)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(path)
    print(f"Validation plateau {state['stale']}/{state['patience']}, "
          f"best policy loss {state['best_loss']:.6f} at step {state['best_iteration']}", flush=True)
    return state["stopped"]
