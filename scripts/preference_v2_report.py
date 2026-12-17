"""Paired V2 contrasts in percentage points. Positive always favors the first condition."""
import argparse
import json
import numpy as np
import torch

from preference_v2 import MASKS, OUT, SEEDS, atomic_json


def contrasts(arms):
    for arm in arms:
        if arm not in ("main111", "start"):
            yield arm + "_vs_v1", [(arm, "main111")]
    for mode in ("main", "both"):
        yield mode + "_all_vs_none", [(mode+"111", mode+"000")]
        for i, name in enumerate(("80", "90", "95")):
            def remove(bits):
                return bits[:i] + "0" + bits[i+1:]
            yield mode + "_with_" + name, [(mode+m, mode+remove(m)) for m in MASKS if m[i] == "1"]
            yield mode + "_drop_" + name, [(mode+remove("111"), mode+"111")]
            one = "0"*i + "1" + "0"*(2-i)
            yield mode + "_matched_" + name, [(mode+"_matched"+one, mode+"111")]
    yield "light_no_aux", [("both_light000", "main000")]
    yield "light_all_vs_none", [("both_light111", "both_light000")]
    yield "relative_added", [("both"+m, "main"+m) for m in MASKS]
    yield "relative_added_no_aux", [("both000", "main000")]
    yield "replace_aux", [("both000", "main111")]
    yield "relative_vs_policy", [("relative", "policy")]
    yield "full_vs_policy", [("relative_full", "policy")]
    yield "keep_main", [("both000", "relative")]
    yield "v1_vs_start", [("main111", "start")]


def summarize(ref, results):
    # Average paired changes over seeds first. Resample entire games, sharing
    # the same draws across arms. Intervals condition on these training seeds.
    game = ref["game"].numpy()
    root = game % 7 != 0
    child_game = game[ref["idx"].numpy()]
    clear = ref["target"].abs().numpy() >= .05
    results = {arm: [dict(r, clear_gap=r["gap"], close_gap=r["gap"]) for r in runs]
               for arm, runs in results.items()}
    sets = [(game[root], root, ["absolute", "residual", "top1", "value_error_reduction", "wdl"]),
            (child_game, slice(None), ["gap", "choice"]),
            (child_game[clear], clear, ["accuracy", "clear_gap"]),
            (child_game[~clear], ~clear, ["close_gap"])]
    available = [(name, pairs) for name, pairs in contrasts(results)
                 if all(a in results and b in results for a, b in pairs)]
    report = {name: {} for name, _ in available}
    if not report:
        return report
    for groups, mask, metrics in sets:
        if not len(groups):
            continue
        games, ix = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(94)
        draws = rng.multinomial(len(games), np.full(len(games), 1/len(games)), size=4000).astype(float)
        weights = draws / (draws @ np.bincount(ix))[:, None]
        totals, keys = [], []
        for metric in metrics:
            values = {k: np.stack([r[metric].numpy()[mask] for r in runs]) * 100.
                      for k, runs in results.items()}
            for name, pairs in available:
                diff = np.mean([values[a] - values[b] for a, b in pairs], axis=0)
                report[name][metric] = dict(mean=float(diff.mean()), seeds=diff.mean(1).tolist())
                totals.append(np.bincount(ix, weights=diff.mean(0)))
                keys.append((name, metric))
        bounds = np.quantile(weights @ np.stack(totals, axis=1), [.025, .975], axis=0)
        for (name, metric), interval in zip(keys, bounds.T):
            report[name][metric]["ci95"] = interval.tolist()
    return report


def diagnostics(ref, runs):
    """Absolute errors and a check for apparent gap improvements from predicting ties."""
    mask = ref["game"] % 7 != 0
    target = ref["target"]
    clear = target.abs() >= .05
    def measure(item):
        x = item["expected_score"][mask]
        y = item["reference_score"][mask]
        gap = item["predicted_gap"]
        err = (gap - target).abs()
        return dict(position_mae=(x-y).abs().mean(), position_rmse=(x-y).square().mean().sqrt(),
                    gap_mae=err.mean(), predicted_size=gap.abs().mean(),
                    reference_size=target.abs().mean(), clear_mae=err[clear].mean(),
                    close_mae=err[~clear].mean(), accuracy=item["accuracy"][clear].mean(),
                    first_regret=(-target).clamp_min(0).mean(), regret=-item["choice"].mean(),
                    wdl_sq=-item["wdl"][mask].mean())
    output = {}
    for arm, samples in runs.items():
        values = [measure(r["raw"]) for r in samples]
        output[arm] = {k: 100*float(torch.stack([v[k] for v in values]).mean()) for k in values[0]}
    return output


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", action="store_true")
    directory = OUT/"followup" if parser.parse_args().followup else OUT
    arms = json.loads((directory/"config.json").read_text())["arms"]
    ref = torch.load(directory/"reference.pt", weights_only=True)
    runs = {arm: [torch.load(directory/f"{arm}-{s}.pt", weights_only=True) for s in SEEDS]
            for arm in arms if all((directory/f"{arm}-{s}.pt").exists() for s in SEEDS)}
    report = dict(complete=list(runs), units="percentage points, positive favors first",
                  pairs=len(ref["idx"]), clear=int((ref["target"].abs() >= .05).sum()))
    if directory != OUT:
        report["diagnostics"] = diagnostics(ref, runs)
    for kind in ("raw", "ema"):
        results = {k: [r[kind] for r in v] for k, v in runs.items()}
        if kind == "raw":
            results["start"] = [ref["initial"]] * len(SEEDS)
        report[kind] = summarize(ref, results)
        print(kind, "  move   value    gap   choice    clear    top1")
        for name, item in report[kind].items():
            print(f"{name:26}", *(f"{item[k]['mean']:8.4f}" for k in (
                "absolute", "value_error_reduction", "gap", "choice", "accuracy", "top1")))
    atomic_json(directory/"report.json", report)


if __name__ == "__main__":
    main()
