"""Summarize a completed --v4c run without loading the chess model."""

import argparse
import json
from pathlib import Path

import numpy as np

TERMS = ("ce", "anchor", "improvement", "value")


def alignment(records):
    """Summarize each update first, so large gradients don't dominate cosines."""
    gram = np.asarray([r["gram"] for r in records], dtype=np.float64)
    if not np.isfinite(gram).all() or not np.allclose(gram, gram.transpose(0, 2, 1)):
        raise ValueError("Invalid gradient products")
    names = (*TERMS, "policy", "total")
    linear = np.vstack([np.eye(4), [1, 1, 1, 0], [1, 1, 1, 1]])
    products = linear @ gram @ linear.T
    norms = np.sqrt(products.diagonal(axis1=1, axis2=2))
    if not (norms > 0).all():
        raise ValueError("Cosine undefined for a zero gradient")
    cosine = products / norms[:, None, :] / norms[:, :, None]
    pairs = {
        f"{names[i]}_{names[j]}": cosine[:, i, j]
        for i in range(4)
        for j in range(i + 1, 4)
    }
    pairs.update(policy_value=cosine[:, 4, 3], total_value=cosine[:, 5, 3])
    # Project the raw combined direction onto each component. This estimates
    # the first-order sign before any optimizer preconditioning.
    return {
        "n": len(records),
        "mean_norm": dict(zip(names, norms.mean(0).tolist(), strict=True)),
        "mean_cosine": {k: float(v.mean()) for k, v in pairs.items()},
        "negative_count": {k: int((v < 0).sum()) for k, v in pairs.items()},
        "opposed_to_total": {
            name: int((products[:, i, 5] < 0).sum()) for i, name in enumerate(TERMS)
        },
        "max_relative_error": max(r["relative_error"] for r in records),
    }


def summarize(data, arrays):
    trace = data["diagnostic"]
    if tuple(trace["terms"]) != TERMS:
        raise ValueError("Unexpected loss terms")
    seeds = data["seed_order"]
    result = {}
    for arm in data["arms"]:
        steps = [r for r in trace["updates"] if r["arm"] == arm]
        sampled = [r for r in steps if "gram" in r]
        for stride, entries in [(1, steps), (8, sampled)]:
            expected = [(s, t) for s in seeds for t in range(1, 97, stride)]
            if [(r["seed"], r["step"]) for r in entries] != expected:
                raise ValueError("Unexpected observation schedule")
        stats = alignment(sampled)
        stats["by_seed"] = {
            str(s): alignment([r for r in sampled if r["seed"] == s]) for s in seeds
        }
        if arm == "v4c":
            betas = np.array([r["beta"] for r in steps])
            stats["beta_quantiles_0_5_50_95_100"] = np.percentile(
                betas, [0, 5, 50, 95, 100]
            ).tolist()
            stats["capped"] = int((betas == trace["cap"]).sum())
            stats["mean_kl"] = float(np.mean([r["kl"] for r in steps]))
        raw = [r for r in data["results"] if r["arm"] == arm and r["kind"] == "raw"]
        stats["clipped"] = sum(
            round(r["gradients"]["clip_fraction"][0] * 48) for r in raw
        )
        result[str(arm)] = stats
    differences = []
    for c in data["contrasts"]:
        kind, step = c["kind"], c["steps"]
        changes = {}
        for metric, (estimate, _, _) in c["metrics"].items():
            paired = np.stack(
                [
                    arrays[f"{s}_{c['candidate']}_{step}_{kind}_{metric}"]
                    - arrays[f"{s}_{c['baseline']}_{step}_{kind}_{metric}"]
                    for s in seeds
                ]
            )
            if abs(100 * float(paired.mean()) - estimate) > 0.00006:
                raise ValueError("Different paired predictions and JSON results")
            if metric == "top1":
                changes = {
                    "per_seed_pp": (100 * paired.mean(1)).tolist(),
                    "unique_positions_with_score_change": int(
                        (paired != 0).any(0).sum()
                    ),
                    "better": int((paired > 0).sum()),
                    "worse": int((paired < 0).sum()),
                }
        differences.append({**c, "first_choice_counts": changes})
    return {
        "checkpoint": data["checkpoint"],
        "seeds": seeds,
        "budget": trace["budget"],
        "cap": trace["cap"],
        "shared_parameters": sorted(
            {r["shared_parameters"] for r in trace["updates"] if "gram" in r}
        ),
        "arms": result,
        "paired": differences,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = json.loads((args.directory / "results.json").read_text())
    with np.load(args.directory / "paired.npz") as files:
        print(json.dumps(summarize(data, files), indent=2, allow_nan=False))
