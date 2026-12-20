"""Compare V3, plain CE, symmetric search distillation and confidence-weighted CE.

Run from the repository root with CUDA and the archived 1751 replay. See
docs/preference-v4-study.md. Pass --beta-sweep to vary the move quality
coefficient with the saved search targets held fixed.
"""

import argparse
import json
import random
import time
from pathlib import Path

import chess
import numpy as np
import preference_gate as gate
import pyarrow.parquet as pq
import torch

from imba_chess.self_play.dataset import collate_self_play, reconstruct
from imba_chess.self_play.losses import self_play_loss

ROOT = Path("artifacts/preference-v3/long/backup-001751")
CFG = gate.load_config("config/self_play_preference_v3.toml")
LEARN = CFG.learning
ARMS = ["v3", "v4a", "v4b", "v5"]
BETA_ARMS = [10, 15, 20, 12, 8, 5, 0, -10, 30, "v4b"]
SEEDS = [73, 107]


def objective(out, b, arm, *, study=None):
    """Keep the production value objective and masks identical across arms."""
    old = self_play_loss(
        out, b, value_weight=LEARN.value_weight, auxiliary_value_weight=0
    )
    if study is not None:
        study.observe(old)
    if arm == "v3" or arm == 10:
        return old["loss"]
    if (isinstance(arm, int) and arm in BETA_ARMS) or (
        study is not None and isinstance(arm, float) and 0 <= arm <= 20
    ):
        # Use the production masked gain and anchor, changing only its coefficient.
        return old["value_loss"] + 0.5 * (
            old["policy_loss"]
            + old["policy_anchor_kl"]
            - arm * old["policy_expected_gain"]
        )
    if arm == "v4a":
        return old["policy_loss"] + old["value_loss"]
    device = out["logits"].device
    z = out["logits"].index_select(0, b["supervised_indices"].to(device)).float()
    mask = b["legal_mask"].to(device)
    logp = (
        z.gather(1, b["legal_ids"].to(device))
        .masked_fill(~mask, -torch.inf)
        .log_softmax(1)
        .masked_fill(~mask, 0.0)
    )
    valid = b["policy_eligible"].to(device).float()
    if arm == "v4b":
        rev = ((logp.exp() * mask) * (logp - b["log_teacher"].to(device).detach())).sum(
            -1
        )
        pol = 0.5 * (
            old["policy_loss"] + (valid * rev).sum() / valid.sum().clamp_min(1.0)
        )
    elif arm == "v5":
        weights = valid * b["conf"].to(device).detach()
        per_pos = -(b["policy"].to(device).detach() * logp).sum(-1)
        pol = (weights * per_pos).sum() / weights.sum().clamp_min(1.0)
    else:
        raise ValueError(arm)
    return pol + old["value_loss"]


def pack(group, vocab, enc):
    samples = [
        reconstruct(g, move_vocab=vocab, encoder=enc, max_positions=513, learning=LEARN)
        for g in group
    ]
    b = collate_self_play(samples)
    visits = [t["visits"] for g in group for t in g["targets"]]
    attach_targets(b, visits)
    return b


def attach_targets(b, visits):
    """Recreate log targets before softmax underflow.

    Compare search's favorite with the original favorite or, for a confirmation,
    the original runner-up. Treat support and gap as a proxy for confidence.
    """
    width = b["legal_ids"].size(1)
    v = torch.tensor([r + [0] * (width - len(r)) for r in visits])
    q = b["completed_q"]
    legal = b["legal_mask"]
    actor = b["actor_log_priors"].masked_fill(~legal, -torch.inf)
    beta = (CFG.search.maxvisit_init + v.amax(1, keepdim=True)) * CFG.search.value_scale
    teacher = (actor + beta * q).log_softmax(1)
    torch.testing.assert_close(teacher.exp(), b["policy"], atol=1e-5, rtol=1e-5)
    b["log_teacher"] = teacher.masked_fill(~legal, 0.0)
    i = torch.arange(len(v))
    best = b["policy"].argmax(1)
    other = actor.scatter(1, best[:, None], -torch.inf).argmax(1)
    good = (
        (v[i, best] >= 16)
        & (v[i, other] >= 16)
        & (q[i, best] - q[i, other] >= 0.10)
        & (legal.sum(1) > 1)
    )
    b["conf"] = 1.0 + good.float()


def prepare(vocab, enc, n=192):
    """Exclude golden sources and matching board states before sampling."""
    meta = json.loads((gate.GOLD / "positions.json").read_text())
    test = [p for p in meta["positions"] if p["split"] == "test"]
    exclude = {p[k] for p in test for k in ("game_id", "source_id")}
    keys = {chess.Board(p["fen"])._transposition_key() for p in test}
    store = gate.SelfPlayStore(ROOT / "replay", read_only=True)
    ids = sorted(store.game_ids("train"))
    random.Random(617).shuffle(ids)
    valid = set(ids)
    raw = {
        r["game_id"]: r["trajectory"]
        for f in store.active_shards()
        for r in pq.ParquetFile(ROOT / "replay" / f)
        .read(columns=["game_id", "trajectory"])
        .to_pylist()
        if r["game_id"] in valid
    }

    samples = {}

    def collect(name, count):
        group = []
        batches = []
        size = 0
        used = []
        while len(batches) < count:
            g = json.loads(raw.pop(ids.pop()))
            if g["source_id"] in exclude or g["game_id"] in exclude:
                continue
            board = chess.Board()
            for m in g["prefix_moves"]:
                board.push_uci(m)
            for m in g["moves"]:
                if board._transposition_key() in keys:
                    break
                board.push_uci(m)
            else:
                N = 1 + len(g["prefix_moves"]) + len(g["moves"])
                assert N <= LEARN.microbatch_tokens
                if size + N > LEARN.microbatch_tokens:
                    batches.append(pack(group, vocab, enc))
                    group = []
                    size = 0
                    if len(batches) == count:
                        break
                group.append(g)
                used.append(g["game_id"])
                size += N
                exclude.add(g["source_id"])
        samples[name] = {
            "batches": len(batches),
            "games": len(used),
            "positions": sum(len(b["policy"]) for b in batches),
            "weighted": sum(
                int(((b["conf"] > 1) & b["policy_eligible"]).sum()) for b in batches
            ),
        }
        print(name, samples[name], flush=True)
        return batches

    hold = collect("held", 40)
    batches = {s: collect(str(s), n) for s in SEEDS}
    return hold, batches, samples


def setup():
    state = json.loads((ROOT / "state.json").read_text())
    check = ROOT / Path(state["checkpoint"]).name
    saved = torch.load(check, map_location="cpu", mmap=True, weights_only=False)
    assert not CFG.search.rescale_values and not CFG.search.visit_cap
    assert (
        saved["progress"] == state
        and saved["config_id"] == CFG.identifier
        and saved["steps"] == 73600
    )
    assert (
        saved["replay_active"]
        == json.loads((ROOT / "replay/manifest.json").read_text())["active"]
    )
    repo = gate.load_repo_config(CFG.base_config)
    vocab = gate.MoveVocab.load(repo.vocab.path)
    enc = gate.BoardStateEncoder(repo.board_state)
    model = gate.build_chess_model(
        gate.build_hstu_chess_config(repo.model, move_vocab_size=len(vocab)),
        vocab=vocab,
    )
    model.load_state_dict(saved["model"])
    return check, saved, vocab, enc, model


def forward(model, b):
    mask = gate.create_batch_dense_mask(
        b["seq_offsets"].cuda(), total_tokens=b["total_tokens"], device="cuda"
    )
    return model(b, block_mask=mask, return_loss=False)


@torch.no_grad()
def held(model, hold):
    model.eval()
    p = []
    for b in hold:
        logits = forward(model, b)["logits"][b["supervised_indices"].cuda()].float()
        col = (
            logits.gather(1, b["legal_ids"].cuda())
            .masked_fill(~b["legal_mask"].cuda(), -torch.inf)
            .argmax(1)
            .cpu()
        )
        p.append(col)
    return torch.cat(p)


def hold_sets(hold, *, beta=10):
    """Find corrections that the single-position optimum rejects at fixed beta.

    For R = softmax(actor logits + beta Q), the optimum satisfies
    log(s/R) - T/s + k = 0. Solve for the shared multiplier k by bisection,
    using the Wright omega function for each positive probability.
    """
    from scipy.special import wrightomega

    sets = []
    for b in hold:
        i = torch.arange(len(b["policy"]))
        tar = b["policy"].double()
        best = tar.argmax(1)
        la = b["actor_log_priors"].double().masked_fill(~b["legal_mask"], -1000.0)
        r = (la + beta * b["completed_q"].double()).log_softmax(1)
        lt = tar.clamp_min(1e-300).log()
        lo = torch.full((len(i), 1), -21.0, dtype=torch.float64)
        hi = torch.ones_like(lo)
        for _ in range(29):
            k = (lo + hi) / 2
            s = (r - k + torch.from_numpy(wrightomega((lt + k - r).numpy()))).exp()
            big = s.sum(1, keepdim=True) > 1
            lo = torch.where(big, k, lo)
            hi = torch.where(big, hi, k)
        torch.testing.assert_close(
            s.sum(1), torch.ones(len(i), dtype=s.dtype), atol=1e-6, rtol=0.0
        )
        sets.append(
            torch.stack(
                [
                    best,
                    la.argmax(1),
                    s.argmax(1),
                    b["policy_eligible"].long(),
                    b["conf"].long(),
                ]
            )
        )
    t, a, m, ok, w = torch.cat(sets, 1)
    supported = (w == 2) & (ok == 1)
    return t, {
        "conflict": supported & (t != a) & (t != m),
        "corrections": supported & (t != a),
        "confirmations": supported & (t == a),
    }


def train(tr, batches, arm, *, study=None, seed=None, offset=0):
    tr.model.train()
    norms = []
    coefficient = arm
    for j, b in enumerate(batches):
        if j % 4 == 0:
            tr.optimizer.zero_grad(set_to_none=True)
            if study is not None:
                coefficient = study.begin(
                    tr.model, batches[j : j + 4], arm, seed, offset + j // 4 + 1
                )
        (objective(forward(tr.model, b), b, coefficient, study=study) / 4).backward()
        if j % 4 == 3:
            if study is not None:
                study.finish()
            pn, vn = tr._clip_gradients()
            norms.append((float(pn), float(vn)))
            tr.optimizer.step()
            tr.scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    tr.ema,
                    [p.detach() for p in tr._ema_parameters],
                    1 - LEARN.ema_decay,
                )
    n = np.array(norms)
    print(
        "grad mean / clip rate",
        n.mean(0).round(3),
        (n > LEARN.grad_clip).mean(0).round(3),
        flush=True,
    )

    return {
        "mean_norm": n.mean(0).tolist(),
        "clip_fraction": (n > LEARN.grad_clip).mean(0).tolist(),
    }


def run(*, beta_sweep=False, paired=None, study=None):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.34 if study is not None else 0.24)
    print("GPU", torch.cuda.get_device_name())
    assert (
        LEARN.value_weight == 1
        and LEARN.gradient_accumulation == 4
        and LEARN.auxiliary_value_weight == 0
    )
    ck, saved, vocab, enc, model = setup()
    hold, batches, samples = prepare(vocab, enc)
    target, masks = hold_sets(hold)
    print("held sizes", {k: int(m.sum()) for k, m in masks.items()})
    data = gate.golden_data(vocab, enc)
    rows = data["rows"]
    test = rows["game"] % 7 != 0
    groups = rows["game"][test]
    assert test.sum() == 3520 and groups.unique().numel() == 704
    model.cuda()

    def predict():
        return gate.predict(model, data), held(model, hold)

    start = {"raw": predict()}
    model.load_state_dict(saved["ema_model"])
    start["ema"] = predict()
    results = {}
    arms = BETA_ARMS if beta_sweep else ARMS
    pairs = [(a, 10) for a in arms if a != 10] if beta_sweep else None
    if study is not None:
        arms, pairs = study.arms, study.pairs
    summary = {
        "arms": arms,
        "checkpoint": str(ck),
        "config_id": CFG.identifier,
        "seed_order": SEEDS,
        "units": (
            "Percentage points for score changes, fractions for clipping. "
            "Contrasts give mean, 2.5th and 97.5th bootstrap percentiles."
        ),
        "held": {key: int(m.sum()) for key, m in masks.items()},
        "samples": samples,
        "reference": {"positions": 3520, "games": 704, "game_bootstrap_draws": 4000},
        "device": torch.cuda.get_device_name(),
        "results": [],
    }
    for seed in SEEDS:
        rng = random.Random(seed)
        rounds = [rng.sample(batches[seed], len(batches[seed])) for _ in range(2)]
        for arm in arms:
            torch.manual_seed(seed)
            model.load_state_dict(saved["model"])
            tr = gate.Stage2Trainer(
                model=model,
                config=LEARN,
                move_vocab=vocab,
                encoder=enc,
                device="cuda",
                max_positions=513,
                run_seed=seed,
                compile_model=False,
            )
            tr.initialize_optimization(ck)
            first = {}
            for step, bs in zip([48, 96], rounds):
                print("start", seed, arm, step, time.strftime("%H:%M:%S"))
                gradients = train(tr, bs, arm, study=study, seed=seed, offset=step - 48)
                raw = {
                    k: p.detach().cpu().clone() for k, p in model.state_dict().items()
                }
                for kind in ["raw", "ema"]:
                    if kind == "ema":
                        model.load_state_dict(tr.ema_state_dict())
                    pred, pm = predict()
                    ref, hm = start[kind]
                    _, metrics = gate.metrics(rows, ref, pred)
                    scores = {k: v[test] for k, v in metrics.items()}
                    for key, m in masks.items():
                        scores[key] = (pm[m] == target[m]).float() - (
                            hm[m] == target[m]
                        ).float()
                    if step == 48:
                        first[kind] = scores["top1"]
                    else:
                        scores["retained"] = (
                            (first[kind] > 0) & (scores["top1"] > 0)
                        ).float()
                        scores["lost"] = (
                            (first[kind] > 0) & (scores["top1"] <= 0)
                        ).float()
                    results[seed, arm, step, kind] = scores
                    summary["results"].append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "steps": step,
                            "kind": kind,
                            "gradients": gradients,
                            "improved": int((scores["top1"] > 0).sum()),
                            "worse": int((scores["top1"] < 0).sum()),
                            "changes": {
                                k: float(100 * v.mean()) for k, v in scores.items()
                            },
                        }
                    )
                    print(
                        "result",
                        kind,
                        {k: round(float(100 * v.mean()), 4) for k, v in scores.items()},
                        "improved/worse",
                        int((scores["top1"] > 0).sum()),
                        int((scores["top1"] < 0).sum()),
                        "mem MB",
                        int(torch.cuda.max_memory_reserved() / 1e6),
                        flush=True,
                    )
                model.load_state_dict(raw)
            del tr
    if paired is not None:
        arrays = {
            f"{seed}_{arm}_{step}_{kind}_{key}": scores[key].numpy()
            for (seed, arm, step, kind), scores in results.items()
            for key in ("top1", "absolute", "residual", "value_error_reduction")
        }
        paired.parent.mkdir(parents=True, exist_ok=True)
        with paired.open("xb") as f:
            np.savez_compressed(f, groups=groups.numpy(), **arrays)
    summary["contrasts"] = report(results, groups, SEEDS, pairs=pairs)
    if study is not None:
        summary["diagnostic"] = study.export()
    return summary


def report(results, groups, seeds, *, pairs=None):
    """Pair by position and average seeds before resampling games."""
    contrasts = []
    if pairs is None:
        pairs = [("v4a", "v3"), ("v4b", "v3"), ("v5", "v3"), ("v5", "v4a")]
    for step in [48, 96]:
        for kind in ["raw", "ema"]:
            for a, b in pairs:

                def avg(arm, k, step=step, kind=kind):
                    return torch.stack(
                        [results[s, arm, step, kind][k] for s in seeds]
                    ).mean(0)

                stats = {
                    k: [
                        round(100 * x, 5)
                        for x in gate.bootstrap(
                            groups.numpy(), (avg(a, k) - avg(b, k)).numpy()
                        )
                    ]
                    for k in ("top1", "absolute", "residual", "value_error_reduction")
                }
                contrasts.append(
                    {
                        "steps": step,
                        "kind": kind,
                        "candidate": a,
                        "baseline": b,
                        "metrics": stats,
                    }
                )
                print("vs", len(seeds), step, kind, a, b, stats)
    print("complete", seeds, time.strftime("%H:%M:%S"))
    return contrasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--beta-sweep",
        action="store_true",
        help="Compare fixed beta values and V4-B against beta 10",
    )
    parser.add_argument(
        "--paired", type=Path, help="New NPZ file of per-position score changes"
    )
    parser.add_argument("--out", type=Path, help="New JSON file for the results")
    parser.add_argument(
        "--v4c",
        action="store_true",
        help="Compare fixed 10 and 15 with a KL budget and measure shared gradients",
    )
    args = parser.parse_args()
    study = None
    if args.v4c:
        if args.beta_sweep:
            parser.error("choose --beta-sweep or --v4c")
        from preference_v4c import Study

        study = Study()
    paths = [p.resolve() for p in (args.out, args.paired) if p is not None]
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        parser.error("choose an unused output path")
    result = run(beta_sweep=args.beta_sweep, paired=args.paired, study=study)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
