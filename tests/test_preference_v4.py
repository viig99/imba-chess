"""Numerical checks for the matched V3, V4 and V5 replay study."""

import math
import sys
from pathlib import Path

import pytest
import torch

from imba_chess.self_play.losses import self_play_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from preference_v4 import (
        ARMS,
        BETA_ARMS,
        attach_targets,
        hold_sets,
        objective,
        report,
    )
finally:
    sys.path.pop(0)


def test_objective_masks_and_value():
    priors = torch.tensor([[0.7, 0.3, 1.0], [0.7, 0.3, 1.0], [0.7, 0.3, 1.0]]).log()
    targets = torch.tensor([[0.1, 0.9, 0], [0.4, 0.6, 0], [1.0, 0, 0]])
    B = {
        "supervised_indices": torch.arange(3),
        "legal_ids": torch.arange(3).repeat(3, 1),
        "legal_mask": torch.tensor([[True, True, False]] * 3),
        "policy": targets,
        "actor_log_priors": priors,
        "completed_q": torch.tensor([[0.0, 0.25, 0.0]] * 3),
        "actor_prior_available": torch.ones(3, dtype=torch.bool),
        "policy_eligible": torch.tensor([True, True, False]),
        "value_target": torch.tensor([[0.0, 0.0, 1.0]] * 3),
        "log_teacher": targets.log().masked_fill(targets == 0, 0.0),
        "conf": torch.tensor([2.0, 1.0, 1.0]),
    }
    probs = torch.tensor([[0.6, 0.4], [0.25, 0.75], [0.5, 0.5]])
    logits = torch.cat([probs.log(), torch.ones(3, 1)], 1).requires_grad_()
    out = {"logits": logits, "value_logits": torch.zeros((3, 3), requires_grad=True)}
    ce = -(targets[:2, :2] * probs[:2].log()).sum(-1)
    rev = (probs[:2] * (probs[:2].log() - targets[:2, :2].log())).sum(-1)
    exp = [
        self_play_loss(out, B, auxiliary_value_weight=0)["loss"].detach() - math.log(3),
        ce.mean(),
        0.5 * (ce + rev).mean(),
        (2 * ce[0] + ce[1]) / 3,
    ]
    for arm, w in zip(ARMS, exp):
        loss = objective(out, B, arm)
        torch.testing.assert_close(loss, w + math.log(3))
        grad, vg = torch.autograd.grad(loss, (logits, out["value_logits"]))
        assert not grad[2].any() and not grad[:, 2].any() and vg[2].abs().sum() > 0
    prior = priors[:2, :2].exp()
    anchor = (probs[:2] * (probs[:2].log() - prior.log())).sum(-1)
    gain = ((probs[:2] - prior) * B["completed_q"][:2, :2]).sum(-1)
    assert set(BETA_ARMS) == {-10, 0, 5, 8, 10, 12, 15, 20, 30, "v4b"}
    for beta in BETA_ARMS:
        if beta == "v4b":
            continue
        wanted = 0.5 * (ce + anchor - beta * gain).mean() + math.log(3)
        loss = objective(out, B, beta)
        torch.testing.assert_close(loss, wanted)
        grad = torch.autograd.grad(loss, logits)[0]
        assert not grad[2].any() and not grad[:, 2].any()
        if beta == 10:
            assert torch.equal(
                grad, torch.autograd.grad(objective(out, B, "v3"), logits)[0]
            )
    B["policy_eligible"].fill_(False)
    for arm in [*ARMS, *BETA_ARMS]:
        torch.testing.assert_close(objective(out, B, arm), torch.tensor(math.log(3)))


def test_teacher_and_support():
    # Two corrections with different support, a confirmation and a forced move.
    valid = torch.tensor([[True, True, False]] * 3 + [[True, False, False]])
    l = torch.tensor([[0.8, 0.2, 0.0]] * 3 + [[1.0, 0.0, 0.0]]).log()
    q = torch.tensor(
        [[0.0, 0.3, 0.0], [0.0, 0.3, 0.0], [0.3, 0.0, 0.0], [0.3, 0.0, 0.0]]
    )
    v = [[60, 60], [15, 60], [60, 60], [60]]
    b = {
        "actor_log_priors": l,
        "completed_q": q,
        "legal_mask": valid,
        "legal_ids": torch.zeros_like(l).long(),
        "policy": (l + 55 * q).softmax(1),
    }
    attach_targets(b, v)
    torch.testing.assert_close(b["conf"], torch.tensor([2.0, 1.0, 2.0, 1.0]))
    torch.testing.assert_close(b["log_teacher"].exp() * valid, b["policy"])
    assert torch.isfinite(b["log_teacher"]).all()
    b["policy"][0] = torch.tensor([0.99, 0.01, 0.0])
    with pytest.raises(AssertionError):
        attach_targets(b, v)


def test_tiny_probabilities_keep_reverse_kl_finite():
    b = {
        "actor_log_priors": torch.tensor([[0.0, -50.0]]),
        "completed_q": torch.tensor([[1.0, -1.0]]),
        "legal_mask": torch.tensor([[True, True]]),
        "legal_ids": torch.tensor([[0, 1]]),
        "policy": torch.tensor([[1.0, 0.0]]),
    }
    attach_targets(b, [[60, 60]])
    assert b["log_teacher"][0, 1].item() == pytest.approx(-160.0)


def test_fixed_target_conflict_changes_with_beta():
    pytest.importorskip("scipy.special")
    # For two moves the derivative at a tie changes sign at
    # (log(99) - 1.96) / 0.1, between beta 20 and 30.
    batch = {
        "actor_log_priors": torch.tensor([[0.99, 0.01]]).log(),
        "policy": torch.tensor([[0.01, 0.99]]),
        "legal_mask": torch.tensor([[True, True]]),
        "completed_q": torch.tensor([[0.0, 0.1]]),
        "policy_eligible": torch.tensor([True]),
        "conf": torch.tensor([2.0]),
    }
    for beta in (-10, 0, 10, 20, 30):
        target, masks = hold_sets([batch], beta=beta)
        assert target.item() == 1 and masks["corrections"].item()
        assert masks["conflict"].item() == (beta < 30)


def test_report_averages_seeds_before_game_bootstrap():
    # Opposite seed effects cancel at each position, so even the interval
    # collapses. Resampling seed-position pairs independently would fail.
    groups = torch.tensor([0, 0, 1, 1])
    keys = ("top1", "absolute", "residual", "value_error_reduction")
    results = {}
    for seed in (-1, 1):
        for i, arm in enumerate(ARMS):
            for steps in (48, 96):
                for kind in ("raw", "ema"):
                    delta = i * (seed * torch.tensor([0.1, 0.3, -0.1, -0.2]) + 0.01)
                    results[seed, arm, steps, kind] = dict.fromkeys(keys, delta)
    rows = report(results, groups, [-1, 1])
    assert len(rows) == 16
    for row in rows:
        expected = ARMS.index(row["candidate"]) - ARMS.index(row["baseline"])
        assert row["metrics"]["top1"] == pytest.approx([expected] * 3)

    # Zero is a genuine candidate. The control is always ten, even when
    # comparing the string-labelled dynamic arm with integer-labelled arms.
    renamed = dict(zip(ARMS, [10, 0, -10, "v4b"], strict=True))
    sweep = {
        (seed, renamed[arm], step, kind): scores
        for (seed, arm, step, kind), scores in results.items()
    }
    pairs = [(0, 10), (-10, 10), ("v4b", 10)]
    rows = report(sweep, groups, [-1, 1], pairs=pairs)
    assert len(rows) == 12
    assert [(r["candidate"], r["baseline"]) for r in rows] == pairs * 4
    assert rows[0]["metrics"]["top1"] == pytest.approx([1.0] * 3)
