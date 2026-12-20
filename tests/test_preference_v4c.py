"""Checks for a detached batch coefficient and shared-gradient measurements."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from preference_v4c import GradientProbe, choose_beta, components
    from preference_v4c_report import alignment
finally:
    sys.path.pop(0)


def batch(gap):
    return {
        "policy_eligible": torch.tensor([True, False]),
        "legal_mask": torch.tensor([[True, True, False]] * 2),
        "actor_log_priors": torch.zeros(2, 3, requires_grad=True),
        "completed_q": torch.tensor(
            [[0.0, gap, 2.0], [1.0, -1.0, 2.0]], requires_grad=True
        ),
    }


def test_single_beta_for_uneven_microbatches():
    first = batch(0.2)
    second = batch(0.0)
    second["policy_eligible"].fill_(True)
    second["completed_q"] = torch.zeros_like(second["completed_q"])
    p = torch.tensor([0.0, 2.0], dtype=torch.double).softmax(0)
    expected = float((p * (2 * p).log()).sum()) / 3
    beta, kl = choose_beta([first, second], budget=expected)
    assert beta == pytest.approx(10.0, abs=1e-4)
    assert kl == pytest.approx(expected, abs=1e-6)
    assert isinstance(beta, float)
    assert choose_beta([batch(0.001)])[0] == 20.0
    assert choose_beta([first], budget=0.0) == (0.0, 0.0)
    first["policy_eligible"].fill_(False)
    assert choose_beta([first]) == (0.0, 0.0)


def test_shared_only_and_accumulated_before_dot_products():
    x = torch.nn.Parameter(torch.zeros(2))
    a = torch.nn.Parameter(torch.ones(1))
    b = torch.nn.Parameter(torch.ones(1))
    probe = GradientProbe([x, a, b])
    for coefficient in (2.0, -1.0, 2.0, -1.0):
        losses = {
            "policy_loss": 2 * coefficient * x[0] + a.sum(),
            "policy_anchor_kl": -2 * x[0] + a.sum(),
            "policy_expected_gain": -x[1] + a.sum(),
            "value_loss": x.sum() + b.sum(),
        }
        terms = components(losses, 10.0)
        probe.accumulate(terms)
        (sum(terms) / 4).backward()
    result = probe.finish()
    assert result["shared_parameters"] == 2
    assert result["relative_error"] < 1e-6
    matrix = torch.tensor(result["gram"])
    gradients = torch.tensor([[0.5, 0.0], [-1.0, 0.0], [0.0, 5.0], [1.0, 1.0]])
    torch.testing.assert_close(matrix, gradients @ gradients.T)
    stats = alignment([result])
    assert stats["mean_cosine"]["ce_anchor"] == pytest.approx(-1.0)
    assert stats["negative_count"]["ce_anchor"] == 1
    assert stats["mean_norm"]["policy"] == pytest.approx(25.25**0.5)
    assert stats["mean_cosine"]["policy_value"] == pytest.approx(
        4.5 / (25.25 * 2) ** 0.5
    )
