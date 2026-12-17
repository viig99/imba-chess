"""Preference Transfer V2 objective and causal sibling tests."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import preference_v2 as v2
finally:
    sys.path.pop(0)


def test_independent_siblings():
    pos, allowed = v2.layout(torch.tensor([0, 3, 7]), 7, torch.tensor([1, 1, 5, 5]))
    assert pos.tolist() == [0, 1, 2, 0, 1, 2, 3, 2, 2, 3, 3]
    assert [torch.where(row)[0].tolist() for row in allowed[7:]] == [
        [0, 1, 7], [0, 1, 8], [3, 4, 5, 9], [3, 4, 5, 10]]
    assert not allowed[:7, 7:].any()


def test_opponent_sign_and_frozen_labels():
    # A leaves the opponent 80% losses and 10% wins. B reverses that.
    logits = torch.tensor([[.8, .1, .1], [.1, .1, .8]]).log().requires_grad_()
    target = torch.tensor([1.2], requires_grad=True)
    assert v2.mover_gap(logits[None]).item() == pytest.approx(1.4)
    loss = v2.relative_loss(dict(value_logits=logits), dict(pairs=torch.tensor([[0, 1]]), gap=target))
    loss.backward()
    assert target.grad is None
    assert logits.grad[0, 0] > 0 and logits.grad[1, 0] < 0


@pytest.mark.parametrize("arm", sorted(set(v2.ARMS).union(v2.FOLLOWUP)))
def test_gradient_routing(arm):
    out = dict(logits=torch.zeros(1, 2, requires_grad=True),
               value_logits=torch.zeros(3, 3, requires_grad=True),
               auxiliary_value_logits=torch.zeros(1, 9, requires_grad=True))
    b = dict(supervised_indices=torch.tensor([0]), legal_ids=torch.tensor([[0, 1]]),
             legal_mask=torch.ones(1, 2, dtype=torch.bool), policy=torch.tensor([[.7, .3]]),
             actor_prior_available=torch.tensor([True]), actor_log_priors=torch.zeros(1, 2),
             completed_q=torch.tensor([[.1, -.1]]),
             value_target=torch.tensor([[1., 0., 0.]]), auxiliary_value_target=torch.eye(3)[None],
             pairs=torch.tensor([[1, 2]]), gap=torch.tensor([.5]))
    loss = v2.objective(out, b, arm, .5)
    if arm == "main111":
        torch.testing.assert_close(loss, v2.self_play_loss(out, b, auxiliary_value_weight=.15)["loss"])
    loss.backward()
    assert out["logits"].grad.abs().sum() > 0
    grad = out["value_logits"].grad
    if arm == "policy":
        assert grad is None
    else:
        assert bool(grad[0].abs().sum()) == arm.startswith(("main", "both"))
        assert bool(grad[1:].abs().sum()) == arm.startswith(("relative", "both"))
    aux = out["auxiliary_value_logits"].grad
    bits = arm[-3:] if arm.startswith(("main", "both")) else "000"
    if bits == "000":
        assert aux is None
    else:
        coefficient = .45 if "_matched" in arm else .15
        expected = torch.tensor([int(x) * coefficient * 4 / 3 for x in bits])
        torch.testing.assert_close(aux.view(3, 3).abs().sum(1), expected)


def test_paired_bootstrap_uses_equal_training_seed_weights():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        from preference_v2_report import summarize
    finally:
        sys.path.pop(0)
    ref = dict(game=torch.tensor([0, 1, 1, 2]), idx=torch.tensor([1, 2, 3]),
               target=torch.tensor([.1, .1, .2]))
    def sample(delta):
        return {k: torch.tensor([.9, delta, delta, delta]) if k in (
            "absolute", "residual", "top1", "value_error_reduction", "wdl")
                else torch.full((3,), delta) for k in (
                    "absolute", "residual", "top1", "value_error_reduction", "wdl",
                    "gap", "choice", "accuracy")}
    results = dict(main111=[sample(0.), sample(0.)], main000=[sample(.01), sample(.03)])
    item = summarize(ref, results)["main000_vs_v1"]
    for k in ("absolute", "choice", "accuracy"):
        assert item[k]["seeds"] == pytest.approx([1., 3.])
        assert item[k]["ci95"] == pytest.approx([2., 2.])
