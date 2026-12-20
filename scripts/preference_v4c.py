"""V4-C replay diagnostics, invoked by preference_v4.py --v4c."""

import torch
import torch.nn.functional as F

BUDGET = 0.255
CAP = 20.0
TERMS = ["ce", "anchor", "improvement", "value"]


@torch.no_grad()
def choose_beta(batches, *, budget=BUDGET, cap=CAP):
    """Solve mean KL(softmax(log A + beta Q) || A) over all eligible rows.

    Its derivative is beta times the mean tilted variance of Q. A flat
    distribution of scores cannot consume a positive budget, so cap beta.
    """
    width = max(b["legal_mask"].size(1) for b in batches)
    priors, scores = [], []
    for b in batches:
        ok = b["policy_eligible"]
        mask = b["legal_mask"][ok]
        pad = (0, width - mask.size(1))
        priors.append(
            F.pad(
                b["actor_log_priors"][ok].masked_fill(~mask, -torch.inf),
                pad,
                value=-torch.inf,
            )
        )
        scores.append(F.pad(b["completed_q"][ok].masked_fill(~mask, 0.0), pad))
    if not any(len(x) for x in priors) or budget == 0:
        return 0.0, 0.0
    log_a = torch.cat(priors).double().log_softmax(1)
    q = torch.cat(scores).double()
    gap = q - (log_a.exp() * q).sum(1, keepdim=True)

    def divergence(beta):
        tilted = log_a + beta * gap
        kl = beta * (tilted.softmax(1) * gap).sum(1) - tilted.logsumexp(1)
        return float(kl.mean())

    lo, hi = 0.0, cap
    at_cap = divergence(cap)
    if at_cap <= budget:
        return cap, at_cap
    for _ in range(21):
        mid = (lo + hi) / 2
        if divergence(mid) > budget:
            hi = mid
        else:
            lo = mid
    return lo, divergence(lo)


def components(losses, beta):
    """Contributions in TERMS order, including the coefficients and sign."""
    return (
        0.5 * losses["policy_loss"],
        0.5 * losses["policy_anchor_kl"],
        -0.5 * beta * losses["policy_expected_gain"],
        losses["value_loss"],
    )


class GradientProbe:
    """Accumulate each term separately without altering parameter .grad."""

    def __init__(self, parameters):
        self.params = [p for p in parameters if p.requires_grad]
        self.sums = [{} for _ in TERMS]

    def accumulate(self, terms):
        for group, term in zip(self.sums, terms, strict=True):
            grads = torch.autograd.grad(
                term / 4, self.params, retain_graph=True, allow_unused=True
            )
            for p, grad in zip(self.params, grads, strict=True):
                if grad is not None:
                    if p in group:
                        group[p].add_(grad)
                    else:
                        group[p] = grad.float().clone()
            del grads

    @torch.no_grad()
    def finish(self):
        gram = torch.zeros(4, 4, device=self.params[0].device, dtype=torch.float64)
        errors = gram.new_zeros(2)
        sizes = {}
        for p in self.params:
            if not all(p in group for group in self.sums):
                continue
            # Only parameters reached by all four objectives. Dot products
            # after accumulation include cross-microbatch contributions.
            parts = [group.pop(p).reshape(-1) for group in self.sums]
            for i, g in enumerate(parts):
                for j in range(i + 1):
                    gram[i, j] += torch.dot(g, parts[j])
            actual = p.grad.float().reshape(-1)
            diff = sum(parts) - actual
            errors[0] += torch.dot(diff, diff)
            errors[1] += torch.dot(actual, actual)
            sizes[p] = p.numel()
        if not sizes:
            raise RuntimeError("No shared policy and value parameters")
        gram = gram + gram.tril(-1).T
        return {
            "gram": gram.tolist(),
            "shared_parameters": sum(sizes.values()),
            "relative_error": float((errors[0] / errors[1].clamp_min(1e-30)).sqrt()),
        }


class Study:
    arms = (10, 15, "v4c")
    pairs = ((15, 10), ("v4c", 10), ("v4c", 15))

    def __init__(self):
        self.updates = []

    def begin(self, model, batches, arm, seed, step):
        record = {"seed": seed, "arm": arm, "step": step}
        if arm == "v4c":
            beta, record["kl"] = choose_beta(batches)
        else:
            beta = arm
        record["beta"] = beta
        self.updates.append(record)
        self.probe = GradientProbe(model.parameters()) if (step - 1) % 8 == 0 else None
        return beta

    def observe(self, losses):
        if self.probe is not None:
            self.probe.accumulate(components(losses, self.updates[-1]["beta"]))

    def finish(self):
        if self.probe is not None:
            self.updates[-1].update(self.probe.finish())
            self.probe = None
            print("probe", self.updates[-1], flush=True)

    def export(self):
        return {"terms": TERMS, "budget": BUDGET, "cap": CAP, "updates": self.updates}
