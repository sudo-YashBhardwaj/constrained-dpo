"""DPO losses, the constraint terms on the drop D, and the dual step; names follow CLAUDE.md, The math."""
from collections import deque

import numpy as np
from torch.nn.functional import logsigmoid, relu


def dpo_loss(pc, pr, rc, rr, beta):
    margin = beta * ((pc - rc) - (pr - rr))
    return -logsigmoid(margin).mean(), margin


def dpop_loss(pc, pr, rc, rr, beta, lam_dpop):
    """DPO-Positive: the margin also pays for any likelihood the chosen answer lost."""
    margin = beta * ((pc - rc) - (pr - rr)) - beta * lam_dpop * relu(rc - pc)
    return -logsigmoid(margin).mean(), margin


def drops(pc, rc, nc):
    """Likelihood lost by each chosen answer, in nats per token."""
    return (rc - pc) / nc


def sft_penalty(pc, nc):
    return (-pc / nc).mean()


def avg_term(D, lam, eps):
    return lam * (D.mean() - eps)


def cvar_term(D, lam, t, alpha, eps):
    return lam * (t + relu(D - t).mean() / alpha - eps)


class Buffer(deque):
    """The most recent drops, as floats: Buffer(maxlen=n), then buffer.extend(D.tolist())."""

    def quantile(self, q):
        # An actual data point, not an interpolated one: only then is cvar exact for every alpha.
        return float(np.quantile(self, q, method='inverted_cdf'))

    def cvar(self, alpha):
        """Mean of the worst alpha share of the drops."""
        t = self.quantile(1 - alpha)
        return t + float(np.maximum(np.array(self) - t, 0).mean()) / alpha


def dual_step(lam, violation, lr, clip=True):
    """Raise lam when the constraint is violated, lower it when slack; clip=False is the equality method."""
    lam = lam + lr * violation
    return max(0.0, lam) if clip else lam
