"""Tests for the losses, constraint terms, CVaR buffer and dual step, against hand-computed values."""
import pytest
import torch
from pytest import approx

from cdpo.objectives import (Buffer, avg_term, cvar_term, dpo_loss, dpop_loss, drops, dual_step, sft_penalty)

# Pair 0 gained likelihood on the chosen answer (pc > rc), pair 1 lost it.
PC, RC = torch.tensor([-10.0, -20.0]), torch.tensor([-12.0, -15.0])
PR, RR = torch.tensor([-30.0, -25.0]), torch.tensor([-28.0, -30.0])
NC = torch.tensor([4, 10])
TEN_DROPS = [-0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.0, 0.01, 0.04, 0.06]


def test_dpo_loss():
    loss, margin = dpo_loss(PC, PR, RC, RR, beta=0.1)
    assert margin.tolist() == approx([0.4, -1.0])  # 0.1 * (2 + 2) and 0.1 * (-5 - 5)
    assert loss.item() == approx((0.513015 + 1.313262) / 2)  # log(1 + e^-0.4) and log(1 + e^1)


def test_dpop_loss():
    loss, margin = dpop_loss(PC, PR, RC, RR, beta=0.1, lam_dpop=2.0)
    assert margin.tolist() == approx([0.4, -2.0])  # pair 1 pays 0.1 * 2 * 5
    assert loss.item() == approx((0.513015 + 2.126928) / 2)  # log(1 + e^-0.4) and log(1 + e^2)


@pytest.mark.parametrize('pc, lam_dpop', [(PC, 0.0), (RC + torch.tensor([0.0, 3.0]), 2.0)])
def test_dpop_equals_dpo_without_loss_or_without_penalty(pc, lam_dpop):
    loss, margin = dpo_loss(pc, PR, RC, RR, 0.1)
    loss_p, margin_p = dpop_loss(pc, PR, RC, RR, 0.1, lam_dpop)
    assert torch.equal(loss, loss_p) and torch.equal(margin, margin_p)


def test_drops_and_penalty_terms():
    assert drops(PC, RC, NC).tolist() == approx([-0.5, 0.5])
    assert sft_penalty(PC, NC).item() == approx(2.25)  # mean of 10 / 4 and 20 / 10
    assert avg_term(torch.tensor([0.1, 0.3]), lam=2.0, eps=0.05).item() == approx(0.3)
    # relu(D - 0.2) has mean 0.1, so 2 * (0.2 + 0.1 / 0.5 - 0.05)
    assert cvar_term(torch.tensor([0.1, 0.3, 0.0, 0.5]), lam=2.0, t=0.2, alpha=0.5, eps=0.05).item() == approx(0.7)


def test_buffer_keeps_only_the_most_recent_drops():
    buffer = Buffer(maxlen=3)
    buffer.extend(torch.tensor([9.0, 1.0], requires_grad=True).tolist())
    buffer.extend([2.0, 3.0])
    assert list(buffer) == [1.0, 2.0, 3.0]


def test_ten_drops_example():
    buffer = Buffer(TEN_DROPS, maxlen=10)
    assert sum(buffer) / 10 == approx(-0.004)
    assert buffer.quantile(0.8) == 0.01
    assert buffer.cvar(0.2) == approx(0.05)


def test_cvar_is_exact_when_alpha_cuts_through_a_drop():
    # alpha = 0.375 of 4 drops is the worst 1.5 of them: (4 + 0.5 * 3) / 1.5
    assert Buffer([3.0, 1.0, 4.0, 2.0]).cvar(0.375) == approx(5.5 / 1.5)


def test_cvar_goes_from_the_mean_to_the_maximum():
    values = [Buffer(TEN_DROPS).cvar(alpha) for alpha in (1.0, 0.7, 0.5, 0.25, 0.1, 0.01)]
    assert values[0] == approx(-0.004)
    assert values == sorted(values)
    assert values[-1] == approx(0.06)


def test_cvar_term_on_the_buffer_content_is_the_dual_violation():
    buffer = Buffer(TEN_DROPS)
    term = cvar_term(torch.tensor(TEN_DROPS), lam=3.0, t=buffer.quantile(0.75), alpha=0.25, eps=0.02)
    assert term.item() == approx(3.0 * (buffer.cvar(0.25) - 0.02), rel=1e-5)


def test_cvar_term_gradient_reaches_only_drops_above_t():
    D = torch.tensor([0.1, 0.3, 0.2, 0.5], requires_grad=True)
    cvar_term(D, lam=2.0, t=0.2, alpha=0.5, eps=0.05).backward()
    assert D.grad.tolist() == approx([0.0, 1.0, 0.0, 1.0])  # lam / (alpha * 4) above t


def test_avg_term_gradient_is_lam_times_sft_penalty_gradient():
    pc = PC.clone().requires_grad_()
    [avg] = torch.autograd.grad(avg_term(drops(pc, RC, NC), lam=0.7, eps=0.05), pc)
    [sft] = torch.autograd.grad(sft_penalty(pc, NC), pc)
    assert avg.tolist() == approx((0.7 * sft).tolist())
    assert avg.tolist() == approx([-0.7 / 8, -0.7 / 20])  # -lam / (2 * nc)


def test_dual_step():
    assert dual_step(1.0, violation=0.2, lr=0.5) == approx(1.1)
    assert dual_step(1.0, violation=-0.2, lr=0.5) == approx(0.9)
    assert dual_step(0.05, violation=-0.2, lr=0.5) == 0.0
    assert dual_step(0.05, violation=-0.2, lr=0.5, clip=False) == approx(-0.05)
