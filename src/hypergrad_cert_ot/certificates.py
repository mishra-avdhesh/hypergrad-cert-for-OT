"""Computable quantities for certifying an approximate entropic-OT solution.

A rigorous but possibly loose plan bound is obtained by rounding the Sinkhorn plan onto Pi(a,b)
(Altschuler-Weed-Rigollet 2017, Alg. 2), computing the duality gap
    Delta = P(pi_round) - D(f, g) >= P(pi_round) - P(pi*) >= (eps/2) ||pi_round - pi*||_1^2,
using eps-strong convexity of eps*H w.r.t. ||.||_1 on the simplex (Pinsker), hence
    ||pi_round - pi*||_1 <= sqrt(2 Delta / eps).
"""
import math

import torch

from .sinkhorn import plan_from_potentials


def entropy(P):
    """H(P) = sum P (log P - 1), with 0 log 0 = 0."""
    return torch.sum(torch.special.xlogy(P, P) - P)


def primal_value(P, C, eps):
    return float(torch.sum(C * P) + eps * entropy(P))


def dual_value(f, g, C, a, b, eps):
    return float(f @ a + g @ b - eps * torch.sum(plan_from_potentials(f, g, C, eps)))


def marginal_residuals(P, a, b):
    """(||P1 - a||_1, ||P^T 1 - b||_1)."""
    return float(torch.sum(torch.abs(P.sum(1) - a))), float(torch.sum(torch.abs(P.sum(0) - b)))


def round_to_feasible(P, a, b):
    """Altschuler-Weed-Rigollet rounding: returns a plan with marginals exactly (a, b) and
    ||round(P) - P||_1 <= 2 (||P1 - a||_1 + ||P^T 1 - b||_1)."""
    x = torch.clamp(a / P.sum(1), max=1.0)
    F = x[:, None] * P
    y = torch.clamp(b / F.sum(0), max=1.0)
    F = F * y[None, :]
    # both errors are >= 0 in exact arithmetic; clamp rounding noise so the result stays >= 0
    err_r = torch.clamp(a - F.sum(1), min=0.0)
    err_c = torch.clamp(b - F.sum(0), min=0.0)
    l1 = torch.sum(torch.abs(err_r))
    if l1 > 0:
        F = F + torch.outer(err_r, err_c) / l1
    return F


def duality_gap_certificate(f, g, C, a, b, eps):
    """Returns dict with the rounded plan, gap Delta >= 0 and the l1 bound on ||pi_round - pi*||_1."""
    P = plan_from_potentials(f, g, C, eps)
    P_r = round_to_feasible(P, a, b)
    gap = primal_value(P_r, C, eps) - dual_value(f, g, C, a, b, eps)
    gap_pos = max(gap, 0.0)
    return {
        "plan_rounded": P_r,
        "gap": gap,
        "l1_bound_rounded_to_opt": math.sqrt(2.0 * gap_pos / eps),
        "residuals": marginal_residuals(P, a, b),
    }
