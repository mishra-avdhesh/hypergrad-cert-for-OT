"""Log-domain Sinkhorn for entropic OT.

Problem:  min_{pi in Pi(a,b)} <C, pi> + eps * sum pi (log pi - 1)
Dual:     max_{f,g} <f,a> + <g,b> - eps * sum exp((f_i + g_j - C_ij)/eps)
Plan:     pi_ij = exp((f_i + g_j - C_ij)/eps)

Each iteration performs an f-update (row marginals exact) then a g-update (column marginals
exact), i.e. two logsumexp sweeps over C. After the g-update the column marginal is exact, and
the row marginal of the *current* plan is obtained for free from the next f-update's logsumexp,
so the stopping test costs no extra kernel pass.

Potentials are in cost units, so they can be reused as a warm start across different eps and
across outer iterations (C changes slightly).
"""
from dataclasses import dataclass, field
from typing import Optional

import torch

from .work import Work, Timer


@dataclass
class SinkhornResult:
    f: torch.Tensor
    g: torch.Tensor
    eps: float
    iters: int
    converged: bool
    row_residual_l1: float          # ||pi 1 - a||_1 of the returned plan (column residual is 0)
    history: list = field(default_factory=list)   # row residual after each checked iteration
    work: Work = field(default_factory=Work)

    def plan(self, C: torch.Tensor) -> torch.Tensor:
        return plan_from_potentials(self.f, self.g, C, self.eps)


def plan_from_potentials(f, g, C, eps):
    return torch.exp((f[:, None] + g[None, :] - C) / eps)


def log_plan(f, g, C, eps):
    return (f[:, None] + g[None, :] - C) / eps


def _f_update(g, C, log_a, eps):
    # f_i = eps log a_i - eps LSE_j((g_j - C_ij)/eps); also return LSE for residual computation
    lse = torch.logsumexp((g[None, :] - C) / eps, dim=1)
    return eps * (log_a - lse), lse


def _g_update(f, C, log_b, eps):
    lse = torch.logsumexp((f[:, None] - C) / eps, dim=0)
    return eps * (log_b - lse)


def sinkhorn_log(
    C: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float,
    f0: Optional[torch.Tensor] = None,
    g0: Optional[torch.Tensor] = None,
    tol: float = 1e-9,
    max_iter: int = 100_000,
    min_iter: int = 0,
) -> SinkhornResult:
    """Log-domain Sinkhorn with warm start and marginal-residual stopping.

    Stops when ||pi 1 - a||_1 <= tol for the plan defined by the returned (f, g); the column
    marginal of that plan is exact up to rounding. Only g0 is used for the first f-update;
    f0 is accepted for API symmetry and ignored (the f-update overwrites it).
    """
    work = Work()
    with Timer(work):
        C = C.detach()
        log_a, log_b = torch.log(a), torch.log(b)
        g = torch.zeros(C.shape[1], dtype=C.dtype, device=C.device) if g0 is None else g0.detach().clone()
        f, lse = _f_update(g, C, log_a, eps)
        work.kernel_passes += 1
        history = []
        converged = False
        it = 0
        res = float("inf")
        while True:
            g = _g_update(f, C, log_b, eps)
            it += 1
            # row sums of the plan with (f, g): pi 1 = exp(f/eps + LSE_j((g - C)/eps))
            f_next, lse = _f_update(g, C, log_a, eps)
            work.kernel_passes += 2
            row = torch.exp(f / eps + lse)
            res = float(torch.sum(torch.abs(row - a)))
            history.append(res)
            if res <= tol and it >= min_iter:
                converged = True
                break
            if it >= max_iter:
                break      # return the pair (f, g) that `res` refers to
            f = f_next
        work.sinkhorn_iters += it
    return SinkhornResult(f=f, g=g, eps=eps, iters=it, converged=converged,
                          row_residual_l1=res, history=history, work=work)


def sinkhorn_eps_scaling(
    C, a, b, eps_target, eps_start=None, factor=0.5, tol=1e-9, stage_tol=1e-4,
    max_iter=100_000, g0=None,
) -> SinkhornResult:
    """Geometric eps-scaling: solve loosely at eps_start, eps_start*factor, ..., then eps_target
    to `tol`, warm-starting each stage. Work of all stages is accumulated."""
    if eps_start is None:
        eps_start = max(eps_target, float(C.max() - C.min()))
    work = Work()
    g = g0
    eps = eps_start
    while eps > eps_target:
        r = sinkhorn_log(C, a, b, eps, g0=g, tol=stage_tol, max_iter=max_iter)
        work.add(r.work)
        g = r.g
        eps = max(eps * factor, eps_target)
        if eps == eps_target:
            break
    r = sinkhorn_log(C, a, b, eps_target, g0=g, tol=tol, max_iter=max_iter)
    work.add(r.work)
    r.work = work
    return r


def sinkhorn_log_checkpoints(C, a, b, eps, tols, g0=None, max_iter=100_000):
    """One Sinkhorn run that snapshots (f, g) the first time the row residual drops below each
    tolerance in `tols` (any order). Snapshot k is exactly what `sinkhorn_log(..., tol=tols[k])`
    started from the same g0 would return, so its cost (iterations) is exact. Tolerances never
    reached before max_iter get no snapshot. Returns {tol: SinkhornResult}, total Work."""
    tols = sorted(tols, reverse=True)
    work = Work()
    out = {}
    with Timer(work):
        C = C.detach()
        log_a, log_b = torch.log(a), torch.log(b)
        g = torch.zeros(C.shape[1], dtype=C.dtype, device=C.device) if g0 is None else g0.detach().clone()
        f, lse = _f_update(g, C, log_a, eps)
        work.kernel_passes += 1
        it, k = 0, 0
        history = []
        while k < len(tols) and it < max_iter:
            g = _g_update(f, C, log_b, eps)
            it += 1
            f_next, lse = _f_update(g, C, log_a, eps)
            work.kernel_passes += 2
            res = float(torch.sum(torch.abs(torch.exp(f / eps + lse) - a)))
            history.append(res)
            while k < len(tols) and res <= tols[k]:
                snap_work = Work(sinkhorn_iters=it, kernel_passes=2 * it + 1)
                out[tols[k]] = SinkhornResult(f=f.clone(), g=g.clone(), eps=eps, iters=it,
                                              converged=True, row_residual_l1=res,
                                              history=[], work=snap_work)
                k += 1
            f = f_next
        work.sinkhorn_iters += it
    return out, work
