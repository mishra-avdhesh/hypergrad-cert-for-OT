"""High-accuracy reference solves, independent of the inexact path they are used to evaluate.

Reference plan: eps-scaled log-domain Sinkhorn (cold start) to a moderate residual (1e-6: Newton
converges quadratically from there, and Sinkhorn is slow at small eps), then Newton's
method on the dual (Hessian -K/eps, gauge fixed by freezing the last column potential g_m) until
the total marginal residual ||P1 - a||_1 + ||P^T 1 - b||_1 reaches `tol` (default 1e-13, close
to double-precision limits for probability vectors). Reference hypergradient: direct (Cholesky)
adjoint solve at the reference plan. Dense O((n+m)^3) steps: meant for n, m <= ~2000.
"""
from dataclasses import dataclass, field

import math

import torch

from . import sensitivity
from .certificates import dual_value, marginal_residuals
from .hypergrad import BilevelProblem, HypergradResult, hypergradient
from .sinkhorn import sinkhorn_eps_scaling, plan_from_potentials
from .work import Work, Timer


@dataclass
class ReferenceResult:
    f: torch.Tensor
    g: torch.Tensor
    eps: float
    residual_l1: float          # ||P1 - a||_1 + ||P^T 1 - b||_1
    newton_iters: int
    converged: bool
    work: Work = field(default_factory=Work)

    def plan(self, C):
        return plan_from_potentials(self.f, self.g, C, self.eps)


def _total_residual(P, a, b):
    ra, rb = marginal_residuals(P, a, b)
    return ra + rb


def solve_reference(C, a, b, eps, tol=1e-13, sinkhorn_tol=1e-6, max_sinkhorn=200_000,
                    newton_max=60, g0=None) -> ReferenceResult:
    """g0: optional warm start taken from a *previous reference solve* (never from the inexact
    path being evaluated); without it, a cold eps-scaled Sinkhorn is used."""
    work = Work()
    with Timer(work):
        C = C.detach()
        if g0 is None:
            sk = sinkhorn_eps_scaling(C, a, b, eps, tol=sinkhorn_tol, max_iter=max_sinkhorn)
        else:
            from .sinkhorn import sinkhorn_log
            sk = sinkhorn_log(C, a, b, eps, g0=g0, tol=sinkhorn_tol, max_iter=max_sinkhorn)
        work.add(sk.work)
        f, g = sk.f.clone(), sk.g.clone()
        P = plan_from_potentials(f, g, C, eps)
        res = _total_residual(P, a, b)
        it = 0
        while res > tol and it < newton_max:
            # Newton on the concave dual: K [df; dg] = eps * [a - P1; b - P^T1], gauge dg_m = 0
            p, q = eps * (a - P.sum(1)), eps * (b - P.sum(0))
            q = q - (q.sum() - p.sum()) / q.shape[0]   # enforce exact consistency of the system
            step = sensitivity.solve_direct(P, p, q)
            df, dg = step.u, step.w
            if not (torch.isfinite(df).all() and torch.isfinite(dg).all()):
                break                                   # numerically singular Newton system
            D0 = dual_value(f, g, C, a, b, eps)
            t, accepted = 1.0, False
            while t >= 1e-6:   # backtracking on the dual objective (full steps near the solution)
                f_new, g_new = f + t * df, g + t * dg
                D_new = dual_value(f_new, g_new, C, a, b, eps)
                if math.isfinite(D_new) and D_new >= D0 - 1e-15 * abs(D0):
                    accepted = True
                    break
                t *= 0.5
            if not accepted:
                break
            P_new = plan_from_potentials(f_new, g_new, C, eps)
            new_res = _total_residual(P_new, a, b)
            it += 1
            work.dense_factorizations += 1
            if not math.isfinite(new_res) or (new_res >= res and res < 1e3 * tol):
                break        # stagnation at rounding level (keep the previous iterate)
            f, g, P, res = f_new, g_new, P_new, new_res
        if res > tol:
            # Newton unavailable or stalled (tiny lambda_2 at small eps): finish with Sinkhorn
            from .sinkhorn import sinkhorn_log
            sk2 = sinkhorn_log(C, a, b, eps, g0=g, tol=tol, max_iter=max_sinkhorn)
            work.add(sk2.work)
            P2 = plan_from_potentials(sk2.f, sk2.g, C, eps)
            res2 = _total_residual(P2, a, b)
            if res2 < res:
                f, g, P, res = sk2.f, sk2.g, P2, res2
        work.newton_iters += it
    return ReferenceResult(f=f, g=g, eps=eps, residual_l1=res, newton_iters=it,
                           converged=res <= tol, work=work)


def reference_hypergradient(problem: BilevelProblem, theta, eps, tol=1e-13, g0=None):
    """(HypergradResult, ReferenceResult) with a Newton-polished plan and a direct adjoint."""
    with torch.no_grad():
        C = problem.cost(theta.detach())
    ref = solve_reference(C, problem.a, problem.b, eps, tol=tol, g0=g0)
    hg = hypergradient(problem, theta, eps, ref.f, ref.g, adjoint="direct")
    return hg, ref


def reference_objective(problem: BilevelProblem, theta, eps, tol=1e-13) -> float:
    """Phi_eps(theta) evaluated at the reference plan (used for finite differences)."""
    with torch.no_grad():
        C = problem.cost(theta.detach())
        ref = solve_reference(C, problem.a, problem.b, eps, tol=tol)
        return float(problem.loss(theta.detach(), ref.plan(C)))
