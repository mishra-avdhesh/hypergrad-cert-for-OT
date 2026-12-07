"""Outer (upper-level) loop with warm starts, and the simple baseline allocation policies.

Every policy decides, at outer step t, the entropy eps_t, the Sinkhorn tolerance delta_t (on the
l1 row-marginal residual; the column marginal is exact) and the adjoint solver/tolerance eta_t.
The runner always warm-starts Sinkhorn from the previous step's potentials (also across eps
changes, since potentials are in cost units) and CG from the previous adjoint solution, so all
methods use the same warm-start policy. `warm_start=False` is available for direct comparison.

Baseline policies:
  FixedAccurate          eps = eps_bar, tight fixed tolerance            (reference quality & cost)
  FixedEpsAdaptiveTol    eps = eps_bar, delta_t = clip(c * ||g_{t-1}||)   (tolerance-only control)
  EpsSchedule            eps_t = max(eps_bar, eps0 * rate^t), fixed tol  (predetermined continuation)
  EpsScheduleAdaptiveTol both of the above                                (critical baseline)
Oracle and certificate-driven controllers implement the same `decide` interface.
"""
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import torch

from .hypergrad import BilevelProblem, hypergradient
from .sinkhorn import sinkhorn_log
from .work import Work


@dataclass
class StepDecision:
    eps: float
    sinkhorn_tol: float
    adjoint: str = "cg"
    adjoint_tol: float = 1e-10


def _clip(x, lo, hi):
    return min(max(x, lo), hi)


@dataclass
class FixedAccurate:
    eps_bar: float
    tol: float = 1e-10
    adjoint: str = "direct"
    adjoint_tol: float = 1e-12
    name: str = "fixed_accurate"

    def decide(self, t, hist):
        return StepDecision(self.eps_bar, self.tol, self.adjoint, self.adjoint_tol)


@dataclass
class FixedEpsAdaptiveTol:
    eps_bar: float
    c: float = 1e-2               # delta_t = c * ||g_{t-1}||, eta_t = c_adj * ||g_{t-1}||
    c_adj: float = 1e-2
    tol_min: float = 1e-10
    tol_max: float = 1e-2
    name: str = "fixed_eps_adaptive_tol"

    def decide(self, t, hist):
        gn = hist[-1]["grad_norm"] if hist else float("inf")
        return StepDecision(self.eps_bar, _clip(self.c * gn, self.tol_min, self.tol_max), "cg",
                            _clip(self.c_adj * gn, self.tol_min, self.tol_max))


@dataclass
class EpsSchedule:
    eps_bar: float
    eps0: float
    rate: float = 0.9             # geometric decrease per outer step
    tol: float = 1e-10
    adjoint: str = "cg"
    adjoint_tol: float = 1e-10
    name: str = "eps_schedule"

    def eps_at(self, t):
        return max(self.eps_bar, self.eps0 * self.rate ** t)

    def decide(self, t, hist):
        return StepDecision(self.eps_at(t), self.tol, self.adjoint, self.adjoint_tol)


@dataclass
class EpsScheduleAdaptiveTol:
    eps_bar: float
    eps0: float
    rate: float = 0.9
    c: float = 1e-2
    c_adj: float = 1e-2
    tol_min: float = 1e-10
    tol_max: float = 1e-2
    name: str = "eps_schedule_adaptive_tol"

    def decide(self, t, hist):
        gn = hist[-1]["grad_norm"] if hist else float("inf")
        return StepDecision(max(self.eps_bar, self.eps0 * self.rate ** t),
                            _clip(self.c * gn, self.tol_min, self.tol_max), "cg",
                            _clip(self.c_adj * gn, self.tol_min, self.tol_max))


@dataclass
class OuterResult:
    theta: torch.Tensor
    history: list
    work: Work
    policy: str


def run_outer(problem: BilevelProblem, policy, theta0, steps: int, lr: float,
              warm_start: bool = True, max_sinkhorn: int = 100_000,
              callback: Optional[Callable] = None, project_homogeneous: bool = False) -> OuterResult:
    """Plain gradient descent theta <- theta - lr * g~_t with the policy's accuracy allocation.

    project_homogeneous: step along (I - theta theta^T/|theta|^2) g~ as in
    Theorem SM2.8 of the supplement. This is valid when Phi is 0-homogeneous
    in theta, for example for the scale-normalised
    benchmark without ridge). Keeps |theta| nondecreasing and never increases the error.

    Per-step records hold the decision, the work spent (Sinkhorn iterations, kernel passes,
    adjoint iterations, wall-clock), the approximate loss at eps_t and ||g~_t||. Target-quality
    evaluation at eps_bar (reference solves) is done by the caller through `callback`, and its
    cost is *not* counted as method work.
    """
    theta = theta0.detach().clone()
    total = Work()
    hist = []
    g_pot, w_adj = None, None
    for t in range(steps):
        dec = policy.decide(t, hist)
        with torch.no_grad():
            C = problem.cost(theta)
        sk = sinkhorn_log(C, problem.a, problem.b, dec.eps, g0=g_pot if warm_start else None,
                          tol=dec.sinkhorn_tol, max_iter=max_sinkhorn)
        hg = hypergradient(problem, theta, dec.eps, sk.f, sk.g, adjoint=dec.adjoint,
                           adjoint_tol=dec.adjoint_tol, w0=w_adj if warm_start else None)
        step_work = Work().add(sk.work).add(hg.work)
        total.add(step_work)
        rec = {"t": t, **asdict(dec), "sinkhorn_iters": sk.iters, "sinkhorn_converged": sk.converged,
               "row_residual_l1": sk.row_residual_l1, "adjoint_iters": hg.adjoint.iters,
               "adjoint_residual": hg.adjoint.residual, "loss_eps_t": hg.loss,
               "grad_norm": float(torch.linalg.norm(hg.grad)), "work": step_work.as_dict()}
        if callback is not None:
            rec.update(callback(t, theta, hg))
        hist.append(rec)
        g_pot, w_adj = sk.g, hg.adjoint.w
        step = hg.grad
        if project_homogeneous:
            step = step - (step @ theta) / (theta @ theta) * theta
        theta = theta - lr * step
    return OuterResult(theta=theta, history=hist, work=total, policy=getattr(policy, "name", ""))
