"""Hypergradients of Phi_eps(theta) = F(theta, pi*_eps(C_theta)).

In implicit/adjoint form, with G = dF/dpi:
    K [u; w] = [(G*P) 1; (G*P)^T 1],
    grad_C Phi = (1/eps) P * (u (+) w - G),
    grad_theta Phi = dF/dtheta (explicit) + J_{C_theta}^T grad_C Phi.
Given approximate potentials (f, g), the same formula evaluated at P = plan(f, g) defines the
inexact hypergradient g~ used by the outer method; K is built from P's own marginals.

Also provided: unrolled (automatic) differentiation through a fixed number of Sinkhorn
iterations, and the eps-derivative dPhi/deps = <grad_C Phi, log P> (the plan's eps-sensitivity is
the cost-sensitivity in direction C_dot = log P).
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from . import sensitivity
from .sinkhorn import plan_from_potentials, log_plan, _f_update, _g_update
from .work import Work, Timer


@dataclass
class BilevelProblem:
    """cost(theta) -> C (n x m, differentiable in theta); loss(theta, P) -> scalar F(theta, P)."""
    a: torch.Tensor
    b: torch.Tensor
    cost: Callable[[torch.Tensor], torch.Tensor]
    loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class HypergradResult:
    grad: torch.Tensor              # d Phi / d theta
    grad_C: torch.Tensor            # implicit part: d F(theta, pi(C)) / dC at fixed explicit theta
    loss: float
    P: torch.Tensor
    adjoint: Optional[sensitivity.AdjointResult] = None
    work: Work = field(default_factory=Work)
    g: Optional[torch.Tensor] = None      # final column potential (unrolled path), for warm starts


def _loss_parts(problem, theta, P):
    """F value, G = dF/dP and the explicit dF/dtheta at fixed P."""
    th = theta.detach().requires_grad_(True)
    Pv = P.detach().requires_grad_(True)
    F = problem.loss(th, Pv)
    G, dF_dth = torch.autograd.grad(F, [Pv, th], allow_unused=True)
    if dF_dth is None:
        dF_dth = torch.zeros_like(th)
    return float(F.detach()), G, dF_dth


def _vjp_cost(problem, theta, grad_C):
    th = theta.detach().requires_grad_(True)
    C = problem.cost(th)
    (v,) = torch.autograd.grad(C, th, grad_outputs=grad_C, allow_unused=True)
    return torch.zeros_like(th) if v is None else v


def grad_C_from_plan(P, G, eps, adjoint="direct", adjoint_tol=1e-10, adjoint_max_iter=10_000,
                     w0=None, factor=None):
    """Implicit cost-gradient (1/eps) P * (u (+) w - G) and the adjoint solve record."""
    T = G * P
    p, q = T.sum(1), T.sum(0)
    if adjoint == "direct":
        adj = sensitivity.solve_direct(P, p, q, factor=factor)
    elif adjoint == "cg":
        adj = sensitivity.solve_cg(P, p, q, tol=adjoint_tol, max_iter=adjoint_max_iter, w0=w0)
    else:
        raise ValueError(adjoint)
    grad_C = P * (adj.u[:, None] + adj.w[None, :] - G) / eps
    return grad_C, adj


def hypergradient(problem: BilevelProblem, theta, eps, f, g, adjoint="direct",
                  adjoint_tol=1e-10, adjoint_max_iter=10_000, w0=None, factor=None) -> HypergradResult:
    """Implicit hypergradient at the (possibly approximate) potentials (f, g)."""
    work = Work()
    with Timer(work):
        with torch.no_grad():
            C = problem.cost(theta.detach())
            P = plan_from_potentials(f, g, C, eps)
        F, G, dF_dth = _loss_parts(problem, theta, P)
        grad_C, adj = grad_C_from_plan(P, G, eps, adjoint, adjoint_tol, adjoint_max_iter, w0, factor)
        grad = dF_dth + _vjp_cost(problem, theta, grad_C)
    work.add(adj.work)
    work.wall_time -= adj.work.wall_time   # adjoint time already inside the outer timer
    return HypergradResult(grad=grad, grad_C=grad_C, loss=F, P=P, adjoint=adj, work=work)


def unrolled_hypergradient(problem: BilevelProblem, theta, eps, n_iter, g0=None) -> HypergradResult:
    """Automatic differentiation through n_iter log-domain Sinkhorn iterations started from the
    (detached) warm start g0. The plan is taken after the last g-update."""
    work = Work()
    with Timer(work):
        th = theta.detach().requires_grad_(True)
        C = problem.cost(th)
        log_a, log_b = torch.log(problem.a), torch.log(problem.b)
        g = torch.zeros(C.shape[1], dtype=C.dtype, device=C.device) if g0 is None else g0.detach()
        for _ in range(n_iter):
            f, _ = _f_update(g, C, log_a, eps)
            g = _g_update(f, C, log_b, eps)
        P = plan_from_potentials(f, g, C, eps)
        F = problem.loss(th, P)
        (grad,) = torch.autograd.grad(F, th)
        work.sinkhorn_iters += n_iter
        work.kernel_passes += 2 * n_iter
    return HypergradResult(grad=grad, grad_C=torch.empty(0), loss=float(F.detach()), P=P.detach(), work=work,
                           g=g.detach())


def dPhi_deps(problem: BilevelProblem, theta, eps, f, g, adjoint="direct"):
    """d Phi_eps(theta) / d eps = <grad_C Phi, log P> at the plan of (f, g)."""
    with torch.no_grad():
        C = problem.cost(theta.detach())
        logP = log_plan(f, g, C, eps)
    P = torch.exp(logP)
    _, G, _ = _loss_parts(problem, theta, P)
    grad_C, _ = grad_C_from_plan(P, G, eps, adjoint)
    return float(torch.sum(grad_C * logP))
