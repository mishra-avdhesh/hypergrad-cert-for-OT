"""Linear systems with the entropic-OT sensitivity matrix

    K = [[diag(P 1), P], [P^T, diag(P^T 1)]]      (n+m square, PSD, null space span(1, -1)).

K appears in (i) the adjoint system of the hypergradient, (ii) the Newton system of the dual
(the dual Hessian is -K/eps), (iii) the eps-sensitivity of the plan. P may be an approximate
plan; K is always built from P's own marginals.

Solve K [u; w] = [p; q] (consistent iff sum p = sum q) by eliminating u:
    u = (p - P w) / (P 1),
    S w = q - P^T (p / (P 1)),   S = diag(P^T 1) - P^T diag(1/(P 1)) P   (m x m, PSD, S 1 = 0).
Gauge handling:
  * direct solver: fixes w_m = 0 and solves the leading (m-1) x (m-1) block by Cholesky;
  * CG solver: iterates in the complement 1^perp (rhs and iterates projected), which is the
    minimum-norm solution for w.
Both conventions give the same plan-level quantities (u (+) w is gauge invariant).
"""
from dataclasses import dataclass, field
from typing import Optional

import torch

from .work import Work, Timer


@dataclass
class AdjointResult:
    u: torch.Tensor
    w: torch.Tensor
    residual: float                 # ||S w - rhs_S||_2 = ||K [u;w] - [p;q]||_2 (u eliminated exactly)
    iters: int = 0
    converged: bool = True
    residual_history: list = field(default_factory=list)
    ritz_min: Optional[float] = None    # extreme Ritz values of S on 1^perp from the CG Lanczos
    ritz_max: Optional[float] = None    # recurrence (estimates of lambda_min / lambda_max)
    work: Work = field(default_factory=Work)
    factor: object = None               # SchurFactor used/created by a direct solve (reusable)


def schur_rhs(P, p, q):
    r = P.sum(1)
    return q - P.T @ (p / r)


def schur_matvec(P, r, c, w):
    return c * w - P.T @ ((P @ w) / r)


def schur_dense(P):
    r, c = P.sum(1), P.sum(0)
    return torch.diag(c) - P.T @ (P / r[:, None])


def _recover_u(P, r, p, w):
    return (p - P @ w) / r


class SchurFactor:
    """One dense factorisation of the Schur complement S(P), reusable for many right-hand sides
    (adjoint solve, marginal-path velocity, the two projections of the first-order estimator).
    Gauge: w_m = 0 (leading (m-1) x (m-1) block, Cholesky with LU fallback). Building S costs
    O(n m^2) and the factorisation O(m^3/3); each further solve costs O(m^2 + n m)."""

    def __init__(self, P):
        self.P = P
        self.r, self.c = P.sum(1), P.sum(0)
        self.S = torch.diag(self.c) - P.T @ (P / self.r[:, None])
        B = self.S[:-1, :-1]
        L, info = torch.linalg.cholesky_ex(B)
        self.L, self.lu = (L, None) if int(info) == 0 else (None, torch.linalg.lu_factor(B))

    def solve(self, p, q):
        rhs = q - self.P.T @ (p / self.r)
        w = torch.zeros_like(rhs)
        if self.L is not None:
            w[:-1] = torch.cholesky_solve(rhs[:-1, None], self.L)[:, 0]
        else:
            w[:-1] = torch.linalg.lu_solve(*self.lu, rhs[:-1, None])[:, 0]
        u = (p - self.P @ w) / self.r
        return u, w, float(torch.linalg.norm(self.S @ w - rhs))


def solve_direct(P, p, q, factor=None) -> AdjointResult:
    """Dense Cholesky solve of the Schur system with the gauge w_m = 0. Pass `factor` (a SchurFactor
    of the same P) to reuse an existing factorisation; the factor used is returned in `.factor`."""
    work = Work()
    with Timer(work):
        if factor is None:
            factor = SchurFactor(P)
            work.dense_factorizations += 1
        u, w, res = factor.solve(p, q)
    return AdjointResult(u=u, w=w, residual=res, work=work, factor=factor)


def solve_cg(P, p, q, tol=1e-10, max_iter=10_000, w0=None, precondition=False) -> AdjointResult:
    """CG (optionally Jacobi-preconditioned) on the Schur system in 1^perp.

    Stops when ||S w - rhs||_2 <= tol (absolute). Records the residual history and the extreme
    Ritz values of the Lanczos tridiagonal matrix built from the CG coefficients: these estimate
    the extreme eigenvalues of S on 1^perp without preconditioning, and of diag(S)^-1 S with it.
    Each iteration costs one Schur mat-vec = two passes over P.
    """
    work = Work()
    with Timer(work):
        r_, c_ = P.sum(1), P.sum(0)
        rhs = schur_rhs(P, p, q)
        rhs = rhs - rhs.mean()
        m = rhs.shape[0]
        w = torch.zeros(m, dtype=P.dtype, device=P.device) if w0 is None else (w0 - w0.mean()).clone()
        Minv = 1.0 / torch.clamp(schur_diag(P, r_), min=1e-300) \
            if precondition else torch.ones(m, dtype=P.dtype, device=P.device)
        res_vec = rhs - schur_matvec(P, r_, c_, w)
        res_vec = res_vec - res_vec.mean()
        work.adjoint_matvecs += 1
        z = Minv * res_vec
        d = z.clone()
        rz = float(res_vec @ z)
        hist = [float(torch.linalg.norm(res_vec))]
        alphas, betas = [], []
        it = 0
        converged = hist[-1] <= tol
        while not converged and it < max_iter:
            Sd = schur_matvec(P, r_, c_, d)
            work.adjoint_matvecs += 1
            dSd = float(d @ Sd)
            if dSd <= 0:
                break
            alpha = rz / dSd
            w = w + alpha * d
            res_vec = res_vec - alpha * Sd
            res_vec = res_vec - res_vec.mean()
            it += 1
            hist.append(float(torch.linalg.norm(res_vec)))
            alphas.append(alpha)
            if hist[-1] <= tol:
                converged = True
                break
            z = Minv * res_vec
            rz_new = float(res_vec @ z)
            beta = rz_new / rz
            betas.append(beta)
            rz = rz_new
            d = z + beta * d
        w = w - w.mean()
        u = _recover_u(P, r_, p, w)
        # true residual (not the recursively updated one)
        res = float(torch.linalg.norm(schur_matvec(P, r_, c_, w) - rhs))
        work.adjoint_matvecs += 1
        work.adjoint_iters += it
        rmin, rmax = _ritz_extremes(alphas, betas)
    return AdjointResult(u=u, w=w, residual=res, iters=it, converged=converged,
                         residual_history=hist, ritz_min=rmin, ritz_max=rmax, work=work)


def schur_diag(P, r):
    """diag(S) without forming S: S_jj = c_j - sum_i P_ij^2 / r_i."""
    return P.sum(0) - (P * P / r[:, None]).sum(0)


def _ritz_extremes(alphas, betas):
    """Eigenvalues of the Lanczos tridiagonal T_k from CG coefficients:
    T_kk = 1/alpha_k + beta_{k-1}/alpha_{k-1},  T_{k,k+1} = sqrt(beta_k)/alpha_k."""
    k = len(alphas)
    if k == 0:
        return None, None
    T = torch.zeros(k, k, dtype=torch.float64)  # tiny; always on CPU
    for i in range(k):
        T[i, i] = 1.0 / alphas[i] + (betas[i - 1] / alphas[i - 1] if i > 0 else 0.0)
        if i + 1 < k:
            T[i, i + 1] = T[i + 1, i] = (betas[i] ** 0.5) / alphas[i]
    ev = torch.linalg.eigvalsh(T)
    return float(ev[0]), float(ev[-1])


def smallest_nonzero_eig_schur(P):
    """Exact lambda_2(S) (smallest eigenvalue on 1^perp) by dense eigendecomposition. Diagnostic
    only (O(m^3)); used by tests and small problems."""
    ev = torch.linalg.eigvalsh(schur_dense(P))
    return float(ev[1])
