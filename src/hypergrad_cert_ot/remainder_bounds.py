"""Normalized spectral gaps and hypergradient error bounds.

This module implements the residual energy, the energy bootstrap, explicit
second-order remainders, and the exact second-order Taylor term used by the
certified controllers.

Notation: P is a Gibbs plan of (C, eps) with its own marginals r = P1, c = P^T 1 (for a Sinkhorn iterate after a g-update,
c = b exactly). K = [[D_r, P], [P^T, D_c]], D = diag(r, c), Q = D_r^{-1/2} P D_c^{-1/2}.
normalized gap gamma = 1 - sigma_2(Q) = smallest non-zero eigenvalue of D^{-1/2} K D^{-1/2}.
"""
import math

import torch

from . import bounds
from .sensitivity import solve_direct


def normalized_gap(P):
    """gamma = 1 - sigma_2(D_r^{-1/2} P D_c^{-1/2}) (dense SVD; floating-point accurate, NOT a certified bound)."""
    r, c = P.sum(1), P.sum(0)
    Q = P / torch.sqrt(r)[:, None] / torch.sqrt(c)[None, :]
    s = torch.linalg.svdvals(Q)
    return float(1.0 - s[1])


def certify_gap(P, guess, shrink=0.9, max_tries=60):
    """Certified lower bound on gamma: find mu with N + u u^T - mu I > 0 (Cholesky), N = I - Q^T Q (normalized Laplacian,
    null vector u = sqrt(c)/||sqrt(c)||), then lambda_2(N) = 1 - sigma_2^2 > mu and gamma = 1 - sigma_2 >= mu / 2.
    The exact-arithmetic implication is rigorous; the matrix test uses a
    floating-point safety margin rather than interval arithmetic."""
    r, c = P.sum(1), P.sum(0)
    Q = P / torch.sqrt(r)[:, None] / torch.sqrt(c)[None, :]
    N = torch.eye(P.shape[1], dtype=P.dtype, device=P.device) - Q.T @ Q
    u = torch.sqrt(c) / torch.linalg.norm(torch.sqrt(c))
    M0 = N + torch.outer(u, u)
    mu = 2.0 * guess * (2.0 - guess)            # lambda_2(N) = 1 - (1 - gamma)^2 = gamma (2 - gamma)
    margin = 64 * P.shape[1] * torch.finfo(P.dtype).eps
    for _ in range(max_tries):
        if mu <= margin:
            return 0.0
        L, info = torch.linalg.cholesky_ex(M0 - (mu + margin) * torch.eye(P.shape[1], dtype=P.dtype, device=P.device))
        if int(info) == 0:
            return 0.5 * mu
        mu *= shrink
    return 0.0


def residual_velocity(P, a, b):
    """Log-plan velocity h = u (+) w of the marginal path (a + s da, b + s db) at s = 1, with K [u; w] = [da; db],
    da = P1 - a, db = P^T 1 - b (both residuals allowed; sum da = sum db). Returns (h, E1) with E1^2 = ||h||_P^2 =
    [da; db]^T K^+ [da; db] (Gram identity)."""
    da, db = P.sum(1) - a, P.sum(0) - b
    adj = solve_direct(P, da, db)
    h = adj.u[:, None] + adj.w[None, :]
    E1 = float(torch.sqrt((P * h ** 2).sum()))
    return h, E1


def energy_bootstrap(E1, gamma1, m_min):
    """A = sqrt(2 / (gamma1 m_min)) E1; if 1.5 A < 1 the plan path stays in {e^{-psi} P <= pi <= e^{psi} P} with
    psi = -(2/3) log(1 - 1.5 A) (Theorem 5.6). Returns (A, psi) with
    psi = inf if the condition fails."""
    if gamma1 <= 0 or m_min <= 0:
        return float("inf"), float("inf")
    A = math.sqrt(2.0 / (gamma1 * m_min)) * E1
    if 1.5 * A >= 1.0:
        return A, float("inf")
    return A, -(2.0 / 3.0) * math.log(1.0 - 1.5 * A)


@bounds.exact_solves_only
def conservative_remainder(bm, theta, P, eps, gamma1, J=None):
    """Theorem 5.10: || (g~ - grad Phi) - d/ds grad Phi_s|_{s=1} || <= R2, with R2 computed from the residual
    energy E1, a (certified) normalized gap gamma1 <= gamma(P), the minimum marginal mass along the path, the loss constants
    on the neighbourhood and kappa_J^perp. Returns dict(R2, A, psi, E1, ...); R2 = inf if the bootstrap condition fails."""
    a, b = bm.a, bm.b
    h, E1 = residual_velocity(P, a, b)
    r, c = P.sum(1), P.sum(0)
    m_min = float(torch.min(torch.cat([torch.minimum(a, r), torch.minimum(b, c)])))
    A, psi = energy_bootstrap(E1, gamma1, m_min)
    out = dict(E1=E1, gamma1=gamma1, m_min=m_min, A=A, psi=psi, h_inf_at_1=float(h.abs().max()))
    if not math.isfinite(psi):
        out["R2"] = float("inf")
        return out
    e = math.exp(psi)
    Ebar = math.exp(psi / 2) * E1
    gam = gamma1 / e ** 2
    Hbar = math.sqrt(2.0 / (gam * m_min)) * Ebar
    G_bar, L_bar = bounds.loss_constants(bm, P, psi)
    T_bar = 2 * L_bar if bm.config.loss == "ce" else 0.0
    if J is None:
        J = cost_jacobian_fwd(bm.problem, theta)
    kperp = bounds.kappa_J_perp(J, P)
    Ybar = L_bar * Ebar + G_bar * Hbar
    hdot_pi = math.sqrt(2.0) * Hbar * Ebar / math.sqrt(gam)
    hdot_inf = 2.0 * Hbar * Ebar / (gam * math.sqrt(m_min))
    Ydot = (T_bar + L_bar) * Hbar * Ebar + L_bar * hdot_pi + Hbar * Ybar + G_bar * hdot_inf
    D2 = (Ydot + Hbar * Ybar) * math.exp(psi / 2) * kperp / eps
    out.update(Ebar=Ebar, gamma_low=gam, Hbar=Hbar, G_bar=G_bar, L_bar=L_bar, kappa_perp=kperp, R2=0.5 * D2)
    return out


def second_order_term(problem, theta, P, eps, J=None):
    """Exact d/ds grad Phi_s and d^2/ds^2 grad Phi_s at s = 1 along the marginal path (a + s da, b + s db), C fixed.
    Returns (D1, D2) as vectors in theta-space. D1 equals bounds.hypergrad_derivative along the same path.
    Formulas (Lemma 5.9): h = u (+) w, K[u;w] = [da;db]; hdot = u2 (+) w2, K[u2;w2] = -[(P h^2)1; (P h^2)^T 1];
    Y = G' + R h, R' = (I-Pi)G' - Pi(R h), Y' = G'' + R' h + R hdot, Z = Y' + ((I-Pi)Y) h;
    D1 = J^T vec(-(1/eps) P (I-Pi)Y), D2 = J^T vec(-(1/eps) P (I-Pi)Z); G', G'' are derivatives of grad F along
    pi(t) = P exp(t h + t^2/2 hdot) (which matches the exact path to second order)."""
    from torch.func import grad, jvp
    a, b = problem.a, problem.b
    h, _ = residual_velocity(P, a, b)
    m2 = P * h ** 2
    adj2 = solve_direct(P, -m2.sum(1), -m2.sum(0))
    hdot = adj2.u[:, None] + adj2.w[None, :]
    th = theta.detach()
    gradF = grad(lambda X: problem.loss(th, X))

    def G_of_t(t):
        return gradF(P * torch.exp(t * h + 0.5 * t * t * hdot))

    def Gdot_of_t(t):
        return jvp(G_of_t, (t,), (torch.ones_like(t),))[1]

    t0 = torch.zeros((), dtype=P.dtype, device=P.device)
    G = G_of_t(t0)
    Gd, Gdd = jvp(Gdot_of_t, (t0,), (torch.ones_like(t0),))
    proj = bounds._projection
    R = G - proj(P, G)
    Y = Gd + R * h
    Rd = (Gd - proj(P, Gd)) - proj(P, R * h)
    Yd = Gdd + Rd * h + R * hdot
    PY = Y - proj(P, Y)
    Z = Yd + PY * h
    T1 = -(1.0 / eps) * P * PY
    T2 = -(1.0 / eps) * P * (Z - proj(P, Z))
    if J is None:
        from .hypergrad import _vjp_cost
        return _vjp_cost(problem, theta, T1), _vjp_cost(problem, theta, T2)
    return J.T @ T1.reshape(-1), J.T @ T2.reshape(-1)


# ------------------------------------------------------------------------------------------------------------------------------
# Controller-side evaluation of the first-order certificate.
# ------------------------------------------------------------------------------------------------------------------------------
def normalized_gap_fast(P):
    """gamma estimate from the m x m normalized Laplacian N = I - Q^T Q: gamma = 1 - sqrt(1 - lambda_2(N)) (dense eigvalsh)."""
    r, c = P.sum(1), P.sum(0)
    Q = P / torch.sqrt(r)[:, None] / torch.sqrt(c)[None, :]
    N = torch.eye(P.shape[1], dtype=P.dtype, device=P.device) - Q.T @ Q
    lam = float(torch.linalg.eigvalsh(N)[1])
    lam = min(max(lam, 0.0), 1.0)
    return 1.0 - math.sqrt(1.0 - lam)


def cost_jacobian_fwd(problem, theta):
    """Dense cost Jacobian J (n*m x p) by forward-mode AD (p forward passes; bounds.cost_jacobian uses reverse mode over the n*m
    outputs, which is infeasible beyond n ~ 100)."""
    from torch.func import jacfwd
    th = theta.detach()
    J = jacfwd(problem.cost)(th)
    return J.reshape(-1, th.numel())


def kappa_perp_shared(J, P, factor):
    """Exact kappa_J^perp = sup_{|v|=1} ||(I - Pi_P) J v||_P using the shared Schur factorisation (p solves, one p x p eigenproblem)."""
    n, m = P.shape
    p = J.shape[1]
    cols = J.reshape(n, m, p)
    T = cols * P[:, :, None]
    from .sensitivity import solve_direct
    proj = torch.empty_like(cols)
    for k in range(p):
        adj = solve_direct(P, T[:, :, k].sum(1), T[:, :, k].sum(0), factor=factor)
        proj[:, :, k] = adj.u[:, None] + adj.w[None, :]
    Jm = cols.reshape(n * m, p)
    R = (cols - proj).reshape(n * m, p)
    M = Jm.T @ (R * P.reshape(-1, 1))
    M = 0.5 * (M + M.T)
    return float(torch.linalg.eigvalsh(M)[-1].clamp(min=0).sqrt())


def kappa_perp_moment(bm, theta, P):
    """Jacobian-free rigorous upper bound on kappa_perp for the scale-normalised Mahalanobis cost C = (qx (+) qy - 2 X M(theta) Y^T) / s
    (benchmark._assemble). (I - Pi) annihilates every u (+) w, so (I - Pi) J v = (I - Pi) z_v with
    z_v = -2 X A_v Y^T / s, A_v = DM[v]; Pi is the P-orthogonal projection onto {u (+) w}, hence ||(I - Pi) z||_P <= ||z - (ubar (+) 0)||_P for
    the P-conditional row mean ubar_i = sum_j P_ij z_ij / r_i, which gives sum_i (x_i x_i^T) (x) r_i Cov_P(y | i); likewise with columns.
    Returns (2/s) min over the two of sqrt(lambda_max(DM^T T DM)).  Cost O(n m d^2 + (n + m) d^4 + p^3); no cost Jacobian."""
    from torch.func import jacfwd
    X, Y, s = bm.X, bm.Y, bm.cost_scale
    n, d = X.shape
    m = Y.shape[0]
    r, c = P.sum(1), P.sum(0)
    DM = jacfwd(lambda th: bm.M_of(th).reshape(-1))(theta.detach())
    X2 = (X[:, :, None] * X[:, None, :]).reshape(n, d * d)
    Y2 = (Y[:, :, None] * Y[:, None, :]).reshape(m, d * d)
    yb = (P @ Y) / r[:, None]
    Ci = (P @ Y2) - r[:, None] * (yb[:, :, None] * yb[:, None, :]).reshape(n, d * d)
    xb = (P.T @ X) / c[:, None]
    Cj = (P.T @ X2) - c[:, None] * (xb[:, :, None] * xb[:, None, :]).reshape(m, d * d)
    out = []
    for W in (X2.T @ Ci, Cj.T @ Y2):                                   # [(a,c),(b,e)]
        T = W.reshape(d, d, d, d).permute(0, 2, 1, 3).reshape(d * d, d * d)
        G = DM.T @ T @ DM
        G = 0.5 * (G + G.T)
        out.append(2.0 / s * float(torch.linalg.eigvalsh(G)[-1].clamp(min=0).sqrt()))
    return min(out)


@bounds.exact_solves_only
def c1_certificate(bm, theta, P, eps, thresh, factor=None, J_holder=None, component="min", kappa="exact", gamma1=None):
    """Acceptance quantity of `cert_rem`: returns (est, R2, info) with est = ||D1|| (the first-order estimate, exact vector
    along the marginal path) and R2 the remainder of Theorem 5.10; R2 = inf if est > thresh (early exit: acceptance impossible) or if
    the gap certification or the bootstrap condition fails. J_holder: dict caching the dense cost Jacobian for the current theta.
    component: "min" (default: min(R2, R2^F) for CE losses), "C1" (conservative remainder only),
    "F" (flux remainder only; CE losses). kappa: "exact" (default: kappa_perp from the dense cost Jacobian) or "moment" (the
    Jacobian-free upper bound kappa_perp_moment; valid because both remainders are increasing in kappa_perp).  gamma1: a certified lower bound
    on gamma(P) supplied by the caller; None requests certification at the current iterate."""
    h = bounds.marginal_path_velocity(P, bm.a, eps, factor)
    est = float(torch.linalg.norm(bounds.hypergrad_derivative(bm.problem, theta, P, eps, h, factor=factor)))
    info = dict(est=est)
    if est > thresh:
        return est, float("inf"), info
    E1 = float(torch.sqrt((P * h ** 2).sum()))
    if gamma1 is None:
        g_guess = normalized_gap_fast(P)
        gamma1 = certify_gap(P, g_guess) if g_guess > 0 else 0.0
    else:
        g_guess = None
    r, c = P.sum(1), P.sum(0)
    m_min = float(torch.min(torch.cat([torch.minimum(bm.a, r), torch.minimum(bm.b, c)])))
    A, psi = energy_bootstrap(E1, gamma1, m_min)
    info.update(E1=E1, gamma_est=g_guess, gamma_cert=gamma1, A=A, psi=psi)
    if not math.isfinite(psi):
        return est, float("inf"), info
    e = math.exp(psi)
    Ebar = math.exp(psi / 2) * E1
    gam = gamma1 / e ** 2
    Hbar = math.sqrt(2.0 / (gam * m_min)) * Ebar
    G_bar, L_bar = bounds.loss_constants(bm, P, psi)
    T_bar = 2 * L_bar if bm.config.loss == "ce" else 0.0
    if kappa == "moment":
        kperp = kappa_perp_moment(bm, theta, P)
    else:
        if J_holder is not None and "J" not in J_holder:
            J_holder["J"] = cost_jacobian_fwd(bm.problem, theta)
        J = J_holder["J"] if J_holder is not None else cost_jacobian_fwd(bm.problem, theta)
        kperp = kappa_perp_shared(J, P, factor)
    Ybar = L_bar * Ebar + G_bar * Hbar
    hdot_pi = math.sqrt(2.0) * Hbar * Ebar / math.sqrt(gam)
    hdot_inf = 2.0 * Hbar * Ebar / (gam * math.sqrt(m_min))
    Ydot = (T_bar + L_bar) * Hbar * Ebar + L_bar * hdot_pi + Hbar * Ybar + G_bar * hdot_inf
    R2 = 0.5 * (Ydot + Hbar * Ybar) * math.exp(psi / 2) * kperp / eps
    info.update(R2_C1=R2, kappa_perp=kperp)
    if component == "F":
        assert bm.config.loss == "ce"
        R2 = float("inf")
    if bm.config.loss == "ce" and component != "C1":                                     # Theorem 5.11 (flux form); both bounds are valid, use the smaller
        lab, sig = bm.labeled, bm.sigma[bm.labeled]
        w = torch.zeros_like(P)
        w[lab, sig] = bm.a[lab] / bm.a[lab].sum()
        adj = solve_direct(P, -w.sum(1), -w.sum(0), factor=factor)
        e_pi = float(torch.sqrt((P * (adj.u[:, None] + adj.w[None, :]) ** 2).sum()))
        ebar_pi = math.exp(psi / 2) * e_pi
        ebar_inf = math.exp(1.5 * psi) * math.sqrt(2.0 / (gamma1 * m_min)) * e_pi
        Zbar = min(ebar_inf * hdot_pi, hdot_inf * ebar_pi) + 2.0 * Hbar ** 2 * ebar_pi
        R2F = 0.5 * math.exp(psi / 2) * kperp * Zbar / eps
        info.update(R2_F=R2F)
        R2 = min(R2, R2F)
    info.update(R2=R2)
    return est, R2, info


def _remainder_given_gap(bm, P, eps, E1, gamma1, m_min, kperp, e_pi):
    """min(R2, R2^F) of Corollary 5.13 for given E1, certified gap gamma1, m_min, kappa_perp (upper bound) and ||e_1||_P; identical formulas to
    c1_certificate. Every ingredient enters monotonically: the result is non-increasing in gamma1 and non-decreasing in E1 and kperp."""
    A, psi = energy_bootstrap(E1, gamma1, m_min)
    if not math.isfinite(psi):
        return float("inf"), A, psi
    e = math.exp(psi)
    Ebar = math.exp(psi / 2) * E1
    gam = gamma1 / e ** 2
    Hbar = math.sqrt(2.0 / (gam * m_min)) * Ebar
    G_bar, L_bar = bounds.loss_constants(bm, P, psi)
    T_bar = 2 * L_bar if bm.config.loss == "ce" else 0.0
    Ybar = L_bar * Ebar + G_bar * Hbar
    hdot_pi = math.sqrt(2.0) * Hbar * Ebar / math.sqrt(gam)
    hdot_inf = 2.0 * Hbar * Ebar / (gam * math.sqrt(m_min))
    Ydot = (T_bar + L_bar) * Hbar * Ebar + L_bar * hdot_pi + Hbar * Ybar + G_bar * hdot_inf
    R2 = 0.5 * (Ydot + Hbar * Ybar) * math.exp(psi / 2) * kperp / eps
    if e_pi is not None:
        ebar_pi = math.exp(psi / 2) * e_pi
        ebar_inf = math.exp(1.5 * psi) * math.sqrt(2.0 / (gamma1 * m_min)) * e_pi
        Zbar = min(ebar_inf * hdot_pi, hdot_inf * ebar_pi) + 2.0 * Hbar ** 2 * ebar_pi
        R2 = min(R2, 0.5 * math.exp(psi / 2) * kperp * Zbar / eps)
    return R2, A, psi


@bounds.exact_solves_only
def c1_certificate_fast(bm, theta, P, eps, thresh, factor, state):
    """Acceptance test of `cert_remNm`: the same certified bound ||D1|| + min(R2, R2^F) as c1_certificate, evaluated cheaply
    using the following inexpensive tests:
      * kappa_perp is replaced by the Jacobian-free upper bound kappa_perp_moment (Mahalanobis costs);
      * gamma(P) is not certified at iterates where no certified gap could pass: the test is first evaluated with an OPTIMISTIC gap
        g_hi >= gamma(P) (the bound is non-increasing in gamma1), and the Cholesky certification is attempted only if that passes;
      * a certified gap is propagated between the tested iterates of one outer step: if P' is entrywise within exp(+-rho) of P then
        exp(-2 rho) gamma(P) <= gamma(P') <= exp(2 rho) gamma(P) (Lemma 5.4).
    state: dict carried across the tested iterates of ONE outer step (anchor log-plan, its certified gap and its gap estimate).
    Returns (est, R2, info) like c1_certificate."""
    h = bounds.marginal_path_velocity(P, bm.a, eps, factor)
    est = float(torch.linalg.norm(bounds.hypergrad_derivative(bm.problem, theta, P, eps, h, factor=factor)))
    info = dict(est=est)
    if est > thresh:
        return est, float("inf"), info
    E1 = float(torch.sqrt((P * h ** 2).sum()))
    r, c = P.sum(1), P.sum(0)
    m_min = float(torch.min(torch.cat([torch.minimum(bm.a, r), torch.minimum(bm.b, c)])))
    logP = torch.log(P)
    g_est, g_lo = None, None
    if "logP" in state:
        rho = float((logP - state["logP"]).abs().max())
        g_hi = 1.01 * math.exp(2 * rho) * state["g_est"]
        g_lo = math.exp(-2 * rho) * state["g1"]
    else:
        g_est = normalized_gap_fast(P)
        g_hi = 1.01 * g_est
    info.update(E1=E1, gamma_hi=g_hi)
    A_hi, _ = energy_bootstrap(E1, g_hi, m_min)
    if not 1.5 * A_hi < 1.0:
        info.update(A=A_hi, skipped="bootstrap impossible")
        return est, float("inf"), info
    kperp = kappa_perp_moment(bm, theta, P)
    e_pi = None
    if bm.config.loss == "ce":
        lab, sig = bm.labeled, bm.sigma[bm.labeled]
        w = torch.zeros_like(P)
        w[lab, sig] = bm.a[lab] / bm.a[lab].sum()
        adj = solve_direct(P, -w.sum(1), -w.sum(0), factor=factor)
        e_pi = float(torch.sqrt((P * (adj.u[:, None] + adj.w[None, :]) ** 2).sum()))
    R_hi, _, _ = _remainder_given_gap(bm, P, eps, E1, g_hi, m_min, kperp, e_pi)
    info.update(kappa_perp=kperp)
    if est + R_hi > thresh:
        info.update(skipped="bound cannot pass")
        return est, float("inf"), info
    if g_lo is not None and g_lo > 0:
        R_lo, A, psi = _remainder_given_gap(bm, P, eps, E1, g_lo, m_min, kperp, e_pi)
        if est + R_lo <= thresh:
            info.update(gamma_cert=g_lo, gamma_propagated=True, A=A, psi=psi, R2=R_lo)
            return est, R_lo, info
    if g_est is None:
        g_est = normalized_gap_fast(P)
    g1 = certify_gap(P, g_est) if g_est > 0 else 0.0
    R2, A, psi = _remainder_given_gap(bm, P, eps, E1, g1, m_min, kperp, e_pi) if g1 > 0 else (float("inf"), float("inf"), float("inf"))
    if g1 > 0:
        state.update(logP=logP, g1=g1, g_est=g_est)
    info.update(gamma_cert=g1, gamma_est=g_est, A=A, psi=psi, R2=R2)
    return est, R2, info


# ------------------------------------------------------------------------------------------------------------------------------
# Inexpensive spectral-gap path for `cert_remNg`. The gap arguments are exact-arithmetic guarantees;
# floating-point rounding control is not an end-to-end certificate for every computed quantity.
# ------------------------------------------------------------------------------------------------------------------------------
GAP_INV_ITERS = 5
GAP_GUESS_FACTOR = 0.97
GAP_HI_GUARD = 1.01


def _c_project(w, c):
    """Projection removing the component along 1 in the D_c inner product (w -> w - (c.w / sum c) 1), so that w^T c = 0."""
    return w - (c @ w) / c.sum()


def _gap_rayleigh(factor, c, w):
    """G2: R(w) = w^T S w / w^T D_c w for w with w^T c = 0 (projected here); R(w) >= lambda_2(N) >= gamma (exact arithmetic)."""
    w = _c_project(w, c)
    return float((w @ (factor.S @ w)) / (c * w * w).sum())


def _gap_inverse_iteration(factor, c, w0, k=GAP_INV_ITERS):
    """k steps of inverse iteration for the pencil (S, D_c) on {w : w^T c = 0}, with the gauge-fixed factor of S already computed for the
    hypergradient (S y = D_c w is consistent because (D_c w)^T 1 = c^T w = 0). Returns (w, R(w)). Used only for the guess and for gamma_hi."""
    w = _c_project(w0, c)
    for _ in range(k):
        b = c * w
        y = torch.zeros_like(w)
        if factor.L is not None:
            y[:-1] = torch.cholesky_solve(b[:-1, None], factor.L)[:, 0]
        else:
            y[:-1] = torch.linalg.lu_solve(*factor.lu, b[:-1, None])[:, 0]
        w = _c_project(y, c)
        nrm = torch.sqrt((c * w * w).sum())
        if not (float(nrm) > 0 and math.isfinite(float(nrm))):
            break
        w = w / nrm
    return w, _gap_rayleigh(factor, c, w)


def certify_gap_congruent(factor, c, lam_hat):
    """One Cholesky test of X = S + c c^T / sum(c) - (mu + delta) D_c with mu = 0.97 lam_hat and a normalized margin
    delta = 64 m u. Success => lambda_2(N) > mu (exact arithmetic) => gamma > mu / 2; returns mu / 2, or None (caller falls back to the
    conservative fallback test)."""
    S = factor.S
    m = S.shape[0]
    delta = 64 * m * torch.finfo(S.dtype).eps
    mu = GAP_GUESS_FACTOR * lam_hat
    if not (mu > delta) or not math.isfinite(mu) or mu >= 1.0:
        return None
    X = S + torch.outer(c, c) / c.sum() - (mu + delta) * torch.diag(c)
    _, info = torch.linalg.cholesky_ex(X)
    return 0.5 * mu if int(info) == 0 else None


def plan_rounding_eta(f, g, C, eps):
    """F3(a): bound on the absolute rounding error of each computed log-plan entry, log fl(exp(fl((f_i + g_j - C_ij)/eps))), relative to the
    exact Gibbs plan of the stored potentials: eta = 8 u (|f|_inf + |g|_inf + |C|_inf) / eps + 4 u (standard floating-point model)."""
    u = torch.finfo(C.dtype).eps / 2
    return 8 * u * (float(f.abs().max()) + float(g.abs().max()) + float(C.abs().max())) / eps + 4 * u


def propagated_rho(logP, state, eta):
    """F3: rho_used = max|log P - log P_anchor| + eta(P) + eta(anchor); +inf (propagation disabled) if any entry of either plan is 0 or
    non-finite or rho is not finite (F3(b)). Can only make the certificate more conservative."""
    if "logP" not in state or state["logP"].shape != logP.shape:
        return float("inf")
    if not (bool(torch.isfinite(logP).all()) and state.get("finite", False)):
        return float("inf")
    rho = float((logP - state["logP"]).abs().max())
    if not math.isfinite(rho):
        return float("inf")
    return rho + eta + state["eta"]


@bounds.exact_solves_only
def c1_certificate_fastg(bm, theta, P, eps, thresh, factor, state, eta):
    """Acceptance test of `cert_remNg`: identical certified quantity and threshold as c1_certificate_fast; only the gap
    path differs: G2 Rayleigh upper bound for the optimistic pre-test, G3 propagation (with the F3 safeguards) from an anchor kept ACROSS
    outer steps, a single congruent Cholesky test for fresh certification, and certify_gap as fallback. `state` persists across outer steps."""
    from .sensitivity import SchurFactor
    if factor is None:
        factor = SchurFactor(P)
    h = bounds.marginal_path_velocity(P, bm.a, eps, factor)
    est = float(torch.linalg.norm(bounds.hypergrad_derivative(bm.problem, theta, P, eps, h, factor=factor)))
    info = dict(est=est)
    if est > thresh:
        return est, float("inf"), info
    E1 = float(torch.sqrt((P * h ** 2).sum()))
    r, c = P.sum(1), P.sum(0)
    m_min = float(torch.min(torch.cat([torch.minimum(bm.a, r), torch.minimum(bm.b, c)])))
    logP = torch.log(P)
    finite = bool(torch.isfinite(logP).all())
    m = P.shape[1]
    if "w" in state and state["w"].shape[0] == m:
        w = state["w"]
        lam_hi = _gap_rayleigh(factor, c, w)
    else:
        w0 = torch.linspace(-1.0, 1.0, m, dtype=P.dtype, device=P.device)
        w, lam_hi = _gap_inverse_iteration(factor, c, w0)
    g_hi = GAP_HI_GUARD * lam_hi                      # G2: gamma <= lambda_2 <= R(w)
    info.update(E1=E1, gamma_hi=g_hi)
    A_hi, _ = energy_bootstrap(E1, g_hi, m_min)
    if not 1.5 * A_hi < 1.0:
        info.update(A=A_hi, skipped="bootstrap impossible")
        return est, float("inf"), info
    kperp = kappa_perp_moment(bm, theta, P)
    e_pi = None
    if bm.config.loss == "ce":
        lab, sig = bm.labeled, bm.sigma[bm.labeled]
        wl = torch.zeros_like(P)
        wl[lab, sig] = bm.a[lab] / bm.a[lab].sum()
        adj = solve_direct(P, -wl.sum(1), -wl.sum(0), factor=factor)
        e_pi = float(torch.sqrt((P * (adj.u[:, None] + adj.w[None, :]) ** 2).sum()))
    R_hi, _, _ = _remainder_given_gap(bm, P, eps, E1, g_hi, m_min, kperp, e_pi)
    info.update(kappa_perp=kperp)
    if est + R_hi > thresh:
        info.update(skipped="bound cannot pass")
        return est, float("inf"), info
    rho_used = propagated_rho(logP, state, eta)
    if math.isfinite(rho_used) and state.get("g1", 0) > 0:
        g_lo = math.exp(-2.0 * rho_used) * state["g1"]
        R_lo, A, psi = _remainder_given_gap(bm, P, eps, E1, g_lo, m_min, kperp, e_pi)
        if est + R_lo <= thresh:
            info.update(gamma_cert=g_lo, gamma_propagated=True, rho_used=rho_used, A=A, psi=psi, R2=R_lo)
            return est, R_lo, info
    w, lam_hat = _gap_inverse_iteration(factor, c, w)
    g1 = certify_gap_congruent(factor, c, lam_hat)
    route = "congruent"
    if g1 is None:
        g_est = normalized_gap_fast(P)
        g1 = certify_gap(P, g_est) if g_est > 0 else 0.0
        route = "fallback"
    R2, A, psi = _remainder_given_gap(bm, P, eps, E1, g1, m_min, kperp, e_pi) if g1 > 0 else (float("inf"), float("inf"), float("inf"))
    if g1 > 0:
        state.update(logP=logP, g1=g1, eta=eta, w=w, lam_hat=lam_hat, finite=finite)
    info.update(gamma_cert=g1, gap_route=route, lam_hat=lam_hat, A=A, psi=psi, R2=R2)
    return est, R2, info


# ------------------------------------------------------------------------------------------------------------------------------
# Theorem 5.11 (flux form) for log-likelihood losses F1(pi) = -sum_{(i,j) in L} w_ij log pi_ij (+ const): the flux pi*G = -w does not
# depend on pi, so the remainder needs no bounds on G or its derivatives (no 1/pi constants).
# ------------------------------------------------------------------------------------------------------------------------------
@bounds.exact_solves_only
def remainder_flux(bm, theta, P, eps, gamma1, J=None, factor=None):
    """R2^F of Theorem 5.11: ||(g~ - grad Phi) - D1|| <= R2^F for the correspondence log-likelihood loss (bm.config.loss == 'ce').
    Ingredients: E1 (residual energy), gamma1 (certified normalized gap), m_min, kappa_perp and ||e_1||_P, the pi-norm of the
    projected loss gradient e = Pi_P G = u (+) w at the Sinkhorn iterate (the adjoint of the hypergradient; ||e||_P^2 = b_F^T K^+ b_F)."""
    assert bm.config.loss == "ce"
    a, b = bm.a, bm.b
    h, E1 = residual_velocity(P, a, b)
    r, c = P.sum(1), P.sum(0)
    m_min = float(torch.min(torch.cat([torch.minimum(a, r), torch.minimum(b, c)])))
    A, psi = energy_bootstrap(E1, gamma1, m_min)
    out = dict(E1=E1, gamma1=gamma1, m_min=m_min, A=A, psi=psi)
    if not math.isfinite(psi):
        out["R2"] = float("inf")
        return out
    lab, sig = bm.labeled, bm.sigma[bm.labeled]
    w = torch.zeros_like(P)
    w[lab, sig] = bm.a[lab] / bm.a[lab].sum()
    Fl = -w                                                    # flux pi * G
    adj = solve_direct(P, Fl.sum(1), Fl.sum(0), factor=factor)
    e_pi = float(torch.sqrt((P * (adj.u[:, None] + adj.w[None, :]) ** 2).sum()))
    e = math.exp(psi)
    Ebar = math.exp(psi / 2) * E1
    gam = gamma1 / e ** 2
    Hbar = math.sqrt(2.0 / (gam * m_min)) * Ebar
    ebar_pi = math.exp(psi / 2) * e_pi
    ebar_inf = math.exp(1.5 * psi) * math.sqrt(2.0 / (gamma1 * m_min)) * e_pi
    hdot_pi = math.sqrt(2.0) * Hbar * Ebar / math.sqrt(gam)
    hdot_inf = 2.0 * Hbar * Ebar / (gam * math.sqrt(m_min))
    if J is None:
        J = cost_jacobian_fwd(bm.problem, theta)
    kperp = bounds.kappa_J_perp(J, P) if factor is None else kappa_perp_shared(J, P, factor)
    Zbar = min(ebar_inf * hdot_pi, hdot_inf * ebar_pi) + 2.0 * Hbar ** 2 * ebar_pi
    out.update(e_pi=e_pi, kappa_perp=kperp, R2=0.5 * math.exp(psi / 2) * kperp * Zbar / eps)
    return out


# ------------------------------------------------------------------------------------------------------------------------------
# Floating-point-verified congruent gap test.
# The test is rigorous under the standard model of IEEE double-precision arithmetic (round to nearest, |delta| <= u), with no
# overflow and no underflow in forming the test matrix (checked: min P >= 2^-500), and with gradual underflow in the factorization
# covered by an absolute term. It certifies a lower bound on gamma of the STORED plan P (its floating-point entries, exactly);
# transfer to the exact Gibbs plan of the stored potentials uses the allowance eta(P) of plan_rounding_eta (library assumption on
# exp/log). The other ingredients of the certificate (E1, D1, kappa, remainder) are not covered.
# ------------------------------------------------------------------------------------------------------------------------------
import numpy as _np

_U = 2.0 ** -53
_TINY = 2.0 ** -1074
VERIFIED_SLACK = 1.01            # Inflation for rounding in the bound computations.
VERIFIED_TRIALS = 3              # Trial values mu_k = 0.97 lam_hat * 0.5^k, k = 0, 1, 2.


def _gamma(k):
    return k * _U / (1.0 - k * _U)


def _cholesky_unblocked(Y):
    """Unblocked Cholesky Y = R^T R (upper triangular R), one inner product per entry; returns R or None if a pivot is not positive.
    This is the algorithm covered by the backward-error bound |Delta Y| <= gamma_{m+1} |R^T||R| (Higham 2002, Thm 10.3)."""
    m = Y.shape[0]
    R = _np.zeros_like(Y)
    for j in range(m):
        v = Y[j, j:] - R[:j, j] @ R[:j, j:]
        piv = v[0]
        if not (piv > 0.0) or not _np.isfinite(piv):
            return None
        rjj = _np.sqrt(piv)
        R[j, j] = rjj
        R[j, j + 1:] = v[1:] / rjj
    return R


def verified_congruent_test(P, mu):
    """True only if X_mu = S + c c^T / 1^T c - mu D_c is positive definite for the exact real entries of the stored plan P (then
    gamma(P) > mu / 2, Proposition congruent). Rigorous under the floating-point assumptions stated above. Returns (ok, info)."""
    Pn = P.detach().cpu().numpy().astype(_np.float64)
    n, m = Pn.shape
    info = dict(mu=mu)
    if not (mu > 0.0) or mu >= 1.0 or not _np.all(_np.isfinite(Pn)) or Pn.min() < 2.0 ** -500 or Pn.max() > 1.0:
        info["reason"] = "domain"
        return False, info
    r = Pn.sum(axis=1)
    c = Pn.sum(axis=0)
    sig = c.sum()
    W = (Pn / r[:, None]).T @ Pn                      # W_jl = sum_i (P_ij / r_i) P_il
    Q = _np.outer(c, c) / sig
    muc = mu * c
    K = 4 * n + 2 * m + 5
    g = _gamma(K)
    gc = _gamma(m + 1) / (1.0 - _gamma(m + 1))
    tau = (2 * n + m + 10) * m * _TINY                  # gradual underflow in the factorization (absolute, Frobenius)
    s = 0.0
    M0 = W + Q
    M0[_np.diag_indices(m)] += c + muc
    for _ in range(4):                                  # choose the shift, then check the inequality it must satisfy
        Y = (_np.diag(c) - W) + Q
        Y[_np.diag_indices(m)] = (Y[_np.diag_indices(m)] - muc) - s
        M = M0.copy()
        M[_np.diag_indices(m)] += s
        eps_form = VERIFIED_SLACK * g * _np.linalg.norm(M, "fro") + tau
        beta = VERIFIED_SLACK * gc * _np.abs(_np.diag(Y)).sum() + tau
        need = VERIFIED_SLACK * (eps_form + beta)
        if s >= need:
            break
        s = 2.0 * need
    else:
        info["reason"] = "shift"
        return False, info
    info.update(shift=s, eps_form=eps_form, beta=beta)
    R = _cholesky_unblocked(Y)
    info["reason"] = "ok" if R is not None else "cholesky"
    return R is not None, info


def certify_gap_verified(P, lam_hat, eta):
    """Certified lower bound on gamma of the EXACT Gibbs plan of the stored potentials: exp(-2 eta) mu / 2 for the first trial value
    mu = 0.97 lam_hat 0.5^k (k < VERIFIED_TRIALS) that passes verified_congruent_test; 0.0 if none passes."""
    mu = GAP_GUESS_FACTOR * lam_hat
    last = {}
    for _ in range(VERIFIED_TRIALS):
        ok, last = verified_congruent_test(P, mu)
        if ok:
            return math.exp(-2.0 * eta) * 0.5 * mu, last
        mu *= 0.5
    return 0.0, last


@bounds.exact_solves_only
def c1_certificate_fastv(bm, theta, P, eps, thresh, factor, eta):
    """Acceptance test of `cert_remNv`: the certified quantity and threshold of cert_remNg, with the gap obtained only from the
    floating-point-verified congruent test at the tested iterate (no propagation, no dense fallback). The Rayleigh pre-test is kept; it can
    only skip a test, never certify."""
    from .sensitivity import SchurFactor
    if factor is None:
        factor = SchurFactor(P)
    h = bounds.marginal_path_velocity(P, bm.a, eps, factor)
    est = float(torch.linalg.norm(bounds.hypergrad_derivative(bm.problem, theta, P, eps, h, factor=factor)))
    info = dict(est=est)
    if est > thresh:
        return est, float("inf"), info
    E1 = float(torch.sqrt((P * h ** 2).sum()))
    r, c = P.sum(1), P.sum(0)
    m_min = float(torch.min(torch.cat([torch.minimum(bm.a, r), torch.minimum(bm.b, c)])))
    m = P.shape[1]
    w0 = torch.linspace(-1.0, 1.0, m, dtype=P.dtype, device=P.device)
    w, lam_hat = _gap_inverse_iteration(factor, c, w0)
    g_hi = GAP_HI_GUARD * lam_hat
    info.update(E1=E1, gamma_hi=g_hi)
    A_hi, _ = energy_bootstrap(E1, g_hi, m_min)
    if not 1.5 * A_hi < 1.0:
        info.update(A=A_hi, skipped="bootstrap impossible")
        return est, float("inf"), info
    kperp = kappa_perp_moment(bm, theta, P)
    e_pi = None
    if bm.config.loss == "ce":
        lab, sig = bm.labeled, bm.sigma[bm.labeled]
        wl = torch.zeros_like(P)
        wl[lab, sig] = bm.a[lab] / bm.a[lab].sum()
        adj = solve_direct(P, -wl.sum(1), -wl.sum(0), factor=factor)
        e_pi = float(torch.sqrt((P * (adj.u[:, None] + adj.w[None, :]) ** 2).sum()))
    R_hi, _, _ = _remainder_given_gap(bm, P, eps, E1, g_hi, m_min, kperp, e_pi)
    info.update(kappa_perp=kperp)
    if est + R_hi > thresh:
        info.update(skipped="bound cannot pass")
        return est, float("inf"), info
    g1, vinfo = certify_gap_verified(P, lam_hat, eta)
    R2, A, psi = _remainder_given_gap(bm, P, eps, E1, g1, m_min, kperp, e_pi) if g1 > 0 else (float("inf"), float("inf"), float("inf"))
    info.update(gamma_cert=g1, gap_route="verified", lam_hat=lam_hat, verified_reason=vinfo.get("reason"),
                verified_shift=vinfo.get("shift"), A=A, psi=psi, R2=R2)
    return est, R2, info
