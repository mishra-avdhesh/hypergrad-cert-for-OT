"""Hypergradient-error certificates and curvature bounds.

Status labels used in docstrings:
  [PROVEN]      established in exact arithmetic.
  [PROVEN-FP]   proven in exact arithmetic; the floating-point certification uses a heuristic
                safety margin, not interval arithmetic.
  [CITED]       relies on a published theorem (reference given), not re-proved here.
  [EMPIRICAL]   estimator without a guarantee.

Notation: S = S(P) = diag(P^T 1) - P^T diag(1/(P 1)) P is the Laplacian of the weighted graph
W_jl = sum_i P_ij P_il / r_i; lambda_2(S) is its smallest eigenvalue on 1^perp.
"""
import contextlib
import functools
import math

import torch

from . import sensitivity


@contextlib.contextmanager
def exact_solves():
    """Use direct Schur solves within the context and restore the prior solver afterward.

    Certified bounds require direct solves for the projections forming the
    first-order term. The accuracy of a supplied hypergradient remains the
    caller's responsibility.
    """
    global LINEAR_SOLVER
    saved, LINEAR_SOLVER = LINEAR_SOLVER, "direct"
    try:
        yield
    finally:
        LINEAR_SOLVER = saved


def exact_solves_only(fn):
    """Decorator for the rigorous certificates: `fn` always runs with direct Schur solves (see exact_solves)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with exact_solves():
            return fn(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------------------------------
# curvature (lambda_2 of the Schur complement)
# --------------------------------------------------------------------------------------------
def cross_ratio_spread(C, eps, chunk=64):
    """Delta = max_{j,l} osc_i (C_il - C_ij) / eps = max over 2x2 minors of the log cross-ratio of
    any Gibbs plan exp((f+g-C)/eps). Independent of the potentials and of the marginals."""
    n, m = C.shape
    best = -float("inf")
    for j0 in range(0, m, chunk):
        Cj = C[:, j0:j0 + chunk]                                    # n x k
        diff = C[:, None, :] - Cj[:, :, None]                        # n x k x m : C_il - C_ij
        osc = diff.max(0).values - diff.min(0).values                # k x m
        best = max(best, float(osc.max()))
    return best / eps


def lambda2_lower_doeblin(C, eps, c_min):
    """[PROVEN] lambda_2(S(P)) >= min_j c_j * exp(-Delta) for every Gibbs plan P of (C, eps) with
    column sums c. Returns (bound, log_bound) (the bound underflows for large Delta)."""
    D = cross_ratio_spread(C, eps)
    logb = math.log(c_min) - D
    return math.exp(logb) if logb > -700 else 0.0, logb


def lambda2_lower_birkhoff(C, eps, c_min):
    """[CITED: Birkhoff-Hopf contraction theorem; eigenvalue bound |lambda_2| <= tau_B]
    lambda_2(S) >= min c * sech^2(Delta/4). Returns (bound, log_bound)."""
    D = cross_ratio_spread(C, eps)
    x = D / 4
    log_sech2 = -2 * (x + math.log1p(math.exp(-2 * x)) - math.log(2))   # log sech^2(x), stable
    logb = math.log(c_min) + log_sech2
    return math.exp(logb) if logb > -700 else 0.0, logb


def lambda2_lower_complete_graph(P):
    """[PROVEN] lambda_2(S) >= m * min_{j != l} W_jl (comparison with the complete graph)."""
    r = P.sum(1)
    W = P.T @ (P / r[:, None])
    m = W.shape[0]
    W = W + torch.diag(torch.full((m,), float("inf"), dtype=W.dtype, device=W.device))
    return float(m * W.min())


def lambda2_certify(P, guess, shrink=0.9, max_tries=60):
    """[PROVEN-FP] Largest mu of the form guess * shrink^k (minus a floating-point margin) such
    that S + 11^T/m - mu I admits a Cholesky factorisation, which certifies lambda_2(S) >= mu
    (in exact arithmetic; requires mu < 1, the eigenvalue on span{1}). Costs one O(m^3)
    factorisation per try. Returns 0.0 if nothing is certified."""
    S = sensitivity.schur_dense(P)
    m = S.shape[0]
    A = S + torch.ones(m, m, dtype=S.dtype, device=S.device) / m
    margin = 10 * m * torch.finfo(S.dtype).eps * float(torch.linalg.norm(S))
    mu = min(guess, 0.99)
    for _ in range(max_tries):
        _, info = torch.linalg.cholesky_ex(A - mu * torch.eye(m, dtype=S.dtype, device=S.device))
        if int(info) == 0:
            return max(mu - margin, 0.0)
        mu *= shrink
    return 0.0


def lambda2_exact(P):
    """Dense eigenvalue (diagnostic; floating-point accurate to ~m * u * ||S||)."""
    return sensitivity.smallest_nonzero_eig_schur(P)


# --------------------------------------------------------------------------------------------
# problem-dependent constants
# --------------------------------------------------------------------------------------------
def cost_jacobian(problem, theta):
    """J (n*m x p) of C(theta)."""
    J = torch.autograd.functional.jacobian(problem.cost, theta.detach())
    return J.reshape(-1, theta.numel())


def kappa_J(J, P):
    """sup_{|v|=1} ||J v||_{L2(P)} = sqrt(lambda_max(J^T diag(P) J)) [exact]."""
    G = J.T @ (J * P.reshape(-1, 1))
    return float(torch.linalg.eigvalsh(G)[-1].clamp(min=0).sqrt())


def loss_constants(bm, P, psi):
    """(G_bar, L_bar) for the benchmark losses on N(P, psi) = {e^-psi P <= pi <= e^psi P}:
    G_bar >= sup ||grad F(pi)||_{L2(pi)},  L_bar >= sup max_ij |H_ij(pi)| pi_ij  (H diagonal).
    [PROVEN] for the two losses implemented in benchmark.py."""
    cfg = bm.config
    if cfg.loss == "ce":
        lab, sig = bm.labeled, bm.sigma[bm.labeled]
        a_l = bm.a[lab]
        A = float(a_l.sum())
        p = P[lab, sig]
        G_bar = math.exp(psi / 2) * math.sqrt(float((a_l ** 2 / p).sum())) / A
        L_bar = math.exp(psi) * float((a_l / p).max()) / A
    elif cfg.loss == "l2":
        n = cfg.n
        up = math.exp(psi) * P
        G_bar = n * math.exp(psi / 2) * math.sqrt(float((P * (up + bm.plan_gt) ** 2).sum()))
        L_bar = n * float(up.max())
    elif cfg.loss == "l2lab":
        # labeled-row restriction of the "l2" constants (same argument: |pi - P_gt| <= e^psi P + P_gt, Hessian n on labeled rows, 0 elsewhere)
        n, lab = cfg.n, bm.labeled
        up = math.exp(psi) * P[lab]
        G_bar = n * math.exp(psi / 2) * math.sqrt(float((P[lab] * (up + bm.plan_gt[lab]) ** 2).sum()))
        L_bar = n * float(up.max())
    else:
        raise ValueError(cfg.loss)
    if cfg.ridge != 0.0:
        pass   # ridge acts on theta only: identical in exact and inexact hypergradients
    return G_bar, L_bar


# --------------------------------------------------------------------------------------------
# certificates
# --------------------------------------------------------------------------------------------
def bootstrap_psi(p, q, iters=200):
    """Smallest psi_bar with p + 4 q e^psi_bar <= psi_bar (fixed-point iteration from p + 4q),
    inflated by 1% so the inequality is strict; returns inf if none exists."""
    if not (math.isfinite(p) and math.isfinite(q)):
        return float("inf")
    psi = p + 4 * q
    for _ in range(iters):
        new = p + 4 * q * math.exp(min(psi, 700))
        if new > 50:
            return float("inf")
        if abs(new - psi) <= 1e-14 * max(1.0, psi):
            psi = new
            break
        psi = new
    psi = 1.01 * psi + 1e-300
    if p + 4 * q * math.exp(psi) >= psi:
        return float("inf")
    return psi


@exact_solves_only
def b_ot_local(bm, theta, P_tilde, eps, mu, J=None):
    """[PROVEN, earlier zeroth-order bounds; supplement, Section SM11] Bound on
    ||g~ - grad Phi_eps(theta)||_2 where g~ is the
    implicit hypergradient at the Sinkhorn plan P_tilde (exact column marginals b) and the exact
    hypergradient uses the true marginals (a, b); requires mu <= lambda_2(S(P_tilde)).
    Returns dict with the bound and its ingredients (bound = inf if the bootstrap fails)."""
    a = bm.a
    a_t = P_tilde.sum(1)
    da = a_t - a
    p = float((da.abs() / torch.minimum(a, a_t)).max())
    q = float(da.abs().sum()) / mu if mu > 0 else float("inf")
    psi = bootstrap_psi(p, q)
    out = dict(p=p, q=q, psi=psi, mu=mu)
    if not math.isfinite(psi):
        out["bound"] = float("inf")
        return out
    H = p + 2 * q * math.exp(psi)
    G_bar, L_bar = loss_constants(bm, P_tilde, psi)
    if J is None:
        J = cost_jacobian(bm.problem, theta)
    kJ = kappa_J(J, P_tilde)
    out.update(H=H, G_bar=G_bar, L_bar=L_bar, kappa_J=kJ,
               bound=(L_bar + G_bar) * H * math.exp(psi / 2) * kJ / eps)
    return out


def b_adj(adj_residual, mu, kJ, eps):
    """[PROVEN, earlier zeroth-order bounds; supplement, Section SM11] Error of
    the hypergradient caused by an inexact
    adjoint (Schur) solve with residual ||S w~ - rhs||_2, u recovered exactly, mu <= lambda_2(S):
    ||g~_adj - g~_exact_adj||_2 <= ||r||_2 / sqrt(mu) * kappa_J / eps."""
    return float("inf") if mu <= 0 else adj_residual / math.sqrt(mu) * kJ / eps


# --------------------------------------------------------------------------------------------
# first-order estimators  [EMPIRICAL as error estimates; the derivatives themselves are exact]
# --------------------------------------------------------------------------------------------
LINEAR_SOLVER = "direct"     # "direct" (dense Cholesky) or "cg" (matrix-free, for large m)
CG_TOL = 1e-10


def _solve(P, p, q, factor=None):
    # A supplied Schur factorization is always used, independently of LINEAR_SOLVER.
    if LINEAR_SOLVER == "cg" and factor is None:
        return sensitivity.solve_cg(P, p, q, tol=CG_TOL)
    return sensitivity.solve_direct(P, p, q, factor=factor)


def _projection(P, X, factor=None):
    """Pi_P X: the L2(P)-orthogonal projection of X onto {u (+) w} (one Schur solve; pass the
    SchurFactor of P to reuse a factorisation)."""
    T = X * P
    adj = _solve(P, T.sum(1), T.sum(0), factor)
    return adj.u[:, None] + adj.w[None, :]


def _grad_hvp(problem, theta, P, Pdot):
    """G = dF/dP and G_dot = Hess_P F [Pdot] (autograd double backward)."""
    Pv = P.detach().requires_grad_(True)
    F = problem.loss(theta.detach(), Pv)
    (G,) = torch.autograd.grad(F, Pv, create_graph=True)
    (Gd,) = torch.autograd.grad(G, Pv, grad_outputs=Pdot, allow_unused=True)
    if Gd is None:
        Gd = torch.zeros_like(P)
    return G.detach(), Gd.detach()


def hypergrad_derivative(problem, theta, P, eps, hlog, deps=0.0, J=None, factor=None):
    """Exact derivative of grad_theta Phi along a path of exact entropic plans through P with
    log-plan velocity hlog = d log(pi)/dt and entropy velocity deps = d eps/dt (C fixed).
    Uses grad_C Phi = -(1/eps) pi * R, R = (I - Pi_pi) G, and
    dR/dt = G_dot - Pi(G_dot + R * hlog); see supplement, Section SM11."""
    G, Gd = _grad_hvp(problem, theta, P, P * hlog)
    R = G - _projection(P, G, factor)
    Rdot = Gd - _projection(P, Gd + R * hlog, factor)
    dT = (deps / eps ** 2) * P * R - (1.0 / eps) * P * (hlog * R + Rdot)
    if J is None:
        # one vector-Jacobian product; never form the dense (n*m x p) Jacobian on this path
        from .hypergrad import _vjp_cost
        return _vjp_cost(problem, theta, dT)
    return J.T @ dT.reshape(-1)


def marginal_path_velocity(P, a, eps, factor=None):
    """h = (f_dot (+) g_dot)/eps for the path a_s = a + s (P1 - a), b fixed, at s = 1 (P = pi_1):
    K [f_dot; g_dot] = eps [P1 - a; 0]."""
    da = P.sum(1) - a
    adj = _solve(P, eps * da, torch.zeros(P.shape[1], dtype=P.dtype, device=P.device), factor)
    return (adj.u[:, None] + adj.w[None, :]) / eps


def b_ot_first_order(problem, theta, P, eps, J=None, factor=None):
    """[EMPIRICAL] ||d/ds grad Phi_s at s=1||: first-order estimate of ||g~ - grad Phi_eps||
    (exact up to O(||P1 - a||^2))."""
    h = marginal_path_velocity(P, problem.a, eps, factor)
    return float(torch.linalg.norm(hypergrad_derivative(problem, theta, P, eps, h, J=J, factor=factor)))


def eps_derivative_of_hypergrad(problem, theta, P, eps, C=None, J=None):
    """Exact d/deps grad_theta Phi_eps at the exact plan P of (C, eps): log-plan velocity
    h = (I - Pi) C / eps^2."""
    if C is None:
        with torch.no_grad():
            C = problem.cost(theta.detach())
    h = (C - _projection(P, C)) / eps ** 2
    return hypergrad_derivative(problem, theta, P, eps, h, deps=1.0, J=J)


def b_cont_first_order(problem, theta, P_t, eps_t, eps_bar, J=None):
    """[EMPIRICAL] (eps_t - eps_bar) * ||d/deps grad Phi at eps_t||."""
    return (eps_t - eps_bar) * float(torch.linalg.norm(
        eps_derivative_of_hypergrad(problem, theta, P_t, eps_t, J=J)))


@exact_solves_only
def b_ot_second_order(bm, theta, P_tilde, eps, mu, J=None):
    """[PROVEN, earlier zeroth-order bounds; supplement, Section SM11] Rigorous certificate
        ||g~ - grad Phi_eps|| <= ||d/ds grad Phi_s|_{s=1}||  +  (1/2) sup_s |D''(s)|,
    where the first term is computed exactly at P_tilde (first-order estimator) and
        |D''| <= (1/eps) [ (T + 3L + 2G) H^2 + (L + G) H2 ] e^{psi/2} kappa_J,
    H  = p + 2 q e^psi                         (sup ||h_s||_inf),
    F  = p + q e^psi                           (sup ||f_dot_s||_inf / eps),
    H2 = H^2 + 2 (F H + H^2) ||b||_2 e^psi / mu (sup ||dh_s/ds||_inf),
    T >= sup max |H'(pi)| pi^2 (third derivative; ce: 2L, l2: 0). Requires mu <= lambda_2(S(P~))."""
    a = bm.a
    a_t = P_tilde.sum(1)
    da = a_t - a
    p = float((da.abs() / torch.minimum(a, a_t)).max())
    q = float(da.abs().sum()) / mu if mu > 0 else float("inf")
    psi = bootstrap_psi(p, q)
    if J is None:
        J = cost_jacobian(bm.problem, theta)
    first = b_ot_first_order(bm.problem, theta, P_tilde, eps, J=J)
    out = dict(p=p, q=q, psi=psi, mu=mu, first_order=first)
    if not math.isfinite(psi):
        out["bound"] = float("inf")
        return out
    e = math.exp(psi)
    H = p + 2 * q * e
    Fb = p + q * e
    H2 = H ** 2 + 2 * (Fb * H + H ** 2) * float(torch.linalg.norm(bm.b)) * e / mu
    G_bar, L_bar = loss_constants(bm, P_tilde, psi)
    T_bar = 2 * L_bar if bm.config.loss == "ce" else 0.0
    kJ = kappa_J(J, P_tilde)
    D2 = ((T_bar + 3 * L_bar + 2 * G_bar) * H ** 2 + (L_bar + G_bar) * H2) * math.exp(psi / 2) * kJ / eps
    out.update(H=H, H2=H2, remainder=0.5 * D2, bound=first + 0.5 * D2)
    return out


# --------------------------------------------------------------------------------------------
# Plan-level continuation bound (not used by the certified methods).
# --------------------------------------------------------------------------------------------
def velocity_energy_bound(a, b):
    """sup over all eps and all cost matrices of eps * ||d/deps log pi_eps||_{L2(pi)}, i.e.
    sqrt(Lambda^2 + 4 e^-2) with Lambda = log(1 / max(min a, min b))."""
    lam = math.log(1.0 / max(float(a.min()), float(b.min())))
    return math.sqrt(lam ** 2 + 4.0 * math.exp(-2.0))


def plan_continuation_bound(a, b, eps_bar, eps_t):
    """[PROVEN] ||pi*_{eps_t} - pi*_{eps_bar}||_1 <= min(2, velocity_energy_bound * log(eps_t/eps_bar))."""
    return min(2.0, velocity_energy_bound(a, b) * math.log(eps_t / eps_bar))


def velocity_energy(P, eps):
    """||d/deps log pi||_{L2(P)} computed exactly at the exact plan P of (C, eps): one Schur solve."""
    logP = torch.log(P)
    adj = _solve(P, (logP * P).sum(1), (logP * P).sum(0))
    h = -(logP - (adj.u[:, None] + adj.w[None, :])) / eps
    return float(torch.sqrt((P * h * h).sum()))


# --------------------------------------------------------------------------------------------
# Energy-based tightening of the earlier zeroth-order bound (supplement, Section SM11).
# --------------------------------------------------------------------------------------------
def kappa_J_perp(J, P):
    """sup_{|v|=1} ||(I - Pi_P) J v||_{L2(P)}: only the non-separable part of the cost Jacobian matters
    (exact; p Schur solves and a p x p eigenvalue problem)."""
    n, m = P.shape
    p = J.shape[1]
    cols = J.reshape(n, m, p)
    proj = torch.empty_like(cols)
    for k in range(p):
        X = cols[:, :, k]
        T = X * P
        adj = _solve(P, T.sum(1), T.sum(0))
        proj[:, :, k] = adj.u[:, None] + adj.w[None, :]
    resid = cols - proj
    M = torch.einsum("ijk,ij,ijl->kl", cols, P, resid)          # <J_k, (I-Pi) J_l>_P
    M = 0.5 * (M + M.T)
    return float(torch.linalg.eigvalsh(M)[-1].clamp(min=0).sqrt())


def velocity_energy_marginal(P, a):
    """E_1 = ( [da;0]^T K^+ [da;0] )^(1/2) = ||d/ds log pi_s|_{s=1}||_{L2(P)} for da = P1 - a (exact, one solve)."""
    da = P.sum(1) - a
    adj = _solve(P, da, torch.zeros(P.shape[1], dtype=P.dtype, device=P.device))
    return math.sqrt(max(float(da @ adj.u), 0.0))


@exact_solves_only
def b_ot_energy(bm, theta, P_tilde, eps, mu, J=None, kperp=None, E1=None):
    """[PROVEN, earlier zeroth-order bounds; supplement, Section SM11] Uses the
    exact energy E1 and the projected
    Jacobian norm kappa_perp:
        q_E = E1/sqrt(mu);  need p + 4 q_E e^psi < psi;
        bound = eps^-1 e^{psi/2} kappa_perp [ Lbar e^{psi/2} E1 + Gbar (p + 2 e^psi q_E) ]."""
    a = bm.a
    da = P_tilde.sum(1) - a
    p = float((da.abs() / torch.minimum(a, P_tilde.sum(1))).max())
    if J is None:
        J = cost_jacobian(bm.problem, theta)
    if E1 is None:
        E1 = velocity_energy_marginal(P_tilde, a)
    if kperp is None:
        kperp = kappa_J_perp(J, P_tilde)
    qE = E1 / math.sqrt(mu) if mu > 0 else float("inf")
    psi = bootstrap_psi(p, qE)
    out = dict(p=p, qE=qE, psi=psi, mu=mu, E1=E1, kappa_perp=kperp)
    if not math.isfinite(psi):
        out["bound"] = float("inf")
        return out
    G_bar, L_bar = loss_constants(bm, P_tilde, psi)
    e = math.exp(psi)
    out.update(G_bar=G_bar, L_bar=L_bar,
               bound=math.exp(psi / 2) * kperp / eps * (L_bar * math.exp(psi / 2) * E1 + G_bar * (p + 2 * e * qE)))
    return out


# --------------------------------------------------------------------------------------------
# Hypergradient continuation bound (not used by the certified methods).
# --------------------------------------------------------------------------------------------
def kappa_inf(J):
    """max_ij ||J_ij||_2 : sup_{|v|=1} ||J v||_inf (rows of the (n*m x p) cost Jacobian)."""
    return float(torch.linalg.norm(J, dim=1).max())


def b_cont_uniform(bm, C, J, eps_bar, eps_t):
    """[PROVEN, continuation bound not used by the certified methods] For the
    L2 loss F1 = (n/2)||pi - pi_gt||_F^2 (bounded gradient,
    Hessian n I on the plan), for all costs C and 0 < eps_bar < eps_t:
        ||grad Phi_{eps_t} - grad Phi_{eps_bar}|| <= kappa_inf * gamma * Theta * (1/eps_bar - 1/eps_t),
        gamma = n * max(a_max, b_max),  lam = gamma,
        Theta = 1 + (lam/gamma) * L + (2 + 4 e^{Delta}/b_min) * L,  L = sqrt(Lambda^2 + 4/e^2),
        Delta = cross_ratio_spread(C, eps_bar)  (osc/eps_bar; Delta is decreasing in eps, so eps_bar is the worst case).
    Returns (bound, log_bound) (bound may overflow: the constant is exponential in Delta)."""
    if bm.config.loss != "l2":
        raise ValueError("this continuation bound requires a uniformly bounded loss gradient (implemented for 'l2')")
    n = bm.config.n
    a_max = max(float(bm.a.max()), float(bm.b.max()))
    gamma = n * a_max
    Lp = velocity_energy_bound(bm.a, bm.b)
    Delta = cross_ratio_spread(C, eps_bar)
    b_min = float(bm.b.min())
    log_theta_big = Delta + math.log(4.0 / b_min)
    theta_small = 1.0 + Lp
    # Theta = 1 + Lp + (2 + 4 e^Delta / b_min) Lp
    log_theta = math.log(theta_small + 2 * Lp + Lp * math.exp(min(log_theta_big, 700)))
    logb = math.log(kappa_inf(J)) + math.log(gamma) + log_theta + math.log(1.0 / eps_bar - 1.0 / eps_t)
    return (math.exp(logb) if logb < 700 else float("inf")), logb
