"""Full-path hypergradient certificate with sharp remainders.

The implementation provides:
  (1) a two-residual velocity K [u; w] = [P1 - a; P^T 1 - b];
  (2) sharp remainders R_sh = e^{psi/2} k/(2 eps) [(T + 4L) H E + 2 G H^2] and, for the log-likelihood,
      R_sh^F = e^{psi/2} k/eps H^2 zeta_pi. Both are <= the conservative R2, R2^F; the minimum of all four valid bounds is used.
  (3) an optional corrected hypergradient g_cor = g~ - D1 with ||g_cor - grad Phi|| <= R; the step is accepted
      when R <= kappa/(1+kappa) ||g_cor||, and ||g_cor|| + R is a stationarity bound.
The enclosed variant uses BLAS-free formation and factorization, upward-rounded scalar bounds, and a downward-rounded returned gap. Only the gap
ingredient is enclosed; E1, D1, kappa and the remainder are evaluated in ordinary floating point.
"""
import math

import numpy as np
import torch

from . import bounds
from .sensitivity import solve_direct
from .remainder_bounds import (GAP_HI_GUARD, _gap_inverse_iteration, _gap_rayleigh, _remainder_given_gap, certify_gap,
                        certify_gap_congruent, energy_bootstrap, kappa_perp_moment, normalized_gap_fast, propagated_rho)


# ------------------------------------------------------------------------------------------------------------------------------
# (1) full two-residual velocity and first-order term
# ------------------------------------------------------------------------------------------------------------------------------
def full_velocity(P, a, b, factor):
    """h = u (+) w with K(P) [u; w] = [da; db], da = P1 - a, db = P^T 1 - b. The two right-hand sides have equal sums in exact arithmetic
    (equal target masses); the floating-point mismatch is removed from db so that the dropped last Schur
    equation is implied by the others."""
    da, db = P.sum(1) - a, P.sum(0) - b
    db = db - (db.sum() - da.sum()) / db.shape[0]
    u, w, _ = factor.solve(da, db)
    return u[:, None] + w[None, :]


def first_order_term(bm, theta, P, eps, factor):
    """(h, D1, E1) for the full marginal path at the iterate."""
    h = full_velocity(P, bm.a, bm.b, factor)
    D1 = bounds.hypergrad_derivative(bm.problem, theta, P, eps, h, factor=factor)
    E1 = float(torch.sqrt((P * h ** 2).sum()))
    return h, D1, E1


# ------------------------------------------------------------------------------------------------------------------------------
# (2) sharper remainders
# ------------------------------------------------------------------------------------------------------------------------------
def remainder_sharp(bm, P, eps, E1, gamma1, m_min, kperp, e_pi):
    """min(R2, R2^F, R_sh, R_sh^F) for a certified gap gamma1; non-increasing in gamma1 and non-decreasing in E1, kperp (Lemma monotone).
    Returns (R, A, psi, parts)."""
    R_cons, A, psi = _remainder_given_gap(bm, P, eps, E1, gamma1, m_min, kperp, e_pi)
    if not math.isfinite(psi):
        return float("inf"), A, psi, {}
    Ebar = math.exp(psi / 2) * E1
    gam = gamma1 * math.exp(-2 * psi)
    Hbar = math.sqrt(2.0 / (gam * m_min)) * Ebar
    G_bar, L_bar = bounds.loss_constants(bm, P, psi)
    T_bar = 2 * L_bar if bm.config.loss == "ce" else 0.0
    R_sh = 0.5 * math.exp(psi / 2) * kperp / eps * ((T_bar + 4 * L_bar) * Hbar * Ebar + 2 * G_bar * Hbar ** 2)
    parts = dict(R_cons=R_cons, R_sh=R_sh)
    R = min(R_cons, R_sh)
    if e_pi is not None:
        R_shF = math.exp(psi / 2) * kperp / eps * Hbar ** 2 * math.exp(psi / 2) * e_pi
        parts["R_shF"] = R_shF
        R = min(R, R_shF)
    return R, A, psi, parts


def _e_pi(bm, P, factor):
    if bm.config.loss != "ce":
        return None
    lab, sig = bm.labeled, bm.sigma[bm.labeled]
    wl = torch.zeros_like(P)
    wl[lab, sig] = bm.a[lab] / bm.a[lab].sum()
    adj = solve_direct(P, -wl.sum(1), -wl.sum(0), factor=factor)
    return float(torch.sqrt((P * (adj.u[:, None] + adj.w[None, :]) ** 2).sum()))


# ------------------------------------------------------------------------------------------------------------------------------
# (B3) enclosed congruent gap test
# ------------------------------------------------------------------------------------------------------------------------------
_U = 2.0 ** -53
_XI = 2.0 ** -1074                  # smallest subnormal
DELTA_EXP = 2.0 ** -50              # Assumed relative accuracy of the plan exponential.


def _up(x):
    return math.nextafter(x, math.inf)


def _dn(x):
    return math.nextafter(x, -math.inf)


def _gamma_up(k):
    """upper bound of gamma_k = k u / (1 - k u)."""
    return _up(_up(k * _U) / _dn(1.0 - _up(k * _U)))


def _sum_up(x):
    """upper bound of the exact sum of the non-negative float array x (any summation order: |fl(sum) - sum| <= gamma_{N-1} sum)."""
    N = x.size
    s = float(np.sum(x))
    return _up(s / _dn(1.0 - _gamma_up(max(N - 1, 1))))


def _fro_up(M):
    """upper bound of the exact Frobenius norm of the float matrix M, with underflow of the squares allowed."""
    N = M.size
    sq = np.multiply(M, M)                                          # elementwise, round to nearest: x^2 <= (fl(x^2) + xi) / (1 - u)
    T = _up(float(np.sum(sq)) + _up(N * _XI))
    T = _up(T / _dn(1.0 - _gamma_up(max(N - 1, 1))))
    T = _up(T / _dn(1.0 - _U))
    return _up(math.sqrt(T))


def _cholesky_scalar(B):
    """Unblocked Cholesky B = R^T R with elementwise multiplications and reductions only (no BLAS kernels, no fused multiply-add),
    the scalar scheme analysed by Rump (2006, eq. (2.1)); returns R or None at the first non-positive or non-finite pivot."""
    m = B.shape[0]
    R = np.zeros_like(B)
    for j in range(m):
        if j:
            prod = np.multiply(R[:j, j][:, None], R[:j, j:])
            v = B[j, j:] - np.add.reduce(prod, axis=0)
        else:
            v = B[j, j:].copy()
        piv = v[0]
        if not (piv > 0.0) or not math.isfinite(piv):
            return None
        rjj = math.sqrt(piv)
        R[j, j] = rjj
        R[j, j + 1:] = np.divide(v[1:], rjj)
    return R


def _form(P):
    """Scalar-model formation of r, c, sigma, W, Q from the float plan P (elementwise operations and reductions only; any summation order is
    covered by the bounds). W is accumulated over row chunks: W_jl = sum_i fl(fl(P_ij / r_i) P_il)."""
    Pn = P.detach().cpu().numpy().astype(np.float64)
    n, m = Pn.shape
    r = np.add.reduce(Pn, axis=1)
    c = np.add.reduce(Pn, axis=0)
    sig = float(np.add.reduce(c))
    Pr = np.divide(Pn, r[:, None])
    W = np.zeros((m, m))
    step = max(1, 2_000_000 // (m * m))                        # chunk of rows: bounded memory
    for i0 in range(0, n, step):
        W = np.add(W, np.add.reduce(np.multiply(Pr[i0:i0 + step, :, None], Pn[i0:i0 + step, None, :]), axis=0))
    Q = np.divide(np.multiply.outer(c, c), sig)
    return dict(Pn=Pn, n=n, m=m, c=c, W=W, Q=Q)


def _domain_ok(Pn):
    return bool(np.all(np.isfinite(Pn)) and Pn.min() >= 2.0 ** -500 and Pn.max() <= 1.0)


def enclosed_congruent_test(P, mu, formed=None):
    """True only if X_mu = S + c c^T / 1^T c - mu D_c is positive definite for the exact real entries of the float plan P, by
    Lemma SM2.7: |B - (X_mu - sI)| <= g M (scalar formation model), ||Delta B||_2 <= q/(1-q) tr B + tau_Ch (Rump 2006, Lemmas
    2.1-2.2, gradual underflow), and the shift inequality s >= g ||M||_F + q/(1-q) tr B + tau_Ch checked with upward-rounded scalars.
    Hypotheses checked here: finite P, 2^-500 <= P <= 1, 2^-400 <= mu < 1 (every formation operation stays in the normal range or is
    exact), IEEE binary64 round to nearest (Python/NumPy default, no flush-to-zero). `formed` = _form(P) may be passed to reuse the
    formation across trial values of mu. Returns (ok, info)."""
    F = _form(P) if formed is None else formed
    n, m, c, W, Q = F["n"], F["m"], F["c"], F["W"], F["Q"]
    info = dict(mu=mu)
    if not (2.0 ** -400 <= mu < 1.0) or not _domain_ok(F["Pn"]):
        info["reason"] = "domain"
        return False, info
    K = 4 * n + 2 * m + 5
    if K * _U >= 1e-3:
        info["reason"] = "size"
        return False, info
    muc = np.multiply(mu, c)
    g = _gamma_up(K)
    q = _gamma_up(m + 1)
    gc = _up(q / _dn(1.0 - q))
    idx = np.diag_indices(m)
    s = 0.0
    for _ in range(4):
        Y = np.subtract(Q, W)                                       # off-diagonal: fl(-W + Q)
        Y[idx] = np.subtract(np.subtract(np.add(np.subtract(c, W[idx]), Q[idx]), muc), s)
        B = np.triu(Y) + np.triu(Y, 1).T                            # copy the computed upper triangle (exact)
        Mh = np.add(W, Q)
        Mh[idx] = np.add(np.add(np.add(Mh[idx], c), muc), s)
        M_fro = _up(_fro_up(Mh) / _dn(1.0 - g))                     # M <= M^ / (1 - gamma_K) entrywise (all terms non-negative)
        trB = _sum_up(np.abs(np.diag(B)))
        dmax = _up(math.sqrt(max(_up(float(np.max(np.abs(np.diag(B)))) / _dn(1.0 - q)), 0.0)))
        tau = _up(_up(3 * m) * _up(_up(2 * m) + dmax) * _XI)
        need = _up(_up(_up(g * M_fro) + _up(gc * trB)) + tau)
        if s >= need:
            break
        s = _up(2.0 * need)
    else:
        info["reason"] = "shift"
        return False, info
    info.update(shift=s, need=need)
    R = _cholesky_scalar(B)
    info["reason"] = "ok" if R is not None else "cholesky"
    return R is not None, info


def eta_up(f, g, C, eps):
    """Upper bound on max_ij |log P^_ij - (f_i + g_j - C_ij)/eps| for P^ = exp(fl((fl(f_i + g_j) - C_ij)/eps)) computed in binary64:
    gamma_3 S/eps for the argument plus -log(1 - DELTA_EXP) <= DELTA_EXP/(1 - DELTA_EXP) for the exponential (library ASSUMPTION)."""
    S = _up(_up(float(f.abs().max()) + float(g.abs().max())) + float(C.abs().max()))
    arg = _up(_gamma_up(3) * _up(S / eps))
    return _up(arg + _up(DELTA_EXP / _dn(1.0 - DELTA_EXP)))


def certify_gap_enclosed(P, lam_hat, eta, trials=3, factor0=0.97):
    """Lower bound on gamma of the EXACT Gibbs plan of the stored potentials: (1 - 2 eta) mu / 2 rounded down (e^{-2 eta} >= 1 - 2 eta,
    Lemma 5.4) for the first trial mu = 0.97 lam_hat 2^-k that passes enclosed_congruent_test; 0.0 if none passes."""
    mu = factor0 * lam_hat
    last = {}
    formed = _form(P)
    for _ in range(trials):
        ok, last = enclosed_congruent_test(P, mu, formed)
        if ok:
            return max(0.0, _dn(_dn(_dn(1.0 - _up(2.0 * eta)) * mu) * 0.5)), last
        mu *= 0.5
    return 0.0, last


# ------------------------------------------------------------------------------------------------------------------------------
# Refined acceptance test.
# ------------------------------------------------------------------------------------------------------------------------------
@bounds.exact_solves_only
def compute_refined_certificate(bm, theta, hg, f, g, C, eps, kappa, factor, state, gap="congruent", corrected=False):
    """Returns (lhs, R, thresh, info, g_cor); the step is certified iff lhs + R <= thresh.
      corrected=False: lhs = ||D1||, thresh = kappa/(1+kappa) ||g~||       (Corollary 5.13 with the full path and sharp R)
      corrected=True : lhs = 0,      thresh = kappa/(1+kappa) ||g~ - D1||  (Corollary 5.14)
    gap: "congruent" = the cert_remNg path (Rayleigh pre-test, propagation across outer steps, congruent Cholesky, fallback);
         "enclosed"  = enclosed congruent test at the tested iterate only (no propagation, no fallback).
    info['stat_bound'] = ||g~ - D1|| + R whenever R is finite (a bound on ||grad Phi||, Corollary 5.14).
    Requires hg from a DIRECT adjoint solve (exact-adjoint assumption); all solves inside run direct (bounds.exact_solves_only)."""
    if hg.adjoint is None or hg.adjoint.factor is None:
        raise ValueError("the refined certificate requires a hypergradient computed with adjoint='direct'")
    P = hg.P
    _, D1, E1 = first_order_term(bm, theta, P, eps, factor)
    est = float(torch.linalg.norm(D1))
    g_cor = hg.grad - D1
    gc_norm = float(torch.linalg.norm(g_cor))
    gnorm = float(torch.linalg.norm(hg.grad))
    thresh = kappa / (1 + kappa) * (gc_norm if corrected else gnorm)
    lhs = 0.0 if corrected else est
    info = dict(est=est, E1=E1, gcor_norm=gc_norm, path="full", corrected=corrected)
    if not all(map(math.isfinite, (est, gc_norm))):
        info.update(skipped="nonfinite")
        return lhs, float("inf"), thresh, info, g_cor
    if lhs > thresh:
        info.update(skipped="first-order term too large")
        return lhs, float("inf"), thresh, info, g_cor
    r, c = P.sum(1), P.sum(0)
    m_min = float(torch.min(torch.cat([torch.minimum(bm.a, r), torch.minimum(bm.b, c)])))
    m = P.shape[1]
    if gap == "congruent" and "w" in state and state["w"].shape[0] == m:
        w = state["w"]
        lam_hi = _gap_rayleigh(factor, c, w)
    else:
        w, lam_hi = _gap_inverse_iteration(factor, c, torch.linspace(-1.0, 1.0, m, dtype=P.dtype, device=P.device))
    g_hi = GAP_HI_GUARD * lam_hi
    A_hi, _ = energy_bootstrap(E1, g_hi, m_min)
    if not 1.5 * A_hi < 1.0:
        info.update(A=A_hi, gamma_hi=g_hi, skipped="bootstrap impossible")
        return lhs, float("inf"), thresh, info, g_cor
    kperp = kappa_perp_moment(bm, theta, P)
    e_pi = _e_pi(bm, P, factor)
    R_hi, _, _, _ = remainder_sharp(bm, P, eps, E1, g_hi, m_min, kperp, e_pi)
    info.update(gamma_hi=g_hi, kappa_perp=kperp)
    if lhs + R_hi > thresh:
        info.update(skipped="bound cannot pass", R_hi=R_hi, stat_bound_hi=gc_norm + R_hi)
        return lhs, float("inf"), thresh, info, g_cor
    if gap == "enclosed":
        eta = eta_up(f, g, C, eps)
        g1, vinfo = certify_gap_enclosed(P, lam_hi, eta)
        info.update(gap_route="enclosed", eta=eta, enclosed_reason=vinfo.get("reason"), enclosed_shift=vinfo.get("shift"))
    else:
        from .remainder_bounds import plan_rounding_eta
        eta = plan_rounding_eta(f, g, C, eps)
        logP = torch.log(P)
        rho_used = propagated_rho(logP, state, eta)
        if math.isfinite(rho_used) and state.get("g1", 0) > 0:
            g_lo = math.exp(-2.0 * rho_used) * state["g1"]
            R_lo, A, psi, parts = remainder_sharp(bm, P, eps, E1, g_lo, m_min, kperp, e_pi)
            if lhs + R_lo <= thresh:
                info.update(gamma_cert=g_lo, gamma_propagated=True, gap_route="propagated", A=A, psi=psi, R2=R_lo,
                            stat_bound=gc_norm + R_lo, **parts)
                return lhs, R_lo, thresh, info, g_cor
        w, lam_hat = _gap_inverse_iteration(factor, c, w)
        g1 = certify_gap_congruent(factor, c, lam_hat)
        route = "congruent"
        if g1 is None:
            g_est = normalized_gap_fast(P)
            g1 = certify_gap(P, g_est) if g_est > 0 else 0.0
            route = "fallback"
        if g1 > 0:
            state.update(logP=logP, g1=g1, eta=eta, w=w, lam_hat=lam_hat, finite=bool(torch.isfinite(logP).all()))
        info.update(gap_route=route)
    if g1 > 0:
        R, A, psi, parts = remainder_sharp(bm, P, eps, E1, g1, m_min, kperp, e_pi)
        info.update(gamma_cert=g1, A=A, psi=psi, R2=R, stat_bound=gc_norm + R, **parts)
    else:
        R = float("inf")
        info.update(gamma_cert=0.0)
    return lhs, R, thresh, info, g_cor
