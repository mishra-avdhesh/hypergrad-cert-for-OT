"""Accuracy controllers for bilevel entropic optimal transport.

Decisions use quantities computed from the current lower-level iterate. The
module provides fixed-tolerance and fixed-iteration baselines, adaptive
uncertified rules, Newton-polished solvers, and certified controllers based on
first-order terms with explicit remainders. The recommended ``cert_remN3s``
variant uses the corrected hypergradient only when its certificate is accepted.
"""
import math
import time
from dataclasses import dataclass

import torch

from . import bounds, sensitivity, remainder_bounds, refined_certificate
from .certificates import dual_value
from .hypergrad import hypergradient, unrolled_hypergradient
from .sinkhorn import sinkhorn_log


def certificate_passes(est, thresh):
    """Return whether a finite error estimate satisfies a finite threshold."""
    return math.isfinite(est) and math.isfinite(thresh) and est <= thresh


@dataclass
class CtrlConfig:
    mode: str = "cert_fo"
    eps_bar: float = 0.01
    kappa: float = 0.25
    c_heur: float = 1e-3
    tol_fixed: float = 1e-8
    first: int = 16
    growth: float = 1.6
    safety: float = 1.0
    max_iter: int = 200_000
    adjoint: str = "direct"           # "direct" or "cg" (also switches the estimator's linear solves)
    adjoint_tol: float = 1e-10
    iters: int = 50                   # fixed_iters / unrolled
    hoag_tol0: float = 1e-1
    hoag_rate: float = 0.85
    hoag_tol_min: float = 1e-8
    eps0_mult: float = 8.0            # heur_sched
    sched_rate: float = 0.8
    verify_every: int = 5             # cert_cal
    rho_safety: float = 1.5
    share_factor: bool = True         # Reuse a factorization within each certificate check.
    check_cap: int = 20_000           # cert_cal_sg: Sinkhorn iterations a verification loop may use before it is abandoned (10% of max_iter, fixed a priori)
    rho_up: float = 10.0              # cert_cal_sg: largest factor by which one verification may raise the calibration constant rho
    budget: int = 20_000              # cert_cal_bo: Sinkhorn iterations any single controlled solve may use (fixed a priori)
    backoff_max: int = 16             # cert_cal_bo: longest wait (in steps) between verification attempts after repeated failures
    newton_switch: float = 1e-3       # cert_remN: Sinkhorn row residual at which Newton polishing starts (fixed a priori)
    newton_switch_cap: int = 2000     # cert_remN: Sinkhorn iterations allowed before switching regardless of the residual
    newton_max: int = 30              # cert_remN: Newton steps per outer step
    newton_floor: float = 1e-14       # cert_remN: row residual regarded as the double-precision floor
    newton_trust: float = 2.0         # cert_remN: backtracking continues down to 1e-8 of the step that changes no log-plan entry by
                                      # more than this (the Newton direction is huge along near-null directions of K when gamma is tiny)
    cold_start: bool = False          # Start each lower-level solve from g = 0 when true.
    regot_tol: float = 1e-12          # Marginal-error tolerance passed to RegOT solvers.
    regot_max_iter: int = 1000        # regot_*: iteration cap passed to the RegOT solver
    sg_factor: float = 0.25           # Outer-step multiplier used at uncertified steps.


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def run_controlled(bm, cfg: CtrlConfig, steps, lr, theta0=None, project_homogeneous=True, diag=None,
                   diag_every=1, keep_theta=False, time_budget=None, max_steps=None, max_time=None):
    """Run controlled gradient descent on the outer objective.

    Returns ``(theta, records)`` or, when ``keep_theta`` is true,
    ``(theta, records, thetas)``. A time budget may extend the run beyond
    ``steps`` up to ``max_steps``. If ``max_time`` is supplied, the run stops
    after the first step that exceeds it and marks that record as truncated.
    """
    problem = bm.problem
    dev = bm.a.device
    # The rigorous bounds require direct linear solves. Iterative-adjoint errors
    # are not included in these certificates.
    if cfg.adjoint != "direct" and (cfg.mode == "cert_rigorous" or cfg.mode.startswith("cert_rem")):
        raise ValueError(f"mode {cfg.mode!r} certifies only with adjoint='direct'; the errors of adjoint={cfg.adjoint!r} are not bounded")
    bounds.LINEAR_SOLVER, bounds.CG_TOL = cfg.adjoint, max(cfg.adjoint_tol, 1e-12)
    theta = (bm.theta0 if theta0 is None else theta0).clone()
    g_pot, w_adj, gn_prev = None, None, None
    rho, steps_since_verify = None, 10 ** 9
    bo_wait, bo_delay = 0, 1                         # cert_cal_bo: steps left in the recovery wait, current backoff length
    gap_state = {}                                   # Gap anchor retained across outer steps.
    recs, cum = [], dict(time=0.0, sinkhorn_iters=0, kernel_passes=0, checks=0, time_sinkhorn=0.0,
                         time_cert=0.0, time_hyper=0.0, newton_steps=0, time_newton=0.0)
    thetas = [theta.clone()]
    for t in range(max_steps if (time_budget is not None and max_steps) else steps):
        _sync(dev)
        t_step = time.perf_counter()
        eps = cfg.eps_bar
        if cfg.mode == "heur_sched":
            eps = max(cfg.eps_bar, cfg.eps0_mult * cfg.eps_bar * cfg.sched_rate ** t)
        with torch.no_grad():
            C = problem.cost(theta)
        it_total, checks, t_sk, t_cert, t_hyp = 0, 0, 0.0, 0.0, 0.0
        n_newton, t_newton, newton_stop = 0, 0.0, None
        if cfg.cold_start:
            g_pot = None
        sk, hg, prev_g, prev_delta, accepted_est = None, None, None, None, None
        verified = False

        def sinkhorn_to(iters=None, tol=0.0):
            nonlocal sk, it_total, t_sk
            t0 = time.perf_counter()
            start = g_pot if sk is None else sk.g
            sk = sinkhorn_log(C, problem.a, problem.b, eps, g0=start, tol=tol,
                              max_iter=iters if iters is not None else cfg.max_iter)
            _sync(dev)
            t_sk += time.perf_counter() - t0
            it_total += sk.iters

        def hyper(factor=None):
            nonlocal hg, t_hyp
            t0 = time.perf_counter()
            hg = hypergradient(problem, theta, eps, sk.f, sk.g, adjoint=cfg.adjoint,
                               adjoint_tol=cfg.adjoint_tol, w0=w_adj, factor=factor)
            _sync(dev)
            t_hyp += time.perf_counter() - t0

        def newton_polish():
            """One damped Newton step on the dual (Hessian -K/eps, gauge w_m = 0, Schur factor of the current hypergradient) followed by
            one Sinkhorn iteration. Returns False if the backtracking line search finds no ascent step."""
            nonlocal sk, it_total, t_newton, n_newton
            t0 = time.perf_counter()
            P_ = hg.P
            p_, q_ = eps * (problem.a - P_.sum(1)), eps * (problem.b - P_.sum(0))
            q_ = q_ - (q_.sum() - p_.sum()) / q_.shape[0]
            st = sensitivity.solve_direct(P_, p_, q_, factor=hg.adjoint.factor if hg.adjoint is not None else None)
            D0 = dual_value(sk.f, sk.g, C, problem.a, problem.b, eps)
            ok = False
            if torch.isfinite(st.u).all() and torch.isfinite(st.w).all():
                dmax = max(abs(float(st.u.max() + st.w.max())), abs(float(st.u.min() + st.w.min()))) / eps   # max_ij |u_i + w_j| / eps
                s_ = 1.0                                      # full Newton step first; halve down to 1e-8 of the trust-capped step
                s_min = 1e-8 * (min(1.0, cfg.newton_trust / dmax) if dmax > 0 else 1.0)
                while s_ >= s_min:
                    gn_ = sk.g + s_ * st.w
                    Dn = dual_value(sk.f + s_ * st.u, gn_, C, problem.a, problem.b, eps)
                    if math.isfinite(Dn) and Dn >= D0 - 1e-15 * abs(D0):
                        ok = True
                        break
                    s_ *= 0.5
            if ok:
                sk = sinkhorn_log(C, problem.a, problem.b, eps, g0=gn_, tol=0.0, max_iter=1)
                it_total += 1
                n_newton += 1
            _sync(dev)
            t_newton += time.perf_counter() - t0
            return ok

        mode, share, verify_every = cfg.mode, cfg.share_factor, cfg.verify_every
        c_heur, iters, hoag_rate = cfg.c_heur, cfg.iters, cfg.hoag_rate
        if mode.startswith("heur_c"):                     # tuned-baseline aliases: heur_c1e-2 (relative-tolerance constant)
            c_heur, mode = float(mode[6:]), "heur"
        elif mode.startswith("fixed_iters") and mode[11:].isdigit():   # fixed_iters30 (number of Sinkhorn iterations)
            iters, mode = int(mode[11:]), "fixed_iters"
        elif mode.startswith("unrolled") and mode[8:].isdigit():       # unrolled30
            iters, mode = int(mode[8:]), "unrolled"
        elif mode.startswith("hoag_r"):                   # hoag_r0.95 (geometric decrease rate of the tolerance)
            hoag_rate, mode = float(mode[6:]), "hoag"
        if mode == "cert_fo_nofac":                       # ablation alias
            mode, share = "cert_fo", False
        sg = False
        if mode == "cert_cal_sg":                         # Cap-feedback safeguard.
            sg, mode = True, "cert_cal"
        if mode.startswith("cert_cal") and mode[8:].isdigit():   # cert_cal10 = verify every 10 steps
            verify_every, mode = int(mode[8:]), "cert_cal"
        bo = False
        if mode == "cert_cal_bo":                         # Budgeted calibration with exponential backoff.
            bo, mode = True, "cert_cal"
        onestep_k = None
        if mode.startswith("onestep"):                    # onestepK[_cC]: forward solve to a relative tolerance, differentiate the last K iterations
            head, _, cpart = mode.partition("_c")
            onestep_k = int(head[7:]) if head[7:].isdigit() else 1
            if cpart:
                c_heur = float(cpart)
            mode = "onestep"
        fallback = False
        safeguard = False                                 # Reduced outer step at uncertified steps.
        certified = None                                  # cert_rem / cert_rigorous: True if the accepted step satisfies the rigorous test
        c1info = {}
        J_holder = {}                                     # dense cost Jacobian, computed at most once per outer step
        rel_rule = min(max(c_heur * (gn_prev if gn_prev is not None else 1e9), 1e-8), 1e-1)
        if mode == "onestep":
            sinkhorn_to(tol=rel_rule)
            t0 = time.perf_counter()
            hg = unrolled_hypergradient(problem, theta, eps, onestep_k, g0=sk.g)
            _sync(dev)
            t_hyp += time.perf_counter() - t0
            it_total += onestep_k
            sk = type("SK", (), {"g": hg.g, "row_residual_l1": float(torch.sum(torch.abs(hg.P.sum(1) - problem.a)))})()
        elif mode in ("fixed", "heur", "heur_sched", "hoag", "fixed_iters"):
            if mode == "fixed":
                sinkhorn_to(tol=cfg.tol_fixed)
            elif mode in ("heur", "heur_sched"):
                sinkhorn_to(tol=min(max(c_heur * (gn_prev if gn_prev is not None else 1e9), 1e-8), 1e-1))
            elif mode == "hoag":
                sinkhorn_to(tol=max(cfg.hoag_tol_min, cfg.hoag_tol0 * hoag_rate ** t))
            else:
                sinkhorn_to(iters=iters)
            hyper()
        elif mode.startswith("regot_"):
            import numpy as _np
            import regot as _regot
            solver = getattr(_regot, "sinkhorn_" + mode[6:])
            t0 = time.perf_counter()
            Cn = _np.asfortranarray(C.detach().cpu().numpy())
            rr = solver(Cn, problem.a.detach().cpu().numpy(), problem.b.detach().cpu().numpy(), eps, tol=cfg.regot_tol,
                        max_iter=cfg.regot_max_iter)
            du = _np.asarray(rr.dual)
            n_ = Cn.shape[0]
            f_ = torch.as_tensor(du[:n_], dtype=C.dtype, device=C.device)
            g_ = torch.as_tensor(_np.concatenate([du[n_:], _np.zeros(Cn.shape[1] - (du.shape[0] - n_))]), dtype=C.dtype, device=C.device)
            _sync(dev)
            t_sk += time.perf_counter() - t0
            it_total += int(rr.niter)
            with torch.no_grad():
                Pr = torch.exp((f_[:, None] + g_[None, :] - C) / eps)
            sk = type("SK", (), {"f": f_, "g": g_, "row_residual_l1": float((Pr.sum(1) - problem.a).abs().sum()),
                                 "col_residual_l1": float((Pr.sum(0) - problem.b).abs().sum())})()
            hyper()
        elif mode == "newton_full":
            sinkhorn_to(iters=cfg.newton_switch_cap, tol=cfg.newton_switch)
            while True:
                hyper()
                if sk.row_residual_l1 <= cfg.newton_floor:
                    newton_stop = "floor"
                    break
                if n_newton >= cfg.newton_max:
                    newton_stop = "newton_max"
                    break
                if not newton_polish():
                    newton_stop = "line_search"
                    break
        elif mode.startswith("cert_remN"):
            sw, comp, kap, prop, gfast, gver = cfg.newton_switch, "min", "exact", False, False, False
            refined, refined_gap, use_corrected, g_cor = False, "congruent", False, None
            safe_corrected_step = False       # cert_remN3s uses g_cor only at certified steps.
            for part in mode[9:].split("_"):
                if part in ("3", "3c", "3v", "3s"):
                    refined = True
                    use_corrected = part in ("3c", "3s")
                    safe_corrected_step = part == "3s"
                    refined_gap = "enclosed" if part == "3v" else "congruent"
                elif part.startswith("sw"):
                    sw = float(part[2:])
                elif part in ("C1", "F"):
                    comp = part
                elif part == "m":
                    kap, prop = "moment", True
                elif part == "g":
                    kap, prop, gfast = "moment", True, True
                elif part == "v":
                    kap, gver = "moment", True
                elif part == "sg":
                    safeguard = True
            sinkhorn_to(iters=cfg.newton_switch_cap, tol=sw)
            fast_state = {}                              # cert_remNm: gap anchor carried across the tested iterates of this outer step
            while True:
                hyper()
                gnorm = float(torch.linalg.norm(hg.grad))
                thresh = cfg.kappa / (1 + cfg.kappa) * gnorm
                t0 = time.perf_counter()
                checks += 1
                fac = hg.adjoint.factor if hg.adjoint is not None else None
                if refined:
                    if fac is None:
                        fac = sensitivity.SchurFactor(hg.P)
                    e1, r2, thresh, c1info, g_cor = refined_certificate.compute_refined_certificate(
                        bm, theta, hg, sk.f, sk.g, C, eps, cfg.kappa, fac,
                        gap_state, gap=refined_gap, corrected=use_corrected)
                elif gver:
                    eta = remainder_bounds.plan_rounding_eta(sk.f, sk.g, C, eps)
                    e1, r2, c1info = remainder_bounds.c1_certificate_fastv(bm, theta, hg.P, eps, thresh, fac, eta)
                elif gfast:
                    eta = remainder_bounds.plan_rounding_eta(sk.f, sk.g, C, eps)
                    e1, r2, c1info = remainder_bounds.c1_certificate_fastg(bm, theta, hg.P, eps, thresh, fac, gap_state, eta)
                elif prop:
                    e1, r2, c1info = remainder_bounds.c1_certificate_fast(bm, theta, hg.P, eps, thresh, fac, fast_state)
                else:
                    e1, r2, c1info = remainder_bounds.c1_certificate(bm, theta, hg.P, eps, thresh, factor=fac, J_holder=J_holder, component=comp,
                                                              kappa=kap)
                _sync(dev)
                t_cert += time.perf_counter() - t0
                accepted_est = e1 + r2
                certified = certificate_passes(accepted_est, thresh)
                if certified:
                    newton_stop = "certified"
                    break
                if sk.row_residual_l1 <= cfg.newton_floor:
                    newton_stop = "floor"
                    break
                if n_newton >= cfg.newton_max:
                    newton_stop = "newton_max"
                    break
                if not newton_polish():
                    newton_stop = "line_search"
                    break
            # cert_remN3c steps with (and is diagnosed on) g_cor = g~ - D1 at every step. cert_remN3s does so only at certified steps, where
            # The corrected-gradient error is bounded by R; refused steps return the uncorrected hypergradient.
            if (use_corrected and g_cor is not None and bool(torch.isfinite(g_cor).all())
                    and (certified or not safe_corrected_step)):
                hg.grad_raw = hg.grad
                hg.grad = g_cor
        elif mode == "unrolled":
            t0 = time.perf_counter()
            hg = unrolled_hypergradient(problem, theta, eps, iters, g0=g_pot)
            _sync(dev)
            t_hyp += time.perf_counter() - t0
            # a lightweight record of the plan residual (bookkeeping, not method work)
            it_total = iters
            sk = type("SK", (), {"g": hg.g, "row_residual_l1": float(torch.sum(torch.abs(hg.P.sum(1) - problem.a)))})()
        elif bo and bo_wait > 0:
            # recovery wait after a failed attempt: generic relative-tolerance rule, bounded by the per-solve budget
            bo_wait -= 1
            fallback = True
            sinkhorn_to(iters=cfg.budget, tol=rel_rule)
            hyper()
        elif mode == "cert_cal" and rho is not None and steps_since_verify < verify_every and gn_prev is not None:
            target = cfg.kappa / (1 + cfg.kappa) * gn_prev / (cfg.rho_safety * rho)
            if bo:
                sinkhorn_to(iters=cfg.budget, tol=min(max(target, 1e-10), 1e-1))
                if not sk.converged:                      # target tolerance unattainable within the budget: failure event
                    fallback = True
                    bo_wait, bo_delay = bo_delay, min(2 * bo_delay, cfg.backoff_max)
            else:
                sinkhorn_to(tol=min(max(target, 1e-10), 1e-1))
            hyper()
            steps_since_verify += 1
        else:
            check_mode = "cert_fo" if mode == "cert_cal" else mode
            target = cfg.first
            cap_it = cfg.check_cap if sg else (cfg.budget if bo else cfg.max_iter)
            while True:
                sinkhorn_to(iters=max(1, target - it_total))
                hyper()
                gnorm = float(torch.linalg.norm(hg.grad))
                thresh = cfg.kappa / (1 + cfg.kappa) * gnorm
                t0 = time.perf_counter()
                checks += 1
                if check_mode in ("cert_fo", "cert_safe"):
                    est = bounds.b_ot_first_order(problem, theta, hg.P, eps, factor=hg.adjoint.factor if share else None)
                    safety = cfg.safety if check_mode == "cert_fo" else max(cfg.safety, 2.0)
                elif check_mode == "cert_secant":
                    safety = cfg.safety
                    est = float("inf")
                    if prev_g is not None:
                        delta = float(torch.linalg.norm(hg.grad - prev_g))
                        if prev_delta is not None and prev_delta > 0:
                            r = min(delta / prev_delta, 0.99)
                            est = delta * r / (1 - r) if delta > 0 else 0.0
                        prev_delta = delta
                    prev_g = hg.grad
                elif check_mode == "cert_rigorous":
                    P = hg.P
                    mu = bounds.lambda2_certify(P, bounds.lambda2_exact(P))
                    if "J" not in J_holder:
                        J_holder["J"] = remainder_bounds.cost_jacobian_fwd(problem, theta)
                    est = min(bounds.b_ot_local(bm, theta, P, eps, mu, J=J_holder["J"])["bound"],
                              bounds.b_ot_second_order(bm, theta, P, eps, mu, J=J_holder["J"])["bound"])
                    safety = 1.0
                elif check_mode == "cert_rem":
                    # Accept iff ||D1|| + R2 <= kappa/(1+kappa) ||g~||.
                    e1, r2, c1info = remainder_bounds.c1_certificate(bm, theta, hg.P, eps, thresh,
                                                              factor=hg.adjoint.factor if share else None, J_holder=J_holder)
                    est = e1 + r2
                    safety = 1.0
                else:
                    raise ValueError(mode)
                _sync(dev)
                t_cert += time.perf_counter() - t0
                if safety * est <= thresh or it_total >= cap_it:
                    accepted_est = est
                    if check_mode in ("cert_rem", "cert_rigorous"):
                        certified = certificate_passes(safety * est, thresh)
                    if sg and not (safety * est <= thresh):
                        # Safeguard rules 1 and 3: the verification loop was abandoned without acceptance. (1) rho is NOT updated from
                        # this state; (3) the step continues with the plain relative-tolerance rule and is flagged as unverified.
                        fallback = True
                        sinkhorn_to(iters=max(1, cfg.max_iter - it_total),
                                    tol=min(max(cfg.c_heur * (gn_prev if gn_prev is not None else 1e9), 1e-8), 1e-1))
                        hyper()
                        if rho is not None:
                            steps_since_verify = 0
                        break
                    if bo and not (safety * est <= thresh):
                        # budgeted attempt failed: never calibrate from it, use the generic rule for this step, back off
                        fallback = True
                        sinkhorn_to(iters=cfg.budget, tol=rel_rule)
                        hyper()
                        bo_wait, bo_delay = bo_delay, min(2 * bo_delay, cfg.backoff_max)
                        break
                    if mode == "cert_cal":
                        res = max(sk.row_residual_l1, 1e-300)
                        rho_new = est / res if math.isfinite(est) else None
                        rho_prev = rho
                        if rho_new:
                            if rho is None:
                                rho = rho_new
                            else:
                                rho = max(rho_new, 0.5 * rho)
                                if sg:                    # safeguard rule 2: bounded upward update
                                    rho = min(rho, cfg.rho_up * rho_prev)
                        steps_since_verify = 0
                        verified = True
                        if bo:
                            bo_delay = 1
                    break
                target = int(math.ceil(target * cfg.growth))
        _sync(dev)
        step_time = time.perf_counter() - t_step
        gn = float(torch.linalg.norm(hg.grad))
        cum["time"] += step_time
        cum["sinkhorn_iters"] += it_total
        cum["kernel_passes"] += 2 * it_total + 1
        cum["checks"] += checks
        cum["time_sinkhorn"] += t_sk
        cum["time_cert"] += t_cert
        cum["time_hyper"] += t_hyp
        cum["newton_steps"] += n_newton
        cum["time_newton"] += t_newton
        rec = dict(t=t, eps=eps, sinkhorn_iters=it_total, checks=checks, grad_norm=gn, loss=hg.loss,
                   row_residual=sk.row_residual_l1, est=accepted_est, step_time=step_time,
                   time_sinkhorn=t_sk, time_cert=t_cert, time_hyper=t_hyp, verified=verified, fallback=fallback, cum=dict(cum))
        if certified is not None:
            rec.update(certified=certified, **{f"c1_{k}": v for k, v in c1info.items()})
        if newton_stop is not None:
            rec.update(newton_steps=n_newton, time_newton=t_newton, newton_stop=newton_stop)
        if diag is not None and t < steps and (t % diag_every == 0):
            rec.update(diag(t, theta, hg))          # excluded from method time
        recs.append(rec)
        g_pot, gn_prev = sk.g, gn
        w_adj = hg.adjoint.w if hg.adjoint is not None else None
        step = hg.grad
        if project_homogeneous:
            step = step - (step @ theta) / (theta @ theta) * theta
        lr_t = lr * cfg.sg_factor if (safeguard and certified is False) else lr
        recs[-1]["lr_used"] = lr_t
        theta = theta - lr_t * step
        thetas.append(theta.clone())
        if time_budget is not None and t + 1 >= steps and cum["time"] > time_budget:
            break
        if max_time is not None and cum["time"] > max_time and t + 1 < steps:
            recs[-1]["truncated"] = True
            break
    return (theta, recs, thetas) if keep_theta else (theta, recs)
