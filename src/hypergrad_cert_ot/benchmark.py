"""Synthetic Mahalanobis cost-learning benchmark.

Source X: Gaussian mixture with K equally populated clusters in R^d.
Target:   Y_{sigma(i)} = s R X_i + t + xi_i,  xi_i ~ N(0, diag(noise_std^2)),  sigma a known permutation.
Masses:   a_i = cluster mass / cluster size;  b_{sigma(i)} = a_i  (balanced OT, sum a = sum b = 1).

Variants
  B1  recoverable metric: R = I, s = 1, anisotropic noise. The coupling likelihood is
      exp(-(y - x)^T Sigma^-1 (y - x) / 2), so the ideal metric is M* ∝ Sigma^-1.
  B2  misspecified: rotation R (in a random 2-plane) and scaling s. A symmetric PSD M cannot undo a
      rotation, so B2 tests robustness, not recovery (M* = None).
  B3  B1 geometry with imbalanced cluster masses.
Translation t is applied in every variant but is provably invisible: for Mahalanobis costs
C_ij = x_i^T M x_i + y_j^T M y_j - 2 x_i^T M y_j, a shift y -> y + t adds -2 x_i^T M t (a row term)
and y_j^T M y_j terms that depend only on j, both absorbed by the dual potentials. The plan is
unchanged (checked in tests).

Metric-scale identifiability: <lam C, pi> + eps H(pi) has the same minimiser as <C, pi> + (eps/lam) H(pi),
so an unnormalised M_theta could lower the *effective* entropy by growing. We therefore use
    M_theta = d * L L^T / ||L||_F^2   (tr M_theta = d),   theta = lower-triangular entries of L,
and divide C by a fixed data-dependent constant (median squared Euclidean distance), so that eps is
measured in units where median C_{M=I} = 1.

Upper-level losses (smooth for eps > 0)
  "ce": correspondence log-likelihood on a labelled subset S of sources,
        F = -(1/a(S)) sum_{i in S} a_i log(pi_{i sigma(i)} / a_i).  With |S| < n the problem is not a
        full-plan inversion but a genuine bilevel fit.
  "l2": F = (n/2) ||pi - pi_gt||_F^2.
Optional ridge * ||theta - theta0||^2.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional

import math
import numpy as np
import torch

from .hypergrad import BilevelProblem


@dataclass
class BenchmarkConfig:
    n: int = 100
    d: int = 5
    n_clusters: int = 3
    variant: str = "B1"                 # "B1", "B2", "B3"
    cluster_spread: float = 2.0         # std of cluster centres
    within_std: float = 1.0             # std of points around their centre
    noise_min: float = 0.1              # target-noise std, geometric from noise_min ...
    noise_max: float = 1.5              # ... to noise_max across dimensions (random order)
    rotation_deg: float = 30.0          # B2
    scale: float = 1.2                  # B2
    translation_norm: float = 3.0
    mass_ratio: float = 4.0             # B3: heaviest / lightest cluster mass
    loss: str = "ce"                    # "ce" or "l2"
    labeled_fraction: float = 0.5       # fraction of sources in S (loss "ce")
    ridge: float = 0.0
    seed: int = 0


@dataclass
class Benchmark:
    config: BenchmarkConfig
    problem: BilevelProblem
    X: torch.Tensor
    Y: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    sigma: torch.Tensor                 # sigma[i] = index of the target matched to source i
    labeled: torch.Tensor               # indices of S
    plan_gt: torch.Tensor               # pi_gt[i, sigma(i)] = a_i
    M_star: Optional[torch.Tensor]      # normalised ideal metric (B1, B3); None for B2
    theta0: torch.Tensor                # L = I  (M = I)
    cost_scale: float
    info: dict = field(default_factory=dict)

    # --- parameterisation -------------------------------------------------------------------
    def L_of(self, theta):
        d = self.config.d
        L = torch.zeros(d, d, dtype=theta.dtype, device=theta.device)
        idx = torch.tril_indices(d, d, device=theta.device)
        return L.index_put((idx[0], idx[1]), theta)

    def M_of(self, theta):
        L = self.L_of(theta)
        return self.config.d * (L @ L.T) / torch.sum(L * L)

    # --- evaluation metrics -----------------------------------------------------------------
    def matching_accuracy(self, P):
        return float((P.argmax(1) == self.sigma).double().mean())

    def plan_error_l1(self, P):
        return float(torch.sum(torch.abs(P - self.plan_gt)))

    def metric_recovery_error(self, theta):
        if self.M_star is None:
            return None
        M = self.M_of(theta)
        return float(torch.linalg.norm(M - self.M_star) / torch.linalg.norm(self.M_star))


def _random_rotation_2plane(d, deg, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    u, v = Q[:, 0], Q[:, 1]
    th = math.radians(deg)
    R = np.eye(d) + (math.cos(th) - 1) * (np.outer(u, u) + np.outer(v, v)) \
        + math.sin(th) * (np.outer(v, u) - np.outer(u, v))
    return R


def make_benchmark(cfg: BenchmarkConfig, device="cpu") -> Benchmark:
    if cfg.variant not in ("B1", "B2", "B3"):
        raise ValueError(cfg.variant)
    rng = np.random.default_rng(cfg.seed)
    n, d, K = cfg.n, cfg.d, cfg.n_clusters

    # source mixture, equal counts per cluster
    labels = np.arange(n) % K
    centres = cfg.cluster_spread * rng.standard_normal((K, d))
    X = centres[labels] + cfg.within_std * rng.standard_normal((n, d))

    # masses
    if cfg.variant == "B3":
        w = cfg.mass_ratio ** (np.arange(K) / max(K - 1, 1))
        w = w / w.sum()
    else:
        w = np.full(K, 1.0 / K)
    counts = np.bincount(labels, minlength=K)
    a = w[labels] / counts[labels]

    # target
    noise_std = np.geomspace(cfg.noise_min, cfg.noise_max, d)[rng.permutation(d)]
    if cfg.variant == "B2":
        R, s = _random_rotation_2plane(d, cfg.rotation_deg, rng), cfg.scale
    else:
        R, s = np.eye(d), 1.0
    t = rng.standard_normal(d)
    t = cfg.translation_norm * t / np.linalg.norm(t)
    sigma = rng.permutation(n)
    Y = np.empty((n, d))
    Y[sigma] = s * X @ R.T + t + noise_std * rng.standard_normal((n, d))
    b = np.empty(n)
    b[sigma] = a

    M_star_np = None
    if cfg.variant != "B2":
        Minv = np.diag(1.0 / noise_std ** 2)
        M_star_np = d * Minv / np.trace(Minv)
    info = {"noise_std": noise_std.tolist(), "cluster_mass": w.tolist(),
            "rotation": R.tolist(), "scale": s, "translation": t.tolist()}
    return _assemble(cfg, X, Y, a, b, sigma, M_star_np, info, device, rng)


def _assemble(cfg, X, Y, a, b, sigma, M_star_np, info, device, rng) -> Benchmark:
    """Common construction: scale-normalised Mahalanobis cost, partial labels, upper loss."""
    n, d = cfg.n, cfg.d
    dev = torch.device(device)
    Xt, Yt = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
    at, bt = torch.tensor(a, device=dev), torch.tensor(b, device=dev)
    sig = torch.tensor(sigma, device=dev)
    P_gt = torch.zeros(n, n, dtype=torch.float64, device=dev)
    P_gt[torch.arange(n, device=dev), sig] = at

    # fixed cost normalisation: median squared Euclidean distance
    D2 = torch.cdist(Xt, Yt) ** 2                   # O(n^2) memory, works for n in the thousands
    cost_scale = float(D2.flatten().median())
    M_star = None if M_star_np is None else torch.tensor(M_star_np, device=dev)

    n_lab = max(1, int(round(cfg.labeled_fraction * n)))
    labeled = torch.tensor(np.sort(rng.choice(n, size=n_lab, replace=False)), device=dev)
    a_lab = at[labeled]
    tri = torch.tril_indices(d, d, device=dev)
    theta0 = (tri[0] == tri[1]).double()          # L = I

    bench = Benchmark(config=cfg, problem=None, X=Xt, Y=Yt, a=at, b=bt, sigma=sig, labeled=labeled,
                      plan_gt=P_gt, M_star=M_star, theta0=theta0, cost_scale=cost_scale, info=info)

    def cost(theta):
        M = bench.M_of(theta)
        XM = Xt @ M
        qx = (XM * Xt).sum(1)
        qy = ((Yt @ M) * Yt).sum(1)
        return (qx[:, None] + qy[None, :] - 2.0 * XM @ Yt.T) / cost_scale

    if cfg.loss == "ce":
        def loss(theta, P):
            val = -(a_lab * torch.log(P[labeled, sig[labeled]] / a_lab)).sum() / a_lab.sum()
            return val + cfg.ridge * torch.sum((theta - theta0) ** 2)
    elif cfg.loss == "l2":
        def loss(theta, P):
            return 0.5 * n * torch.sum((P - P_gt) ** 2) + cfg.ridge * torch.sum((theta - theta0) ** 2)
    elif cfg.loss == "l2lab":
        # Squared plan error on labelled rows only, using the same partial supervision as "ce".
        def loss(theta, P):
            return 0.5 * n * torch.sum((P[labeled] - P_gt[labeled]) ** 2) + cfg.ridge * torch.sum((theta - theta0) ** 2)
    else:
        raise ValueError(cfg.loss)

    bench.problem = BilevelProblem(a=at, b=bt, cost=cost, loss=loss)
    return bench




def make_benchmark_from_features(X, Y, sigma, loss="ce", labeled_fraction=0.5, ridge=0.0, seed=0,
                                 device="cpu", name="REAL") -> Benchmark:
    """Real-feature benchmark: X[i] (source view) matches Y[sigma[i]] (target view); uniform marginals.
    Same normalisation, partial labels and losses as the synthetic benchmarks. M_star is unknown (None)."""
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    n, d = X.shape
    cfg = BenchmarkConfig(n=n, d=d, variant=name, loss=loss, labeled_fraction=labeled_fraction,
                          ridge=ridge, seed=seed)
    rng = np.random.default_rng(seed)
    a = np.full(n, 1.0 / n)
    return _assemble(cfg, X, Y, a, a.copy(), np.asarray(sigma), None, {"source": name}, device, rng)


def config_dict(cfg: BenchmarkConfig) -> dict:
    return asdict(cfg)
