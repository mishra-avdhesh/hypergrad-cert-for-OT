import math

import torch

from hypergrad_cert_ot.benchmark import BenchmarkConfig, make_benchmark
from hypergrad_cert_ot.controllers import CtrlConfig, run_controlled
from hypergrad_cert_ot.sinkhorn import sinkhorn_log


def test_sinkhorn_marginals() -> None:
    dtype = torch.float64
    cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)
    a = torch.tensor([0.4, 0.6], dtype=dtype)
    b = torch.tensor([0.7, 0.3], dtype=dtype)

    result = sinkhorn_log(cost, a, b, eps=0.2, tol=1e-12, max_iter=10_000)
    plan = result.plan(cost)

    assert torch.allclose(plan.sum(dim=1), a, atol=1e-10, rtol=0.0)
    assert torch.allclose(plan.sum(dim=0), b, atol=1e-10, rtol=0.0)


def test_certified_controller_runs() -> None:
    benchmark = make_benchmark(
        BenchmarkConfig(n=20, d=3, variant="B1", loss="ce", seed=4)
    )
    config = CtrlConfig(
        mode="cert_remN3s",
        eps_bar=0.05,
        kappa=0.25,
        first=8,
        max_iter=2_000,
        newton_max=12,
    )

    theta, records = run_controlled(benchmark, config, steps=2, lr=0.2)

    assert len(records) == 2
    assert torch.isfinite(theta).all()
    assert all(math.isfinite(row["loss"]) for row in records)
    assert all(math.isfinite(row["grad_norm"]) for row in records)
