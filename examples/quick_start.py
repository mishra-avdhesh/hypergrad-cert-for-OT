"""Run a small deterministic example of the certified controller."""

import json

from hypergrad_cert_ot.benchmark import BenchmarkConfig, make_benchmark
from hypergrad_cert_ot.controllers import CtrlConfig, run_controlled


def main() -> None:
    benchmark = make_benchmark(
        BenchmarkConfig(n=30, d=3, variant="B1", loss="ce", seed=7)
    )
    controller = CtrlConfig(
        mode="cert_remN3s",
        eps_bar=0.05,
        kappa=0.25,
        first=8,
        max_iter=2_000,
        newton_max=12,
    )

    _, records = run_controlled(
        benchmark,
        controller,
        steps=5,
        lr=0.2,
    )

    summary = {
        "steps": len(records),
        "certified_steps": sum(bool(row.get("certified")) for row in records),
        "final_objective": records[-1]["loss"],
        "final_gradient_norm": records[-1]["grad_norm"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
