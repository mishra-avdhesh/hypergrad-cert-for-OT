"""Work counters shared by all solvers. Work is counted when it happens, never estimated later."""
from dataclasses import dataclass, field, asdict
import time


@dataclass
class Work:
    sinkhorn_iters: int = 0      # one iteration = one f-update + one g-update
    kernel_passes: int = 0       # one logsumexp (or kernel mat-vec) sweep over the n x m cost matrix
    adjoint_iters: int = 0       # CG iterations on the adjoint (Schur) system
    adjoint_matvecs: int = 0     # applications of the Schur operator (2 kernel-sized passes each)
    newton_iters: int = 0        # Newton steps of the reference solver
    dense_factorizations: int = 0
    wall_time: float = 0.0       # seconds

    def add(self, other: "Work") -> "Work":
        for k, v in asdict(other).items():
            setattr(self, k, getattr(self, k) + v)
        return self

    def as_dict(self) -> dict:
        return asdict(self)


class Timer:
    """Context manager that adds elapsed wall-clock time to a Work object."""

    def __init__(self, work: Work):
        self.work = work

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.work.wall_time += time.perf_counter() - self._t0
        return False
