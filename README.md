# Certified hypergradients for bilevel entropic optimal transport

This repository contains the reference implementation of a posteriori
hypergradient error certification for bilevel entropic optimal transport. It
includes the numerical routines, accuracy controllers, a deterministic
example, and small verification tests. The recommended controller is
`cert_remN3s`.

## Installation

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The optional `regot_*` baseline controllers require RegOT:

```bash
python -m pip install -e ".[baselines]"
```

## Quick example

```bash
python examples/quick_start.py
```

The example constructs a small synthetic bilevel entropic optimal transport
problem and runs the certified controller for five outer steps. It prints a
short numerical summary to the terminal and does not write files.

## Code structure

- `benchmark.py` defines the deterministic synthetic benchmark.
- `sinkhorn.py`, `sensitivity.py`, and `hypergrad.py` implement the lower-level
  solve and hypergradient computation.
- `remainder_bounds.py` implements the residual, gap, and remainder bounds.
- `refined_certificate.py` implements the refined and floating-point-aware gap
  certificates.
- `controllers.py` provides the certified method and comparison controllers.
- `reference.py` provides high-accuracy reference solves.

## Verification

```bash
python -m pytest
```

The mathematical certificates are exact-arithmetic results. The implementation
also checks the explicit floating-point assumptions required by the numerical
gap bound. These checks do not constitute end-to-end formal verification of
the software.

This repository reproduces the method on the included synthetic benchmark. It
does not include the data pipelines or experiment scripts used to generate all
tables and figures in the paper. It contains no precomputed results, figures,
log files, model checkpoints, or cached states.

## Authors

Avdhesh Mishra and Venkata Siddharth Dhara
