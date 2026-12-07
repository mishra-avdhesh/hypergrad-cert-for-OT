"""Hypergradient error certification for bilevel entropic optimal transport.

The implementation uses double-precision tensors by default. A transport plan is
represented in Gibbs form as ``exp((f_i + g_j - C_ij) / eps)``.
"""
import torch

torch.set_default_dtype(torch.float64)

DTYPE = torch.float64
