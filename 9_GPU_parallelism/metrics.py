"""
metrics.py
==========
The three metrics of the assignment, implemented twice:
  - with NumPy  (runs on the CPU)
  - with CuPy   (runs on the GPU)

CuPy has the same syntax as NumPy (np.abs -> cp.abs, np.sum -> cp.sum...),
so both versions are identical except for the library. This way the CPU and
the GPU perform exactly the same operations (fair comparison).

All three metrics are made of:
  - element-wise operations: a - b, abs, **2 (each element is independent,
    N values in -> N values out; these operations can run in parallel)
  - a reduction: mean, max or sum  (N values in -> 1 value out; the threads
    have to cooperate to combine their partial results)
"""
import numpy as np
import cupy as cp


# ---------------------------------------------------------------------------
# NumPy (CPU) versions
# ---------------------------------------------------------------------------
def numpy_mean_abs(a, b):
    # E_mean = (1/N) * sum |a_i - b_i|
    # a - b and np.abs are element-wise; np.mean is a reduction
    return np.mean(np.abs(a - b))


def numpy_max_abs(a, b):
    # E_max = max |a_i - b_i|
    # a - b and np.abs are element-wise; np.max is a reduction
    return np.max(np.abs(a - b))


def numpy_rel_euclid(a, b):
    # E_rel = sqrt(sum (a_i - b_i)^2) / sqrt(sum a_i^2)
    # (a - b)**2 and a**2 are element-wise; the two np.sum are reductions
    return np.sqrt(np.sum((a - b) ** 2)) / np.sqrt(np.sum(a ** 2))


# ---------------------------------------------------------------------------
# CuPy (GPU) versions: same code, but with cp instead of np.
# a and b must be CuPy arrays (already in GPU memory).
# ---------------------------------------------------------------------------
def cupy_mean_abs(a, b):
    # Absolute differences followed by a mean reduction.
    return cp.mean(cp.abs(a - b))


def cupy_max_abs(a, b):
    # Absolute differences followed by a maximum reduction.
    return cp.max(cp.abs(a - b))


def cupy_rel_euclid(a, b):
    # Ratio of the Euclidean norms (two sum reductions).
    return cp.sqrt(cp.sum((a - b) ** 2)) / cp.sqrt(cp.sum(a ** 2))
