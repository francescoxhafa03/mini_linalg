"""
intermediates.py  -  Part 3 of the assignment
=============================================
Effect of intermediate arrays on the GPU (CuPy, float32).

Separate CuPy operations typically launch separate kernels and may create
temporary arrays. For example, cp.mean(cp.abs(a - b)) does:
    tmp1 = a - b         -> kernel 1, temporary array of N values
    tmp2 = cp.abs(tmp1)  -> kernel 2, temporary array of N values
    mean(tmp2)           -> kernel 3 (reduction)

We compare three versions of each metric:
  explicit : every step saved in a named variable
  combined : everything in one expression (the functions of metrics.py)
  fused    : @cp.fuse() combines supported operations to reduce kernel
             launches and temporary arrays (as shown in class)
and a fourth case, "all three metrics", where the explicit version can
compute a - b once and reuse it, while the combined version recomputes it.

Run with:  python intermediates.py
"""
import os
import time

import numpy as np
import cupy as cp
import matplotlib.pyplot as plt

from metrics import cupy_mean_abs, cupy_max_abs, cupy_rel_euclid

SIZES = [10**3, 10**4, 10**5, 10**6, 10**7, 10**8]
REPEATS = 10


# ---------------------------------------------------------------------------
# Version 1: explicit intermediate arrays
# ---------------------------------------------------------------------------
def explicit_mean_abs(a, b):
    d = a - b              # intermediate array
    abs_d = cp.abs(d)      # intermediate array
    return cp.mean(abs_d)


def explicit_max_abs(a, b):
    d = a - b
    abs_d = cp.abs(d)
    return cp.max(abs_d)


def explicit_rel_euclid(a, b):
    d = a - b              # intermediate array
    d2 = d ** 2            # intermediate array
    a2 = a ** 2            # intermediate array
    return cp.sqrt(cp.sum(d2)) / cp.sqrt(cp.sum(a2))


def explicit_all(a, b):
    # Reuse d for all three metrics and abs_d for mean and max.
    d = a - b
    abs_d = cp.abs(d)
    return (cp.mean(abs_d),
            cp.max(abs_d),
            cp.sqrt(cp.sum(d ** 2)) / cp.sqrt(cp.sum(a ** 2)))


# ---------------------------------------------------------------------------
# Version 2: combined expressions (already written in metrics.py)
# ---------------------------------------------------------------------------
def combined_all(a, b):
    # a - b is recomputed inside each of the three functions
    return cupy_mean_abs(a, b), cupy_max_abs(a, b), cupy_rel_euclid(a, b)


# ---------------------------------------------------------------------------
# Version 3: kernel fusion with @cp.fuse()
# ---------------------------------------------------------------------------
# Fuse supported operations; use a separate function for each sum.
@cp.fuse()
def fused_sum_abs(a, b):
    return cp.sum(cp.abs(a - b))


# Fusing the max reduction was unreliable in our Colab tests.
# Fuse only the absolute difference, then use cp.max separately.
@cp.fuse()
def fused_abs_diff(a, b):
    return cp.abs(a - b)


def fused_max_abs(a, b):
    return cp.max(fused_abs_diff(a, b))


@cp.fuse()
def fused_sum_sq_diff(a, b):
    return cp.sum((a - b) ** 2)


@cp.fuse()
def fused_sum_sq(a):
    return cp.sum(a ** 2)


def fused_mean_abs(a, b):
    return fused_sum_abs(a, b) / a.size     # mean = sum / N


def fused_rel_euclid(a, b):
    # Fuse the two sums separately, then divide the norms.
    return cp.sqrt(fused_sum_sq_diff(a, b)) / cp.sqrt(fused_sum_sq(a))


def fused_all(a, b):
    return fused_mean_abs(a, b), fused_max_abs(a, b), fused_rel_euclid(a, b)


# The three versions of each metric
VERSIONS = {
    "E_mean":    {"explicit": explicit_mean_abs,   "combined": cupy_mean_abs,   "fused": fused_mean_abs},
    "E_max":     {"explicit": explicit_max_abs,    "combined": cupy_max_abs,    "fused": fused_max_abs},
    "E_rel":     {"explicit": explicit_rel_euclid, "combined": cupy_rel_euclid, "fused": fused_rel_euclid},
    "all three": {"explicit": explicit_all,        "combined": combined_all,    "fused": fused_all},
}


def measure_gpu(func, a, b):
    # Same procedure as in class: warm-up, synchronise, repeat, median
    func(a, b)
    cp.cuda.get_current_stream().synchronize()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        func(a, b)
        cp.cuda.get_current_stream().synchronize()   # wait for the GPU
        times.append(time.perf_counter() - start)
    return np.median(times)


# ---------------------------------------------------------------------------
# Benchmark (data already on the GPU, float32)
# ---------------------------------------------------------------------------
print("  N          metric     version   T_GPU [s]   time / explicit")
times = {}   # times[(metric, version)] = list of times, one per size

for n in SIZES:
    # Use the same input arrays for every version.
    rng = np.random.default_rng(42)
    a = cp.asarray(rng.random(n, dtype=np.float32))   # copy to the GPU
    b = cp.asarray(rng.random(n, dtype=np.float32))

    for metric, versions in VERSIONS.items():
        for version, func in versions.items():
            t = measure_gpu(func, a, b)
            times.setdefault((metric, version), []).append(t)
            # A ratio below 1 means faster than the explicit version.
            t_explicit = times[(metric, "explicit")][-1]
            print(f"  {n:<10} {metric:10s} {version:8s}  {t:9.2e}   {t / t_explicit:5.2f}")

# Compare the numerical results of all three versions (last size).
print("\nCheck (E_mean, E_max, E_rel) for the largest N:")
for version in ["explicit", "combined", "fused"]:
    values = [float(v) for v in VERSIONS["all three"][version](a, b)]
    print(f"  {version:8s}: {values}")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
os.makedirs("results", exist_ok=True)
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, metric in zip(axes, VERSIONS):
    for version in ["explicit", "combined", "fused"]:
        ax.loglog(SIZES, times[(metric, version)], "o-", label=version)
    ax.set_title(metric)
    ax.set_xlabel("N")
    ax.set_ylabel("GPU time [s]")
    ax.grid(True)
axes[0].legend()
fig.tight_layout()
fig.savefig("results/intermediates.png", dpi=150)
print("\nFigure saved in results/intermediates.png")
