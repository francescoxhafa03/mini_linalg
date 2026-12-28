"""
benchmark.py  -  Parts 1 and 2 of the assignment
================================================
1. Check that the NumPy and CuPy versions give the same results.
2. For several sizes N and for float32 and float64, measure:
     T_CPU      : NumPy time
     T_GPU      : CuPy time, data already on the GPU (computation only)
     T_GPU_full : CuPy time of the complete workflow
                  (copy a and b to the GPU + compute + copy the result back)
   and compute the speedups S = T_CPU / T_GPU and S_full = T_CPU / T_GPU_full.
3. Draw the figures (saved in the folder results/).

Run with:  python benchmark.py
"""
import os
import time

import numpy as np
import cupy as cp
import matplotlib.pyplot as plt

from metrics import (numpy_mean_abs, numpy_max_abs, numpy_rel_euclid,
                     cupy_mean_abs, cupy_max_abs, cupy_rel_euclid)

# Each metric with its NumPy version and its CuPy version
METRICS = {
    "E_mean": (numpy_mean_abs, cupy_mean_abs),
    "E_max": (numpy_max_abs, cupy_max_abs),
    "E_rel": (numpy_rel_euclid, cupy_rel_euclid),
}

SIZES = [10**3, 10**4, 10**5, 10**6, 10**7, 10**8]   # array sizes N
DTYPES = [np.float32, np.float64]                     # precisions
REPEATS = 10                                          # measured runs


def generate_data(n, dtype):
    # Generate identical CPU/GPU inputs with a fixed seed.
    rng = np.random.default_rng(42)
    a = rng.random(n, dtype=dtype)
    b = rng.random(n, dtype=dtype)
    return a, b


def measure(func, *args, gpu=False):
    # Same procedure as in class:
    # 1. Warm-up: exclude first-call setup and compilation.
    func(*args)
    if gpu:
        cp.cuda.get_current_stream().synchronize()

    # 2. Repeat the measurement several times.
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        func(*args)
        if gpu:
            # Wait for the GPU to finish before stopping the timer.
            cp.cuda.get_current_stream().synchronize()
        times.append(time.perf_counter() - start)

    # 3. Use the median (robust against occasional slow runs).
    return np.median(times)


def gpu_full_workflow(cupy_func, a, b):
    # Complete GPU workflow, starting from the NumPy arrays on the CPU:
    a_gpu = cp.asarray(a)               # 1. copy a: CPU -> GPU
    b_gpu = cp.asarray(b)               #    copy b: CPU -> GPU
    result = cupy_func(a_gpu, b_gpu)    # 2. compute on the GPU
    return cp.asnumpy(result)           # 3. copy the result: GPU -> CPU


# ---------------------------------------------------------------------------
# 1. Verification
# ---------------------------------------------------------------------------
print("1. VERIFICATION (N = 1,000,000)")
for dtype in DTYPES:
    a, b = generate_data(10**6, dtype)
    a_gpu = cp.asarray(a)
    b_gpu = cp.asarray(b)
    for name, (numpy_func, cupy_func) in METRICS.items():
        value_cpu = float(numpy_func(a, b))
        value_gpu = float(cupy_func(a_gpu, b_gpu))   # float() brings it to the CPU
        # Check relative error; reductions may round differently.
        rel_error = abs(value_cpu - value_gpu) / abs(value_cpu)
        print(f"  {dtype.__name__}  {name}:  NumPy = {value_cpu:.8f}  "
              f"CuPy = {value_gpu:.8f}  relative error = {rel_error:.1e}")


# ---------------------------------------------------------------------------
# 2. Benchmark
# ---------------------------------------------------------------------------
print("\n2. BENCHMARK (median times in seconds)")
print("  dtype          N  metric      T_CPU      T_GPU  T_GPU_full       S  S_full")

results = []   # we keep every measurement to draw the figures

for dtype in DTYPES:
    for n in SIZES:
        a, b = generate_data(n, dtype)
        # Copy the data to the GPU BEFORE measuring the computation-only time
        a_gpu = cp.asarray(a)
        b_gpu = cp.asarray(b)

        for name, (numpy_func, cupy_func) in METRICS.items():
            t_cpu = measure(numpy_func, a, b)
            t_gpu = measure(cupy_func, a_gpu, b_gpu, gpu=True)
            # Include both data transfers in the full workflow.
            t_full = measure(gpu_full_workflow, cupy_func, a, b, gpu=True)

            # S > 1 means the GPU is faster than the CPU.
            s = t_cpu / t_gpu
            s_full = t_cpu / t_full
            results.append((dtype.__name__, n, name, t_cpu, t_gpu, t_full, s, s_full))
            print(f"  {dtype.__name__}  {n:>10}  {name:6s}  {t_cpu:9.2e}  {t_gpu:9.2e}"
                  f"  {t_full:10.2e}  {s:6.2f}  {s_full:6.2f}")


# ---------------------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------------------
os.makedirs("results", exist_ok=True)


def column(dtype, metric, index):
    # Values of one column of 'results' for one data type and one metric
    return [r[index] for r in results if r[0] == dtype and r[2] == metric]


# Execution times: one figure per data type, one panel per metric
for dtype in ["float32", "float64"]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric in zip(axes, METRICS):
        # Use log scales because N and execution times span several orders.
        ax.loglog(SIZES, column(dtype, metric, 3), "o-", label="CPU (NumPy)")
        ax.loglog(SIZES, column(dtype, metric, 4), "o-", label="GPU, computation only")
        ax.loglog(SIZES, column(dtype, metric, 5), "o-", label="GPU, with transfers")
        ax.set_title(f"{metric} ({dtype})")
        ax.set_xlabel("N")
        ax.set_ylabel("time [s]")
        ax.grid(True)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"results/times_{dtype}.png", dpi=150)

# Speedups: one panel per metric, both data types
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, METRICS):
    for dtype in ["float32", "float64"]:
        ax.loglog(SIZES, column(dtype, metric, 6), "o-", label=f"{dtype}, computation only")
        ax.loglog(SIZES, column(dtype, metric, 7), "s--", label=f"{dtype}, with transfers")
    ax.axhline(1, color="black")   # S = 1: CPU and GPU equally fast
    ax.set_title(f"Speedup {metric}")
    ax.set_xlabel("N")
    ax.set_ylabel("S = T_CPU / T_GPU")
    ax.grid(True)
axes[0].legend()
fig.tight_layout()
fig.savefig("results/speedups.png", dpi=150)
print("\nFigures saved in the folder results/")
