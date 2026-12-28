# 9 – GPU parallelism

Authors: Ivan Hidalgo Rovira, Francesco Xhafa, Irene Núñez Garachana.

This folder compares two datasets, a and b, using three metrics: the mean absolute difference, the maximum absolute difference and the relative Euclidean difference. Each metric is computed on the CPU with NumPy and on the GPU with CuPy, so that the execution times of both can be compared.

The code is split into three files. `metrics.py` contains the three metrics, written once with NumPy and once with CuPy; both versions are identical except for the library. `benchmark.py` covers parts 1 and 2 of the assignment. It first checks that NumPy and CuPy give the same results. Then, for float32 and float64 and for sizes from N = 10³ to 10⁸, it measures three times: the CPU time, the GPU time with the data already on the GPU, and the GPU time including the copies of the data between CPU and GPU. `intermediates.py` covers part 3 and compares, on the GPU and in float32, three ways of writing the metrics: with explicit intermediate arrays, with combined expressions, and with kernel fusion using `@cp.fuse()` (only the element-wise part is fused for the maximum metric).

To run the code you need Python, NumPy, Matplotlib, and CuPy with a compatible NVIDIA GPU. The easiest option is Google Colab: select a T4 GPU in *Runtime → Change runtime type*, upload the three `.py` files, and run `!python benchmark.py` followed by `!python intermediates.py`. The tables of results are printed on screen and the figures are saved in the `results/` folder. If memory runs out, remove `10**8` from the list `SIZES` at the top of the scripts.

To make the measurements fair and reliable, the input data is generated once with NumPy using a fixed seed (42) and then copied to the GPU, and this generation is never timed. Each measurement starts with some warm-up runs that are not counted. The program waits for the GPU to finish before stopping the timer, because CuPy runs asynchronously. Each measurement is repeated ten times and the median is kept. The speedup is calculated as S = T_CPU / T_GPU.

The scripts were independently rerun on a Tesla T4 in Colab with NumPy 2.4.6 and CuPy 14.0.1. Both completed successfully. The numerical results and performance trends were reproduced, although timings can vary between Colab sessions.
