# Roofline model: matrix-vector vs matrix-matrix multiplication (NumPy)

## Files
- `roofline_ops.py` – operations (`y=Ax`, `C=AB`), FLOP/byte models, timing helper (allocation excluded from the timed region, `out=` buffers preallocated).
- `benchmark.py` – runs all sizes for float32/float64, writes `results/results.csv` and `results/machine.txt` (incl. a STREAM-like bandwidth estimate).
- `plot_results.py` – generates `results/plots/*.png` (time vs N, GFLOP/s and GB/s vs N, roofline, float32 speedup).

## Reproduce
Run the following commands from the `4_Numerical_precision_and_stability` folder.
```bash
pip install -r requirements.txt
python benchmark.py            # takes a few minutes; for a quicker run: --max-matmat 4096 --max-matvec 8192
python plot_results.py
```
The benchmark saves the numerical results in `results/results.csv` and the machine information in `results/machine.txt`. The generated figures are saved in `results/plots/`.
Needs ~3 GB of free RAM for the largest sizes (N=16384 float64 matvec, N=8192 float64 matmat).
Results in this repo were measured on an Apple M1 Pro (NumPy 2.3.2 linked to Apple Accelerate).
Execution times and performance results may vary depending on the hardware and software environment.
