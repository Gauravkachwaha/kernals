# CPU GEMM

Three C++17 implementations of square float32 matrix multiplication (`C = A × B`):

- **Naive:** sequential row, column, and reduction loops.
- **Tiled:** processes 32 × 32 blocks to reuse matrix values in cache. Edge blocks use shorter loop bounds, so dimensions need not be multiples of 32.
- **Threaded tiled:** uses `std::thread` to assign disjoint output row ranges to workers; each worker uses the same tiled loops.

The program checks tiled and threaded results against the naive result (maximum absolute error at most `1e-4`), including a 259 × 259 edge-size check. It benchmarks 256, 512, and 1024 matrices. Reported speedup is relative to naive GEMM for the same size; GFLOPS counts two operations per multiply-accumulate. Times are the median of three runs. Matrix allocation and zero-filling are outside the timed region; thread creation and joining are included for the threaded implementation.

## Compile and run

From the repository root with GCC or MinGW-w64:

```sh
g++ -std=c++17 -O3 -pthread CPU_GEMM/gemm.cpp -o gemm
./gemm
```

On Windows PowerShell, the equivalent is:

```powershell
g++ -std=c++17 -O3 -pthread CPU_GEMM/gemm.cpp -o gemm.exe
./gemm.exe
```

## Hardware and measured results

Measured on an AMD Ryzen 5 6600H with Radeon Graphics (6 cores, 12 logical processors), Windows 11 build 26300, using MSYS2 UCRT64 GCC 16.1.0. The benchmark used `-O3`; it ran with 1, 2, 4, and 8 worker threads. Times below are milliseconds; speedup is relative to naive, and throughput is GFLOPS. Values are from the median of three timed calls; allocation and zero-filling were excluded.

| N | Implementation | Threads | Time (ms) | Speedup | GFLOPS |
|---:|---|---:|---:|---:|---:|
| 256 | Naive | 1 | 16.6294 | 1.00 | 2.0178 |
| 256 | Tiled | 1 | 1.9605 | 8.48 | 17.1152 |
| 256 | Threaded tiled | 1 | 2.1352 | 7.79 | 15.7149 |
| 256 | Threaded tiled | 2 | 1.2099 | 13.74 | 27.7332 |
| 256 | Threaded tiled | 4 | 0.7672 | 21.68 | 43.7362 |
| 256 | Threaded tiled | 8 | 0.8815 | 18.86 | 38.0652 |
| 512 | Naive | 1 | 308.1990 | 1.00 | 0.8710 |
| 512 | Tiled | 1 | 16.1101 | 19.13 | 16.6626 |
| 512 | Threaded tiled | 1 | 17.2288 | 17.89 | 15.5806 |
| 512 | Threaded tiled | 2 | 8.5353 | 36.11 | 31.4500 |
| 512 | Threaded tiled | 4 | 5.4685 | 56.36 | 49.0876 |
| 512 | Threaded tiled | 8 | 4.0832 | 75.48 | 65.7414 |
| 1024 | Naive | 1 | 6533.4600 | 1.00 | 0.3287 |
| 1024 | Tiled | 1 | 158.6590 | 41.18 | 13.5352 |
| 1024 | Threaded tiled | 1 | 155.2310 | 42.09 | 13.8341 |
| 1024 | Threaded tiled | 2 | 85.3148 | 76.58 | 25.1713 |
| 1024 | Threaded tiled | 4 | 49.8771 | 130.99 | 43.0555 |
| 1024 | Threaded tiled | 8 | 38.4769 | 169.80 | 55.8123 |
