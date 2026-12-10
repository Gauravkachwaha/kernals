# CUDA ML Kernels

A collection of from-scratch CUDA C++ kernels for machine-learning workloads, exposed through PyTorch C++ extensions and benchmarked against native operations.

[GPU kernels](#gpu-kernels) · [Installation](#installation) · [Usage](#usage) · [GPU benchmarks](#gpu-benchmarks) · [CPU GEMM experiment](#cpu-gemm-experiment)

## GPU kernels

| Operation | Implementation |
|---|---|
| **Online softmax** | Numerically stable online max and sum with warp-level shuffle reductions and shared memory. |
| **Tiled GEMM** | 32 × 32 shared-memory tiles, boundary checks, and a double-buffered variant. |
| **Fused layer normalization** | Welford mean and variance reductions; fused affine transform; forward and backward passes. |
| **Scaled dot-product attention** | FlashAttention-inspired Q/K/V tiling with online softmax and causal masking. |

## Architecture

| Layer | Responsibility |
|---|---|
| Python API | User-facing operations and CPU fallback to native PyTorch. |
| Autograd wrappers | Gradient integration for supported operations. |
| C++ bindings | Input validation and extension registration. |
| CUDA kernels | Warp-level reductions, shared-memory tiling, and fused computations. |

## Installation

### Requirements

- NVIDIA GPU with compute capability 7.0 or higher
- CUDA Toolkit 11.8 or later
- PyTorch 2.0 or later

### Editable install

```bash
git clone https://github.com/svn05/cuda-ml-kernels.git
cd cuda-ml-kernels
pip install -e .
```

### Docker

```bash
docker build -t cuda-ml-kernels .
docker run --gpus all cuda-ml-kernels
```

## Usage

```python
import torch
import cuda_ml_kernels as cmk

# Softmax
x = torch.randn(32, 256, device="cuda")
softmax_out = cmk.softmax(x)

# Matrix multiplication
left = torch.randn(1024, 512, device="cuda")
right = torch.randn(512, 768, device="cuda")
product = cmk.matmul(left, right)

# Layer normalization
x = torch.randn(32, 128, device="cuda")
gamma = torch.ones(128, device="cuda")
beta = torch.zeros(128, device="cuda")
normalized = cmk.layernorm(x, gamma, beta)

# Scaled dot-product attention
q = torch.randn(4, 64, 64, device="cuda")
k = torch.randn(4, 64, 64, device="cuda")
v = torch.randn(4, 64, 64, device="cuda")
attention_out = cmk.attention(q, k, v, causal=True)
```

## Tests

Run the test suite with:

```bash
pytest tests/ -v
```

The tests compare kernel outputs with PyTorch using <code>torch.allclose(atol=1e-5)</code> and verify gradients for operations with backward passes.

## GPU benchmarks

Run the benchmark script with the default sizes or pass explicit matrix sizes:

```bash
python benchmarks/benchmark.py
python benchmarks/benchmark.py --sizes 256 512 1024 2048 4096
```

Timings use <code>torch.cuda.Event</code>. The results below were measured on an NVIDIA Tesla T4 with PyTorch 2.10 and CUDA 12.8. Ratio is reference time divided by custom-kernel time; values above 1× indicate the custom kernel is faster.

### Softmax, layer normalization, and GEMM

| Kernel | Shape | Custom (ms) | Reference (ms) | Ratio |
|---|---:|---:|---:|---:|
| Softmax | 256 × 256 | 0.031 | 0.035 | 1.11× |
| Softmax | 256 × 512 | 0.033 | 0.040 | 1.21× |
| Softmax | 256 × 4096 | 0.070 | 0.073 | 1.06× |
| LayerNorm | 256 × 256 | 0.025 | 0.033 | 1.36× |
| LayerNorm | 256 × 512 | 0.029 | 0.029 | 1.02× |
| LayerNorm | 256 × 4096 | 0.067 | 0.068 | 1.01× |
| GEMM | 256 × 256 | 0.109 | 0.150 (cuBLAS) | 1.38× |
| GEMM | 512 × 512 | 0.618 | 0.322 (cuBLAS) | 0.52× |
| GEMM | 1024 × 1024 | 3.404 | 0.474 (cuBLAS) | 0.14× |

### Attention

| Input (B × N × d) | Custom (ms) | Standard attention (ms) | Memory savings |
|---|---:|---:|---:|
| 4 × 256 × 64 | 10.272 | 0.200 | 16× |
| 4 × 512 × 64 | 40.689 | 0.204 | 64× |

The tiled attention kernel reduces memory use by avoiding the full N × N attention matrix. These measurements show the trade-off: it saves memory but takes longer than standard attention at the listed sizes.

## CPU GEMM experiment

The [CPU_GEMM](CPU_GEMM/README.md) directory contains a standalone C++17 float32 matrix-multiplication experiment, separate from the PyTorch CUDA extension. It compares a naive sequential implementation, 32 × 32 cache tiling, and row-partitioned tiled multiplication using <code>std::thread</code>. Correctness is checked against the naive result, including a 259 × 259 case to cover partial tiles.

Measured on an AMD Ryzen 5 6600H (6 cores, 12 logical processors) with MSYS2 UCRT64 GCC 16.1.0 and <code>-O3</code>. Values are the median of three runs in milliseconds. Matrix allocation and output zero-filling are excluded from timing; worker thread creation and joining are included.

| Size | Naive (ms) | Tiled (ms) | Threaded (ms, 1 / 2 / 4 / 8 workers) | 8-thread speedup | 8-thread GFLOPS |
|---:|---:|---:|---:|---:|---:|
| 256 | 16.6294 | 1.9605 | 2.1352 / 1.2099 / 0.7672 / 0.8815 | 18.86× | 38.0652 |
| 512 | 308.1990 | 16.1101 | 17.2288 / 8.5353 / 5.4685 / 4.0832 | 75.48× | 65.7414 |
| 1024 | 6533.4600 | 158.6590 | 155.2310 / 85.3148 / 49.8771 / 38.4769 | 169.80× | 55.8123 |

See [CPU_GEMM/README.md](CPU_GEMM/README.md) for compilation commands and the full results, including speedup and GFLOPS for every thread count.

## Project structure

- **benchmarks/** — GPU benchmark script
- **CPU_GEMM/** — Standalone CPU GEMM implementation and results
- **csrc/** — PyTorch bindings and CUDA kernels
- **cuda_ml_kernels/** — Python API and autograd wrappers
- **tests/** — Kernel correctness and gradient tests
- **setup.py** — CUDA extension build configuration
- **Dockerfile** — Container build and runtime setup
- **requirements.txt** — Python dependencies
