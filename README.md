# autograd-cpp

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/popboat1/autograd-cpp/blob/main/demos/showcase.ipynb)

![autograd-cpp](imgs/default-mammal.jpeg)

A custom C++17 / CUDA deep learning framework with Pybind11 bindings, built from scratch with a reverse-mode autograd engine, GPU-native neural network layers, optimizers, and data loaders.

> **Interactive GPU Showcase:** See [demos/showcase.ipynb](demos/showcase.ipynb) for the full executed walkthrough — core tensor & autograd syntax (`1.30e-10` finite-diff error), Spiral MLP (`100.00%` holdout), Fashion-MNIST CNN (`88.95%` holdout), Feature-Matching LSGAN footwear synthesis, 3-scale U-Net DDPM diffusion, and a warmed-up PyTorch benchmark.

## Features

- **Tensor & Autograd (`src/autograd/`)**: CPU (OpenMP) and CUDA (cuBLAS + custom kernels), strided views, NumPy-style broadcasting, reductions, and reverse-mode autodiff.
- **Layers & Losses (`src/nn/`)**: `Module`, `Sequential`, `Linear`, `MLP`, `Conv2D`, `MaxPool2D`, `AvgPool2D`, `BatchNorm2D`, `Dropout`, `Dropout2D`, `MSELoss`, `CrossEntropyLoss`, and fused `SparseCategoricalCrossEntropyLoss`.
- **Optimizers & Data (`src/optim/`, `src/data/`)**: GPU `SGD` and `Adam`, `Dataset`, `TensorDataset`, and iterable `DataLoader` with per-iterator epoch shuffling.

## Build & Test

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

```bash
python3 tests/pytorch-tests/autograd_verification.py
python3 tests/pytorch-tests/linear_verification.py
python3 tests/pytorch-tests/mlp_verification.py
python3 tests/pytorch-tests/cnn_gpu_verification.py
python3 tests/pytorch-tests/interop_verification.py
```

All 4 C++/CUDA CTest suites (`TensorGradMatrixTest`, `TensorGradGPUTest`, `NNIntegrationTest`, `GPUNNIntegrationTest`) and all 5 Python verification scripts pass cleanly.

## Fashion-MNIST Benchmark

Reproducible via `python3 benchmarks/fashion_mnist.py` — `FashionCNN` (`207,018` params) trained with a 90/10 train/val split (`9,000` train / `1,000` val), early stopping (`patience=4`, restoring best epoch `16`), and evaluated once on `2,000` unseen holdout images:

| Metric | Result (RTX 3050 / Tesla T4) |
| --- | --- |
| Best Validation Loss / Accuracy (Epoch 16) | `0.2706` / `90.00%` |
| Unseen Holdout Accuracy (2,000 images) | **`88.95%`** (`loss 0.3240`) |
| Training Throughput (RTX 3050) | `684.7 img/s` (`536,783 tok/s`) |
| Holdout Inference Latency (RTX 3050) | `1511.09 ms` (`755.5 µs/image`) |

![Training Curves](benchmarks/plots/training_curves.png)
![Weight & Gradient Diagnostics](benchmarks/plots/weight_diagnostics.png)
![Holdout Predictions](benchmarks/plots/holdout_predictions.png)

## Warmed-Up PyTorch Comparison (Tesla T4, `batch_size=256`)

Stream-synchronized steady-state latency (`10` warmup + `30` timed steps on identical `207,018`-param `FashionCNN`):

| Framework | Train `p50 / mean` | Train Throughput | Eval `p50` (`µs/img`) |
| --- | --- | --- | --- |
| `autograd-cpp (fp64)` | `301.68 / 302.40 ms` | `663,711 tok/s` | `136.49 ms` (`535.3 µs`) |
| `pytorch (fp64)` | `24.97 / 25.02 ms` | `8,020,195 tok/s` | `10.57 ms` (`41.3 µs`) |
| `pytorch (fp32)` | `4.79 / 4.79 ms` | `41,860,035 tok/s` | `1.20 ms` (`4.7 µs`) |

`autograd-cpp` uses `fp64` everywhere (`~5.2x` hardware penalty on T4 vs `fp32`) and allocates per-op buffers with raw `cudaMalloc` + shadow CPU vectors (`~12.1x` vs PyTorch `fp64`, no cuDNN or caching allocator).
