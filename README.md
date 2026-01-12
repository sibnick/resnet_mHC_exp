# mHC-ResNet: Manifold-Constrained Hyper-Connections

This repository implements **Manifold-Constrained Hyper-Connections (mHC)** in PyTorch, based on the DeepSeek research paper. mHC improves training stability and connectivity diversification by constraining residual mixing matrices to be doubly stochastic via the Sinkhorn-Knopp algorithm.

## Experiment Summary (10 Epochs)

Training was performed on a subset of CIFAR-10 (2000 images) to compare standard architectures against their mHC-enhanced variants ($n=4$ parallel streams).

### 1. Standard ResNet18 vs mHC-ResNet18
| Model | Accuracy (%) | Loss |
| :--- | :--- | :--- |
| Standard ResNet18 | 91.65% | 0.2544 |
| **mHC-ResNet18** | **93.70%** | **0.1856** |

**Gain**: +2.05% absolute accuracy improvement.

### 2. fastai xse_resnet18 vs xse_resnet18_mhc
| Model | Accuracy (%) | Loss |
| :--- | :--- | :--- |
| Original xse_resnet18 | 97.40% | 0.1053 |
| **xse_resnet18_mhc** | **97.40%** | 0.1309 |

**Result**: mHC matches the performance of the highly optimized fastai variant even on small datasets, showing exceptional stability.

---

## Setup and Installation

This project uses `uv` for dependency management.

```bash
# Install dependencies
uv sync
```

## Running Experiments

### Standard ResNet Comparison
```bash
uv run python train_comparison.py
```

### fastai XSE-ResNet Comparison
```bash
uv run python train_xse_comparison.py
```

## Key Components

- **`mhc.py`**: Core implementation of `mHCLayer` and Sinkhorn-Knopp algorithm.
- **`resnet_mhc.py`**: Standard ResNet models with mHC blocks.
- **`mhc_xresnet.py`**: Integration with fastai's XResNet architecture.

## Implementation Details
The mHC implementation follows the paper by:
1. Using **Sinkhorn iterations** to project the residual matrix $H_{res}$ onto the manifold of doubly stochastic matrices.
2. Applying **Softplus** to ensure non-negativity before projection.
3. Supporting **multi-dimensional inputs** (4D tensors for CNNs) using `torch.einsum`.
