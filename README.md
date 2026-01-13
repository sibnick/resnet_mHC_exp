# mHC-ResNet: Manifold-Constrained Hyper-Connections

This repository implements **Manifold-Constrained Hyper-Connections (mHC)** in PyTorch, based on the DeepSeek research paper. mHC improves training stability and connectivity diversification by constraining residual mixing matrices to be doubly stochastic via the Sinkhorn-Knopp algorithm.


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
