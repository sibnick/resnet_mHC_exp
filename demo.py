import torch
import torch.nn as nn
from mhc import mHCLayer

# Define a simple layer function (e.g., a tiny MLP)
class SimpleTransform(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(C, C),
            nn.ReLU(),
            nn.Linear(C, C)
        )
    def forward(self, x):
        # x is (B, 1, C)
        B, n, C = x.shape
        x = x.view(B * n, C)
        out = self.net(x)
        return out.view(B, n, C)

def test_mhc():
    B, n, C = 2, 4, 8
    x = torch.randn(B, n, C)
    
    layer_fn = SimpleTransform(C)
    mhc_layer = mHCLayer(n, C, layer_fn)
    
    # Forward pass
    out = mhc_layer(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    # Check if H_res is doubly stochastic
    from mhc import sinkhorn_knopp
    H_res = sinkhorn_knopp(mhc_layer.H_res_raw)
    
    rows_sum = H_res.sum(dim=-1)
    cols_sum = H_res.sum(dim=-2)
    
    print("\nH_res doubly stochastic check:")
    print(f"Row sums (should be 1): {rows_sum}")
    print(f"Col sums (should be 1): {cols_sum}")
    
    # Stability test: Deep stack
    print("\nStability test (100 layers):")
    x_deep = torch.randn(B, n, C)
    layers = nn.ModuleList([mHCLayer(n, C, SimpleTransform(C)) for _ in range(100)])
    
    with torch.no_grad():
        for i, layer in enumerate(layers):
            x_deep = layer(x_deep)
            if (i + 1) % 20 == 0:
                print(f"Layer {i+1} output norm: {x_deep.norm().item():.4f}")

if __name__ == "__main__":
    test_mhc()
