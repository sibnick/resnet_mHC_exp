import torch
import torch.nn as nn
import torch.nn.functional as F

def sinkhorn_knopp(W, iterations=20, eps=1e-8):
    """
    Projects a matrix onto the manifold of doubly stochastic matrices
    using the Sinkhorn-Knopp algorithm.
    """
    # Use softplus instead of exp for better stability
    W = F.softplus(W)
    
    for _ in range(iterations):
        # Row normalization
        W = W / (W.sum(dim=-1, keepdim=True) + eps)
        # Column normalization
        W = W / (W.sum(dim=-2, keepdim=True) + eps)
        
    return W

class mHCLayer(nn.Module):
    """
    mHC (Manifold-Constrained Hyper-Connections) Layer.
    Supports arbitrary dimensions (Batch, n, *Features).
    """
    def __init__(self, n, layer_fn, residual_fn=None, iterations=20):
        super().__init__()
        self.n = n
        self.layer_fn = layer_fn
        self.residual_fn = residual_fn # e.g., downsample op
        self.iterations = iterations
        
        # Mapping matrices
        self.H_res_raw = nn.Parameter(torch.randn(n, n))
        self.H_pre_raw = nn.Parameter(torch.randn(1, n))
        self.H_post_raw = nn.Parameter(torch.randn(1, n))
        
    def forward(self, x):
        """
        x: (Batch, n, *features)
        """
        batch_size = x.shape[0]
        
        # 1. Project mapping matrices
        H_res = sinkhorn_knopp(self.H_res_raw, iterations=self.iterations)
        H_pre = torch.sigmoid(self.H_pre_raw)
        H_post = torch.sigmoid(self.H_post_raw)
        
        # 2. Compute residual component
        # If we have a residual_fn (e.g. downsampling), apply it to each stream
        if self.residual_fn is not None:
            # Flatten B*n for standard NN modules
            x_reshaped = x.view(batch_size * self.n, *x.shape[2:])
            x_res = self.residual_fn(x_reshaped)
            x_res = x_res.view(batch_size, self.n, *x_res.shape[1:])
        else:
            x_res = x
            
        # Mix residual streams
        # H_res: (n, m), x_res: (B, m, C, H, W) -> (B, n, C, H, W)
        x_res_flat = x_res.view(batch_size, self.n, -1)
        residual = torch.matmul(H_res, x_res_flat)
        residual = residual.view(batch_size, self.n, *x_res.shape[2:])
        
        # 3. Compute transformed component
        # Collapse n streams into 1 for the layer function
        x_flat = x.view(batch_size, self.n, -1)
        x_collapsed = torch.matmul(H_pre, x_flat) # (B, 1, Features)
        x_collapsed = x_collapsed.view(batch_size, *x.shape[2:])
        
        # Apply layer function F (e.g. ResNet block convs)
        f_out = self.layer_fn(x_collapsed) # Returns (B, *New_Features)
        
        # Expand 1 stream back to n
        # Note: f_out might have different spatial/channel dims than x
        f_out_flat = f_out.view(batch_size, 1, -1)
        transformed = torch.matmul(H_post.transpose(0, 1), f_out_flat)
        transformed = transformed.view(batch_size, self.n, *f_out.shape[1:])
        
        # 4. Final output
        return residual + transformed

class mHCResNetBlock(nn.Module):
    """
    Wraps a standard ResNet block with mHC.
    """
    def __init__(self, n, standard_block):
        super().__init__()
        self.n = n
        # Define the transformation function F
        # In ResNet, this is the sequence of convolutions/BNs
        def f(x):
            return standard_block.conv_sequence(x)
            
        self.mhc = mHCLayer(n, f)
        self.relu = standard_block.relu # Reuse the activation

    def forward(self, x):
        # x is (B, n, C, H, W)
        out = self.mhc(x)
        out = self.relu(out)
        return out

# Helper to wrap existing layers for mHC
class mHCModule(nn.Module):
    def __init__(self, module, n, C):
        super().__init__()
        # Ensure module operates on the right dimension
        self.mhc = mHCLayer(n, C, module)
        
    def forward(self, x):
        return self.mhc(x)
