import torch
import torchvision.models as models
from resnet_mhc import resnet18_mhc

def compare_models():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Input: Batch of 2 images, 3 channels, 224x224
    x = torch.randn(2, 3, 224, 224).to(device)
    
    # 1. Standard ResNet18
    model_std = models.resnet18().to(device)
    model_std.eval()
    
    with torch.no_grad():
        out_std = model_std(x)
        print(f"Standard ResNet18 output shape: {out_std.shape}")
        print(f"Standard ResNet18 output norm: {out_std.norm().item():.4f}")

    # 2. mHC ResNet18 (n=4 parallel streams)
    n = 4
    model_mhc = resnet18_mhc(n=n).to(device)
    model_mhc.eval()
    
    with torch.no_grad():
        out_mhc = model_mhc(x)
        print(f"mHC-ResNet18 (n={n}) output shape: {out_mhc.shape}")
        print(f"mHC-ResNet18 (n={n}) output norm: {out_mhc.norm().item():.4f}")

    # 3. Stability check: Forward pass gradient flow (dummy backward)
    print("\nGradient flow check (1 iteration):")
    model_mhc.train()
    # Use a larger batch and more iterations? No, just checking if grad exists.
    out_mhc = model_mhc(x)
    loss = out_mhc.pow(2).mean() # Non-sum loss for better scaling
    loss.backward()
    
    # Check if a specific H_res_raw has gradients
    for name, param in model_mhc.named_parameters():
        if "H_res_raw" in name or "H_pre_raw" in name:
            if param.grad is not None:
                grad_norm = param.grad.abs().mean().item()
                if grad_norm > 0:
                    print(f"Gradient for {name} found: {grad_norm:.10f}")
                else:
                    print(f"Gradient for {name} is ZERO: {grad_norm}")
            else:
                print(f"Gradient for {name} is NONE")

if __name__ == "__main__":
    compare_models()
