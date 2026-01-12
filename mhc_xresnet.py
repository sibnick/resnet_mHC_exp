import torch
import torch.nn as nn
from fastai.layers import ConvLayer, NormType, defaults, ResBlock, SEModule, AvgPool
from fastai.vision.models.xresnet import XResNet, g0, se_kwargs1
from mhc_fast import mHCLayer

class mHCResBlock(nn.Module):
    """
    mHC version of fastai's ResBlock.
    """
    def __init__(self, expansion, ni, nf, stride=1, groups=1, reduction=None, nh1=None, nh2=None, dw=False, g2=1,
                 sa=False, sym=False, norm_type=NormType.Batch, act_cls=defaults.activation, ndim=2, ks=3,
                 pool=AvgPool, pool_first=True, n=4, **kwargs):
        super().__init__()
        self.n = n
        
        # We want to wrap the transformation path F with mHC.
        # In fastai's ResBlock, the convpath is what we want to wrap.
        
        # To reuse fastai's logic for building the paths:
        # We create a temporary ResBlock to get the components.
        temp_block = ResBlock(expansion, ni, nf, stride=stride, groups=groups, reduction=reduction, 
                              nh1=nh1, nh2=nh2, dw=dw, g2=g2, sa=sa, sym=sym, 
                              norm_type=norm_type, act_cls=act_cls, ndim=ndim, ks=ks, 
                              pool=pool, pool_first=pool_first, **kwargs)
        
        self.convpath = temp_block.convpath
        self.idpath = temp_block.idpath
        self.act = temp_block.act
        
        # Now wrap convpath with mHC.
        # mHCLayer(n, layer_fn, residual_fn=None)
        # Note: idpath in fastai handles both stride and channel changes.
        self.mhc = mHCLayer(n, self.convpath, residual_fn=self.idpath)

    def forward(self, x):
        # x: (B, n, C, H, W)
        out = self.mhc(x)
        out = self.act(out)
        return out

def xresnet18_mhc(n_out=1000, n=4, **kwargs):
    # Standard xresnet18 uses expansion=1 and layers=g0 ([2, 2, 2, 2])
    base_model = XResNet(mHCResBlock, 1, [2, 2, 2, 2], n_out=n_out, n=n, **kwargs)
    return wrap_xresnet(base_model, n)

def xresnet50_mhc(n_out=1000, n=4, **kwargs):
    # Standard xresnet50 uses expansion=4 and layers=[3, 4, 6, 3]
    base_model = XResNet(mHCResBlock, 4, [3, 4, 6, 3], n_out=n_out, n=n, **kwargs)
    return wrap_xresnet(base_model, n)

def wrap_xresnet(base_model, n):
    class WrappedXResNet(nn.Module):
        def __init__(self, model, n):
            super().__init__()
            self.model = model
            self.n = n
            
            # The model is a Sequential: stem (3 layers), MaxPool, blocks...
            # We need to expand after the stem + MaxPool, but before the blocks.
            # However, XResNet's blocks are part of its sequential structure.
            
        def forward(self, x):
            # To handle expansion correctly, we need to intercept the flow.
            # XResNet is a Sequential.
            # [ConvLayer, ConvLayer, ConvLayer, MaxPool, Block1, Block2, ...]
            
            # Let's find where the blocks start.
            # Stem is 4 layers (3 convs + 1 maxpool).
            for i, layer in enumerate(self.model):
                if i < 4:
                    x = layer(x)
                    if i == 3: # After MaxPool
                        x = x.unsqueeze(1).repeat(1, self.n, 1, 1, 1).contiguous()
                elif i < len(self.model) - 4: # Blocks
                    x = layer(x)
                else: # Final layers: AdaptiveAvgPool, Flatten, Dropout, Linear
                    if i == len(self.model) - 4:
                        x = x.mean(dim=1)
                    x = layer(x)
            return x
            
    return WrappedXResNet(base_model, n)
