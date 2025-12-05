"""Enhanced RBF coefficient generation head for SwinIR_DFRBF.

This module provides an improved coefficient generation head that replaces the
simple conv_last layer with a more sophisticated architecture featuring:
- RCAB blocks for channel attention refinement
- Progressive channel reduction (avoiding information bottleneck)
- Optional spatial attention for flow field key regions
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Channel attention module used in RCAB.

    Args:
        num_feat (int): Number of input channels.
        squeeze_factor (int): Reduction factor for the squeeze operation.
    """

    def __init__(self, num_feat, squeeze_factor=8):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attention(x)


class RCAB(nn.Module):
    """Residual Channel Attention Block.

    Args:
        num_feat (int): Number of input/output channels.
        squeeze_factor (int): Channel squeeze factor for attention.
        res_scale (float): Residual scaling factor.
    """

    def __init__(self, num_feat, squeeze_factor=8, res_scale=1.0):
        super().__init__()
        self.res_scale = res_scale
        self.rcab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat, num_feat, 3, 1, 1),
            ChannelAttention(num_feat, squeeze_factor)
        )

    def forward(self, x):
        return x + self.rcab(x) * self.res_scale


class SpatialAttention(nn.Module):
    """Spatial attention module to highlight key flow regions.

    Learns to emphasize regions with high gradients (e.g., vortices, shear layers).

    Args:
        in_ch (int): Number of input channels.
    """

    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 4, 1, 7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.conv(x)


class RBFCoefficientHead(nn.Module):
    """Enhanced RBF coefficient generation head.

    Replaces the simple conv_last(64->2) with a more sophisticated module
    featuring RCAB refinement, progressive channel reduction, and optional
    spatial attention.

    Args:
        in_feat (int): Number of input channels. Default: 64.
        num_coeffs (int): Number of output RBF coefficients. Default: 2.
        num_blocks (int): Number of RCAB blocks for feature refinement. Default: 3.
        squeeze_factor (int): Channel squeeze factor for attention. Default: 8.
        use_spatial_attn (bool): Whether to use spatial attention. Default: True.

    Shape:
        - Input: (B, in_feat, H, W)
        - Output: (B, num_coeffs, H, W)
    """

    def __init__(
        self,
        in_feat=64,
        num_coeffs=2,
        num_blocks=3,
        squeeze_factor=8,
        use_spatial_attn=True
    ):
        super().__init__()
        self.in_feat = in_feat
        self.num_coeffs = num_coeffs

        # Stage 1: Feature refinement with RCAB blocks
        self.refine_blocks = nn.ModuleList([
            RCAB(in_feat, squeeze_factor) for _ in range(num_blocks)
        ])

        # Stage 2: Progressive channel reduction
        # 64 -> 32 -> 16 -> 8 (avoids information bottleneck)
        mid_channels = [in_feat // 2, in_feat // 4, in_feat // 8]
        self.reduce_layers = nn.ModuleList()
        prev_ch = in_feat
        for ch in mid_channels:
            self.reduce_layers.append(nn.Sequential(
                nn.Conv2d(prev_ch, ch, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ch, ch, 3, 1, 1),
            ))
            prev_ch = ch

        # Stage 3: Optional spatial attention
        if use_spatial_attn:
            self.spatial_attn = SpatialAttention(mid_channels[-1])
        else:
            self.spatial_attn = None

        # Stage 4: Final coefficient output
        self.conv_out = nn.Conv2d(mid_channels[-1], num_coeffs, 3, 1, 1)

    def forward(self, x):
        # Feature refinement
        for block in self.refine_blocks:
            x = block(x)

        # Progressive channel reduction
        for layer in self.reduce_layers:
            x = layer(x)

        # Spatial attention
        if self.spatial_attn is not None:
            x = self.spatial_attn(x)

        # Generate coefficients
        return self.conv_out(x)

    def extra_repr(self):
        return f'in_feat={self.in_feat}, num_coeffs={self.num_coeffs}'
