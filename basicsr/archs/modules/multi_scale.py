"""Multi-scale feature fusion modules for SwinIR_DFRBF.

This module provides FPN-style multi-scale feature extraction and fusion
to preserve information across different resolution levels during upsampling.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleUpsample(nn.Module):
    """Upsample module that returns intermediate multi-scale features.

    For 8x upsampling, produces features at 3 scales:
    - 2x: (B, C, 2H, 2W)
    - 4x: (B, C, 4H, 4W)
    - 8x: (B, C, 8H, 8W)

    Args:
        scale (int): Total upsampling factor (must be power of 2).
        num_feat (int): Number of feature channels.
        return_multi_scale (bool): If True, return intermediate features.
            Default: True.
    """

    def __init__(self, scale, num_feat, return_multi_scale=True):
        super().__init__()
        self.scale = scale
        self.num_feat = num_feat
        self.return_multi_scale = return_multi_scale
        self.num_stages = int(math.log2(scale))

        # Build upsample stages (each stage does 2x upsampling)
        self.stages = nn.ModuleList()
        for _ in range(self.num_stages):
            self.stages.append(nn.Sequential(
                nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True)
            ))

    def forward(self, x):
        if self.return_multi_scale:
            features = []
            for stage in self.stages:
                x = stage(x)
                features.append(x)
            return x, features  # Final feature and intermediate list
        else:
            for stage in self.stages:
                x = stage(x)
            return x


class MultiScaleFusion(nn.Module):
    """FPN-style multi-scale feature fusion.

    Fuses features from different resolution levels using lateral connections
    and top-down pathway, similar to Feature Pyramid Networks.

    Args:
        num_feat (int): Number of feature channels at each scale.
        num_scales (int): Number of scales to fuse. Default: 3.
    """

    def __init__(self, num_feat, num_scales=3):
        super().__init__()
        self.num_feat = num_feat
        self.num_scales = num_scales

        # Lateral connections: 1x1 conv to align channels
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(num_feat, num_feat, 1) for _ in range(num_scales)
        ])

        # Smooth convs: 3x3 conv after fusion to reduce aliasing
        self.smooth_convs = nn.ModuleList([
            nn.Conv2d(num_feat, num_feat, 3, 1, 1) for _ in range(num_scales - 1)
        ])

        # Final fusion: aggregate all scales
        self.final_fusion = nn.Sequential(
            nn.Conv2d(num_feat * num_scales, num_feat * 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
        )

    def forward(self, features):
        """Fuse multi-scale features.

        Args:
            features: List of features from low to high resolution.
                E.g., [2x_feat, 4x_feat, 8x_feat] where each is (B, C, H_i, W_i).

        Returns:
            Fused feature at the highest resolution (B, C, H_max, W_max).
        """
        assert len(features) == self.num_scales, \
            f'Expected {self.num_scales} features, got {len(features)}'

        # Apply lateral convolutions
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down pathway: fuse from coarse to fine
        for i in range(self.num_scales - 2, -1, -1):
            # Upsample higher-level feature and add to current level
            upsampled = F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[2:],
                mode='bilinear',
                align_corners=False
            )
            laterals[i] = self.smooth_convs[i](laterals[i] + upsampled)

        # Align all features to highest resolution and concatenate
        target_size = features[-1].shape[2:]
        aligned = []
        for feat in laterals:
            if feat.shape[2:] != target_size:
                feat = F.interpolate(
                    feat,
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
            aligned.append(feat)

        # Concatenate and fuse
        fused = torch.cat(aligned, dim=1)
        return self.final_fusion(fused)

    def extra_repr(self):
        return f'num_feat={self.num_feat}, num_scales={self.num_scales}'
