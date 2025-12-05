"""Pyramid DFRBF decoder for multi-scale divergence-free velocity field decoding.

This module provides a multi-scale DFRBF decoder that uses different kernel
radii to capture both fine-scale vorticity structures and large-scale flow
consistency.
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dfrbf_pytorch import DFRBFDecoderPyTorch


class MultiScaleCoeffHead(nn.Module):
    """Generate multi-scale RBF coefficients for pyramid decoding.

    Produces independent coefficient sets for each decoder scale.

    Args:
        in_feat (int): Number of input channels. Default: 64.
        num_scales (int): Number of scales (coefficient sets). Default: 3.
    """

    def __init__(self, in_feat=64, num_scales=3):
        super().__init__()
        self.in_feat = in_feat
        self.num_scales = num_scales

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Conv2d(in_feat, in_feat, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Independent coefficient heads for each scale
        self.scale_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_feat, in_feat // 2, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(in_feat // 2, 2, 3, 1, 1)  # 2 channels per scale
            ) for _ in range(num_scales)
        ])

    def forward(self, x):
        """Generate multi-scale coefficients.

        Args:
            x: Input features (B, in_feat, H, W).

        Returns:
            Concatenated coefficients (B, 2*num_scales, H, W).
        """
        shared_feat = self.shared(x)
        coeffs = [head(shared_feat) for head in self.scale_heads]
        return torch.cat(coeffs, dim=1)

    def extra_repr(self):
        return f'in_feat={self.in_feat}, num_scales={self.num_scales}'


class PyramidDFRBFDecoder(nn.Module):
    """Pyramid multi-scale DFRBF decoder.

    Uses multiple DFRBF decoders with different kernel radii to capture:
    - Small radius (2): Fine-scale vorticity structures
    - Medium radius (4): Mid-scale flow patterns
    - Large radius (6): Large-scale global consistency

    Args:
        radii (list[int]): Kernel radii for each decoder. Default: [2, 4, 6].
        support_h (float | None): RBF support radius. Default: None (auto).
        kernel_type (str): RBF kernel type. Default: 'wendlandc4'.
        learnable_fusion (bool): Use learnable spatial fusion weights.
            Default: True.
    """

    def __init__(
        self,
        radii: List[int] = [2, 4, 6],
        support_h: Optional[float] = None,
        kernel_type: str = 'wendlandc4',
        learnable_fusion: bool = True
    ):
        super().__init__()
        self.radii = radii
        self.num_scales = len(radii)
        self.learnable_fusion = learnable_fusion

        # Create decoders for each scale
        self.decoders = nn.ModuleList([
            DFRBFDecoderPyTorch(
                kernel_radius=r,
                support_h=support_h,
                kernel_type=kernel_type
            ) for r in radii
        ])

        # Fusion strategy
        if learnable_fusion:
            # Learnable spatial-adaptive fusion weights
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(2 * self.num_scales, 32, 3, 1, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, self.num_scales, 3, 1, 1),
                nn.Softmax(dim=1)
            )
        else:
            # Fixed uniform weights
            self.fusion_conv = None
            self.register_buffer(
                'fixed_weights',
                torch.ones(1, self.num_scales, 1, 1) / self.num_scales
            )

    def forward(self, multi_coeffs: Union[torch.Tensor, List[torch.Tensor]]):
        """Decode multi-scale coefficients into velocity field.

        Args:
            multi_coeffs: Either:
                - Tensor (B, 2*num_scales, H, W): Concatenated coefficients
                - List of Tensors [(B, 2, H, W), ...]: Separate coefficients

        Returns:
            Fused velocity field (B, 2, H, W).
        """
        # Split coefficients if concatenated
        if isinstance(multi_coeffs, torch.Tensor):
            coeffs_list = torch.chunk(multi_coeffs, self.num_scales, dim=1)
        else:
            coeffs_list = multi_coeffs

        # Decode each scale
        velocities = [
            decoder(coeffs)
            for decoder, coeffs in zip(self.decoders, coeffs_list)
        ]

        # Stack for fusion: (B, num_scales, 2, H, W)
        vel_stack = torch.stack(velocities, dim=1)

        # Compute fusion weights
        if self.fusion_conv is not None:
            # Concatenate all velocities as input to fusion network
            vel_concat = torch.cat(velocities, dim=1)  # (B, 2*num_scales, H, W)
            weights = self.fusion_conv(vel_concat)  # (B, num_scales, H, W)
            weights = weights.unsqueeze(2)  # (B, num_scales, 1, H, W)
        else:
            weights = self.fixed_weights.unsqueeze(2)

        # Weighted fusion
        fused = (vel_stack * weights).sum(dim=1)  # (B, 2, H, W)
        return fused

    def extra_repr(self):
        return f'radii={self.radii}, learnable_fusion={self.learnable_fusion}'
