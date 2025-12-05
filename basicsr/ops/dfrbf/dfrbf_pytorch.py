"""PyTorch implementation of a divergence-free RBF decoder."""

import math
from typing import Dict, Optional, Type

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .kernels import Poly6, WendlandC2, WendlandC4, kernel_matrix_2d

__all__ = ['DFRBFDecoderPyTorch']


class DFRBFDecoderPyTorch(nn.Module):
    """Decode divergence-free RBF coefficients into a velocity field.

    Args:
        kernel_radius: Radius (in pixels) of the convolution stencil. Defaults to 4.
        support_h: Kernel support radius ``h`` used to normalize offsets. Defaults to
            ``kernel_radius * sqrt(2)``, which makes the corner of the stencil lie on
            the kernel's compact support boundary.
        kernel_type: RBF kernel type, one of ``'wendlandc4'``, ``'wendlandc2'`` or
            ``'poly6'``. Defaults to ``'wendlandc4'``.

    Shape:
        - Input: ``(B, 2, H, W)`` divergence-free RBF coefficients.
        - Output: ``(B, 2, H, W)`` velocity field decoded via the Hessian kernel.
    """

    _KERNELS: Dict[str, Type] = {
        'wendlandc4': WendlandC4,
        'wendlandc2': WendlandC2,
        'poly6': Poly6,
    }

    def __init__(
        self,
        kernel_radius: int = 4,
        support_h: Optional[float] = None,
        kernel_type: str = 'wendlandc4',
    ) -> None:
        super().__init__()
        self.kernel_radius = int(kernel_radius)
        self.kernel_size = self.kernel_radius * 2 + 1
        self.support_h = float(support_h) if support_h is not None else self.kernel_radius * math.sqrt(2.0)

        kernel_cls = self._resolve_kernel(kernel_type)
        kernel = self._build_kernel(kernel_cls)
        self.register_buffer('kernel', kernel)

    def _resolve_kernel(self, kernel_type: str) -> Type:
        key = kernel_type.lower()
        if key not in self._KERNELS:
            raise ValueError(f'Unsupported kernel_type "{kernel_type}". Available: {list(self._KERNELS.keys())}.')
        return self._KERNELS[key]

    def _build_kernel(self, kernel_cls: Type) -> Tensor:
        coords = torch.arange(-self.kernel_radius, self.kernel_radius + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords)
        offsets = torch.stack((yy, xx), dim=-1)  # (K, K, 2)

        hessian = kernel_matrix_2d(offsets, h=self.support_h, kernel=kernel_cls)  # (K, K, 2, 2)
        return hessian.permute(2, 3, 0, 1).contiguous()  # (2, 2, K, K)

    def forward(self, coeffs: Tensor) -> Tensor:
        """Decode RBF coefficients into a velocity field.

        Args:
            coeffs: Tensor of shape ``(B, 2, H, W)``.

        Returns:
            Tensor: Velocity field with shape ``(B, 2, H, W)``.
        """
        if coeffs.dim() != 4 or coeffs.size(1) != 2:
            raise ValueError(f'Input must have shape (B, 2, H, W), but got {coeffs.shape}.')

        weight = self.kernel.to(device=coeffs.device, dtype=coeffs.dtype)
        padding = (self.kernel_radius, self.kernel_radius, self.kernel_radius, self.kernel_radius)
        padded = F.pad(coeffs, padding, mode='reflect')
        return F.conv2d(padded, weight)

    def extra_repr(self) -> str:
        return f'kernel_radius={self.kernel_radius}, support_h={self.support_h:.3f}'
