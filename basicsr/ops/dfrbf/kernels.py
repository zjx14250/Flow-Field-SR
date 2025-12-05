"""Compactly supported radial basis kernels used by divergence-free RBF layers."""

from typing import Tuple, Type

import torch
from torch import Tensor

__all__ = ['WendlandC4', 'WendlandC2', 'Poly6', 'kernel_matrix_2d']


class Poly6:
    """Poly6 kernel with compact support."""

    @staticmethod
    def hessian(r: Tensor) -> Tuple[Tensor, Tensor]:
        """Return the Hessian coefficients for the Poly6 kernel.

        Args:
            r (Tensor): Normalized distance ``||x|| / h``. Values are clamped to ``[0, 1]``.

        Returns:
            Tuple[Tensor, Tensor]: ``(c1, c2)`` such that the Hessian matrix can be written
            as ``H = c1 * xx^T - c2 * I`` using normalized offsets ``x / h``.
        """
        r = r.clamp(0.0, 1.0)
        t = 1 - r**2
        c1 = 24 * t
        c2 = 6 * t**2
        return c1, c2


class WendlandC2:
    """Wendland C2 kernel (``(1 - r)^4 (4r + 1)`` for ``r <= 1``)."""

    @staticmethod
    def hessian(r: Tensor) -> Tuple[Tensor, Tensor]:
        """Return the Hessian coefficients for the Wendland C2 kernel.

        Args:
            r (Tensor): Normalized distance ``||x|| / h``. Values are clamped to ``[0, 1]``.

        Returns:
            Tuple[Tensor, Tensor]: ``(c1, c2)`` such that the Hessian matrix can be written
            as ``H = c1 * xx^T - c2 * I`` using normalized offsets ``x / h``.
        """
        r = r.clamp(0.0, 1.0)
        r_safe = torch.clamp(r, min=torch.finfo(r.dtype).eps)
        t = 1 - r
        c1 = 60 * (t**2) / r_safe
        c2 = 20 * t**3
        return c1, c2


class WendlandC4:
    """Wendland C4 kernel with compact support."""

    @staticmethod
    def hessian(r: Tensor) -> Tuple[Tensor, Tensor]:
        """Return the Hessian coefficients for the Wendland C4 kernel.

        Args:
            r (Tensor): Normalized distance ``||x|| / h``. Values are clamped to ``[0, 1]``.

        Returns:
            Tuple[Tensor, Tensor]: ``(c1, c2)`` such that the Hessian matrix can be written
            as ``H = c1 * xx^T - c2 * I`` using normalized offsets ``x / h``.
        """
        r = r.clamp(0.0, 1.0)
        t = (1 - r)**4
        c1 = 30 * t
        c2 = (1 + 4 * r - 5 * r**2) * t
        return c1, c2


def kernel_matrix_2d(x: Tensor, h: float, kernel: Type = WendlandC4) -> Tensor:
    """Compute the full 2D Hessian matrix for a compactly supported RBF kernel.

    The Hessian is assembled as ``H = (c2 - c1 * r^2) * I + c1 * xx^T`` using normalized
    offsets ``x / h`` with ``r = ||x|| / h``. For ``WendlandC4`` this reproduces the
    Taichi reference implementation in ``vel_fitting/ti_model.py`` (lines 64-70).

    Args:
        x (Tensor): Offset vectors with shape ``(..., 2)``.
        h (float): Kernel radius used to normalize ``x``.
        kernel (Type): Kernel class exposing a ``hessian(r)`` static method. Defaults to
            :class:`WendlandC4`.

    Returns:
        Tensor: Hessian matrices with shape ``(..., 2, 2)``.
    """
    if x.size(-1) != 2:
        raise ValueError(f'Expected 2D input, but got shape {x.shape}.')

    h_tensor = torch.as_tensor(h, dtype=x.dtype, device=x.device)
    x_norm = x / h_tensor
    r = torch.norm(x_norm, dim=-1)
    c1, c2 = kernel.hessian(r)

    outer = x_norm.unsqueeze(-1) * x_norm.unsqueeze(-2)
    eye = torch.eye(2, device=x.device, dtype=x.dtype)
    identity_coeff = c2 - c1 * r**2
    hessian = identity_coeff[..., None, None] * eye + c1[..., None, None] * outer
    return hessian
