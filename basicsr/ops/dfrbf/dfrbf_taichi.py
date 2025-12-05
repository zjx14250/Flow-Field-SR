"""Taichi backend for divergence-free RBF decoding."""

import math
from typing import Optional

import torch
from torch import Tensor, nn

try:
    import taichi as ti
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError('DFRBFDecoderTaichi requires taichi to be installed.') from exc

__all__ = ['DFRBFDecoderTaichi']

_TAICHI_INITIALIZED = False
_TAICHI_ARCH = None


def _ensure_taichi_initialized(device: torch.device) -> None:
    """Initialize Taichi lazily with the device matching the input tensor."""
    global _TAICHI_INITIALIZED, _TAICHI_ARCH

    desired_arch = ti.cuda if device.type == 'cuda' else ti.cpu
    if _TAICHI_INITIALIZED:
        if _TAICHI_ARCH != desired_arch:
            raise RuntimeError(
                f'Taichi already initialized with {_TAICHI_ARCH}, but input is on {device.type}.'
            )
        return

    ti.init(arch=desired_arch, default_fp=ti.f32)
    _TAICHI_INITIALIZED = True
    _TAICHI_ARCH = desired_arch


@ti.func
def _reflect_index(idx: int, size: int) -> int:
    """Map an index to reflect padding coordinates."""
    if size <= 1:
        return 0

    period = size * 2 - 2
    idx_mod = ti.abs(idx) % period
    return ti.cast(ti.select(idx_mod < size, idx_mod, period - idx_mod), ti.i32)


@ti.func
def kernel2d_original(x: ti.types.vector(2, ti.f32)) -> ti.types.matrix(2, 2, ti.f32):
    """Wendland C4 Hessian used by the divergence-free RBF decoder."""
    r = ti.min(x.norm(), 1.0)
    t = (1.0 - r) ** 4
    m1 = (1.0 + 4.0 * r - 35.0 * r * r) * ti.Matrix.identity(ti.f32, 2)
    m2 = 30.0 * x.outer_product(x)
    return t * (m1 + m2)


@ti.kernel
def _forward_kernel(
    coeffs: ti.types.ndarray(dtype=ti.f32, ndim=4),
    out: ti.types.ndarray(dtype=ti.f32, ndim=4),
    kernel_radius: ti.template(),
    inv_h: ti.f32,
):
    b_dim = out.shape[0]
    h_dim = out.shape[2]
    w_dim = out.shape[3]

    for b, y, x in ti.ndrange(b_dim, h_dim, w_dim):
        acc = ti.Vector.zero(ti.f32, 2)
        for dy, dx in ti.ndrange((-kernel_radius, kernel_radius + 1), (-kernel_radius, kernel_radius + 1)):
            iy = _reflect_index(y + dy, coeffs.shape[2])
            ix = _reflect_index(x + dx, coeffs.shape[3])

            offset = ti.Vector([ti.cast(dy, ti.f32), ti.cast(dx, ti.f32)]) * inv_h
            hess = kernel2d_original(offset)
            vec = ti.Vector([coeffs[b, 0, iy, ix], coeffs[b, 1, iy, ix]])
            acc += hess @ vec

        out[b, 0, y, x] = acc[0]
        out[b, 1, y, x] = acc[1]


@ti.kernel
def _backward_kernel(
    grad_out: ti.types.ndarray(dtype=ti.f32, ndim=4),
    grad_in: ti.types.ndarray(dtype=ti.f32, ndim=4),
    kernel_radius: ti.template(),
    inv_h: ti.f32,
):
    b_dim = grad_out.shape[0]
    h_dim = grad_out.shape[2]
    w_dim = grad_out.shape[3]

    for b, y, x in ti.ndrange(b_dim, h_dim, w_dim):
        gout = ti.Vector([grad_out[b, 0, y, x], grad_out[b, 1, y, x]])
        for dy, dx in ti.ndrange((-kernel_radius, kernel_radius + 1), (-kernel_radius, kernel_radius + 1)):
            iy = _reflect_index(y + dy, grad_in.shape[2])
            ix = _reflect_index(x + dx, grad_in.shape[3])

            offset = ti.Vector([ti.cast(dy, ti.f32), ti.cast(dx, ti.f32)]) * inv_h
            hess = kernel2d_original(offset)
            contrib = hess.transpose() @ gout
            ti.atomic_add(grad_in[b, 0, iy, ix], contrib[0])
            ti.atomic_add(grad_in[b, 1, iy, ix], contrib[1])


class _DFRBFTaichiFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coeffs: Tensor, kernel_radius: int, support_h: float) -> Tensor:
        _ensure_taichi_initialized(coeffs.device)

        coeffs_f32 = coeffs.contiguous().to(dtype=torch.float32)
        out = torch.zeros_like(coeffs_f32)

        inv_h = 1.0 / float(support_h)
        _forward_kernel(coeffs_f32, out, int(kernel_radius), float(inv_h))
        ti.sync()

        ctx.kernel_radius = int(kernel_radius)
        ctx.inv_h = float(inv_h)
        ctx.input_dtype = coeffs.dtype
        ctx.input_shape = coeffs.shape
        return out if coeffs.dtype == torch.float32 else out.to(dtype=coeffs.dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        _ensure_taichi_initialized(grad_output.device)

        grad_out_f32 = grad_output.contiguous().to(dtype=torch.float32)
        grad_in = torch.zeros(ctx.input_shape, device=grad_output.device, dtype=torch.float32)

        _backward_kernel(grad_out_f32, grad_in, ctx.kernel_radius, ctx.inv_h)
        ti.sync()

        if ctx.input_dtype != torch.float32:
            grad_in = grad_in.to(dtype=ctx.input_dtype)

        return grad_in, None, None


class DFRBFDecoderTaichi(nn.Module):
    """Decode divergence-free RBF coefficients with Taichi acceleration.

    Args:
        kernel_radius: Radius (in pixels) of the convolution stencil. Defaults to 4.
        support_h: Kernel support radius ``h`` used to normalize offsets. Defaults to
            ``kernel_radius * sqrt(2)``.
        kernel_type: Only ``'wendlandc4'`` is supported for the Taichi backend.

    Shape:
        - Input: ``(B, 2, H, W)``
        - Output: ``(B, 2, H, W)``
    """

    def __init__(
        self,
        kernel_radius: int = 4,
        support_h: Optional[float] = None,
        kernel_type: str = 'wendlandc4',
    ) -> None:
        super().__init__()
        if kernel_type.lower() != 'wendlandc4':
            raise ValueError('Taichi backend currently supports kernel_type="wendlandc4" only.')

        self.kernel_radius = int(kernel_radius)
        self.kernel_size = self.kernel_radius * 2 + 1
        self.support_h = float(support_h) if support_h is not None else self.kernel_radius * math.sqrt(2.0)

    def forward(self, coeffs: Tensor) -> Tensor:
        if coeffs.dim() != 4 or coeffs.size(1) != 2:
            raise ValueError(f'Input must have shape (B, 2, H, W), but got {coeffs.shape}.')

        return _DFRBFTaichiFunction.apply(coeffs, self.kernel_radius, self.support_h)

    def extra_repr(self) -> str:
        return f'kernel_radius={self.kernel_radius}, support_h={self.support_h:.3f}, kernel_type=wendlandc4'
