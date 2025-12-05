# SwinIR with Divergence-Free Kernel (DFK) output decoder
# Implements Wendland C4 RBF Hessian as fixed convolution kernel for flow field SR

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY
from .swinir_arch import SwinIR


class WendlandC4Kernel:
    """Wendland C4 RBF Hessian kernel computation.

    Computes the divergence-free kernel matrix based on Wendland C4 RBF.
    Formula from CFR-DFK/vel_fitting/ti_model.py:65-70:
        t = (1 - r)^4
        H = t * [(1 + 4r - 35r²) * I + 30 * xx^T]

    The kernel is sampled on a fixed grid and stored as a (2, 2, K, K) tensor
    where K is the kernel size.
    """

    @staticmethod
    def compute_kernel(kernel_size: int = 9) -> torch.Tensor:
        """Precompute Wendland C4 Hessian convolution template.

        Args:
            kernel_size: Convolution kernel size, must be odd. Default 9.

        Returns:
            kernel: Shape (2, 2, kernel_size, kernel_size) Hessian template.
                   kernel[a, b, i, j] is H[a,b] at spatial position (i,j).
        """
        assert kernel_size % 2 == 1, "kernel_size must be odd"

        k = kernel_size
        half = k // 2  # 4 for k=9

        # Support radius: make corner points have r=1
        h = half * math.sqrt(2)  # 4 * sqrt(2) ≈ 5.656

        # Initialize kernel (2, 2, k, k)
        kernel = torch.zeros(2, 2, k, k)

        for i in range(k):
            for j in range(k):
                # Offset relative to center
                di = i - half  # ∈ [-4, 4]
                dj = j - half  # ∈ [-4, 4]

                # Normalized position
                x1 = di / h
                x2 = dj / h
                r = math.sqrt(x1 * x1 + x2 * x2)

                if r >= 1.0:
                    # Compact support: zero outside
                    continue

                # Wendland C4 factor
                t = (1 - r) ** 4

                # Scalar coefficient for identity matrix
                scalar_coeff = 1 + 4 * r - 35 * r * r

                # Hessian matrix elements: H = t * [scalar*I + 30*xx^T]
                kernel[0, 0, i, j] = t * (scalar_coeff + 30 * x1 * x1)
                kernel[0, 1, i, j] = t * (30 * x1 * x2)
                kernel[1, 0, i, j] = t * (30 * x1 * x2)  # Symmetric
                kernel[1, 1, i, j] = t * (scalar_coeff + 30 * x2 * x2)

        return kernel


class DFKDecoder(nn.Module):
    """Divergence-Free Kernel Decoder.

    Uses precomputed Wendland C4 Hessian matrix to decode RBF coefficients
    into velocity field. The kernel is fixed (non-trainable).

    Args:
        kernel_size: Convolution kernel size. Default 9.

    Shape:
        - Input: (B, 2, H, W) - Two-channel RBF coefficients (c1, c2)
        - Output: (B, 2, H, W) - Two-channel velocity field (u, v)

    Math:
        u = H[0,0] * c1 + H[0,1] * c2
        v = H[1,0] * c1 + H[1,1] * c2
    """

    def __init__(self, kernel_size: int = 9):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        # Precompute Wendland C4 Hessian kernel, register as buffer (non-trainable)
        kernel = WendlandC4Kernel.compute_kernel(kernel_size)
        self.register_buffer('dfk_kernel', kernel)  # (2, 2, K, K)

    def forward(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Decode RBF coefficients to velocity field.

        Args:
            coeffs: RBF coefficients, shape (B, 2, H, W)

        Returns:
            velocity: Velocity field, shape (B, 2, H, W)
        """
        B, C, H, W = coeffs.shape
        assert C == 2, f"Input must have 2 channels (c1, c2), got {C}"

        # Split coefficient channels
        c1 = coeffs[:, 0:1, :, :]  # (B, 1, H, W)
        c2 = coeffs[:, 1:2, :, :]  # (B, 1, H, W)

        # Extract 4 Hessian component kernels (1, 1, K, K)
        H00 = self.dfk_kernel[0, 0].unsqueeze(0).unsqueeze(0)
        H01 = self.dfk_kernel[0, 1].unsqueeze(0).unsqueeze(0)
        H10 = self.dfk_kernel[1, 0].unsqueeze(0).unsqueeze(0)
        H11 = self.dfk_kernel[1, 1].unsqueeze(0).unsqueeze(0)

        # Convolution with fixed weights (padding='same')
        u = F.conv2d(c1, H00, padding=self.padding) + \
            F.conv2d(c2, H01, padding=self.padding)
        v = F.conv2d(c1, H10, padding=self.padding) + \
            F.conv2d(c2, H11, padding=self.padding)

        # Concatenate output channels
        velocity = torch.cat([u, v], dim=1)  # (B, 2, H, W)
        return velocity

    def extra_repr(self) -> str:
        return f'kernel_size={self.kernel_size}'


@ARCH_REGISTRY.register()
class SwinIR_DFK(SwinIR):
    """SwinIR with Divergence-Free Kernel output decoder.

    Inherits SwinIR backbone, replaces output layer with:
    1. conv_last: outputs 2-channel RBF coefficients
    2. dfk_decoder: fixed-weight Wendland C4 convolution decoding

    The DFK decoder provides physics-informed output that naturally
    satisfies divergence constraints for incompressible flow.

    Args:
        Same as SwinIR, plus:
        dfk_kernel_size: DFK convolution kernel size. Default 9.
        num_out_ch: Output channels, forced to 2 (velocity field u, v).

    Note:
        - use_rgb_mean defaults to False (for flow field data)
        - num_out_ch is forced to 2 regardless of input
    """

    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 num_out_ch=2,  # Forced to 2 for velocity field
                 embed_dim=96,
                 depths=(6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6),
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=2,
                 img_range=1.,
                 upsampler='',
                 resi_connection='1conv',
                 use_rgb_mean=False,  # Default False for flow data
                 dfk_kernel_size=9,
                 **kwargs):
        # Force num_out_ch to 2 (RBF coefficients -> velocity u, v)
        num_out_ch = 2

        # Initialize parent SwinIR with all parameters
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_out_ch=num_out_ch,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            ape=ape,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
            upscale=upscale,
            img_range=img_range,
            upsampler=upsampler,
            resi_connection=resi_connection,
            use_rgb_mean=use_rgb_mean,
            **kwargs)

        # Add DFK decoder
        self.dfk_kernel_size = dfk_kernel_size
        self.dfk_decoder = DFKDecoder(dfk_kernel_size)

    def forward(self, x):
        """Forward pass: SwinIR backbone + DFK decoding.

        Args:
            x: Input tensor, shape (B, in_chans, H, W)

        Returns:
            velocity: Output velocity field, shape (B, 2, H*upscale, W*upscale)
        """
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        if self.upsampler == 'pixelshuffle':
            # Classical SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)
            coeffs = self.conv_last(self.upsample(x))  # (B, 2, H, W) coefficients
        elif self.upsampler == 'pixelshuffledirect':
            # Lightweight SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            coeffs = self.upsample(x)  # (B, 2, H, W) coefficients
        elif self.upsampler == 'nearest+conv':
            # Real-world SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)
            x = self.lrelu(self.conv_up1(F.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.lrelu(self.conv_up2(F.interpolate(x, scale_factor=2, mode='nearest')))
            coeffs = self.conv_last(self.lrelu(self.conv_hr(x)))  # (B, 2, H, W)
        else:
            # Denoising / JPEG artifact reduction
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            coeffs = self.conv_last(res)  # (B, 2, H, W) coefficients

        # DFK decoding: coefficients -> divergence-free velocity
        velocity = self.dfk_decoder(coeffs)  # (B, 2, H, W)

        # Denormalize
        velocity = velocity / self.img_range + self.mean

        return velocity


if __name__ == '__main__':
    # Test the architecture
    import torch

    # Test WendlandC4Kernel
    print("Testing WendlandC4Kernel...")
    kernel = WendlandC4Kernel.compute_kernel(9)
    print(f"  Kernel shape: {kernel.shape}")  # Should be (2, 2, 9, 9)
    print(f"  Kernel[0,0] center value: {kernel[0, 0, 4, 4]:.4f}")
    print(f"  Kernel[0,1] center value: {kernel[0, 1, 4, 4]:.4f}")  # Should be 0 (x1*x2=0)
    print(f"  Kernel is symmetric: {torch.allclose(kernel[0, 1], kernel[1, 0])}")

    # Test DFKDecoder
    print("\nTesting DFKDecoder...")
    decoder = DFKDecoder(kernel_size=9)
    coeffs = torch.randn(2, 2, 32, 32)
    velocity = decoder(coeffs)
    print(f"  Input shape: {coeffs.shape}")
    print(f"  Output shape: {velocity.shape}")  # Should be (2, 2, 32, 32)

    # Test SwinIR_DFK
    print("\nTesting SwinIR_DFK...")
    model = SwinIR_DFK(
        upscale=8,
        in_chans=3,
        img_size=10,
        window_size=5,
        img_range=1.,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler='pixelshuffle',
        resi_connection='1conv',
        dfk_kernel_size=9
    )
    x = torch.randn(1, 3, 10, 25)
    with torch.no_grad():
        y = model(x)
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")  # Should be (1, 2, 80, 200)
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
