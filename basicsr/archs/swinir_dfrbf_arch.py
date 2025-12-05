# SwinIR with Divergence-Free RBF (DFRBF) output decoder
# SwinIR backbone produces RBF coefficients, then decoded by DFRBF kernels
#
# Enhanced version with:
# - Plan A: RBFCoefficientHead (improved coefficient generation)
# - Plan B: MultiScaleFusion (FPN-style feature fusion)
# - Plan C: PyramidDFRBFDecoder (multi-scale decoding)

import math

import torch
import torch.nn as nn

from basicsr.ops.dfrbf import (
    MultiScaleCoeffHead,
    PyramidDFRBFDecoder,
    get_dfrbf_decoder,
)
from basicsr.utils.registry import ARCH_REGISTRY

from .modules.coeff_head import RBFCoefficientHead
from .modules.multi_scale import MultiScaleFusion, MultiScaleUpsample
from .swinir_arch import SwinIR


@ARCH_REGISTRY.register()
class SwinIR_DFRBF(SwinIR):
    """SwinIR with Divergence-Free RBF decoder.

    Inherits the SwinIR backbone, replaces the output head with:
    1) ``conv_last`` that produces 2-channel divergence-free RBF coefficients
    2) ``dfrbf_decoder`` that converts coefficients into velocity via Hessian kernels

    Compared to ``SwinIR_DFK`` (fixed Wendland C4 convolution), this version:
    - Supports selectable kernels (``wendlandc4``, ``wendlandc2``, ``poly6``)
    - Can choose backend (``taichi`` when available, otherwise ``pytorch``)
    - Exposes kernel radius/support parameters instead of fixed 9x9 stencil

    Enhanced features (optional, backward compatible):
    - Plan A: ``use_coeff_head`` - Enhanced coefficient generation with RCAB
    - Plan B: ``use_multi_scale`` - FPN-style multi-scale feature fusion
    - Plan C: ``use_pyramid_dfrbf`` - Multi-scale pyramid decoding

    Args:
        Same as ``SwinIR``, plus:
        dfrbf_kernel_radius (int): Radius of the convolution stencil. Default: 4.
        dfrbf_support_h (float | None): Kernel support ``h``. Default: ``radius*sqrt(2)``.
        dfrbf_backend (str): ``'auto'`` | ``'taichi'`` | ``'pytorch'``. Default: ``'auto'``.
        dfrbf_kernel_type (str): ``'wendlandc4'`` | ``'wendlandc2'`` | ``'poly6'``. Default: ``'wendlandc4'``.
        num_out_ch: Forced to 2 (velocity ``u, v``); any input value is ignored.

        use_coeff_head (bool): Use enhanced coefficient head. Default: False.
        coeff_head_blocks (int): Number of RCAB blocks in coeff head. Default: 3.
        coeff_head_squeeze (int): Squeeze factor for channel attention. Default: 8.
        coeff_head_spatial_attn (bool): Use spatial attention in coeff head. Default: True.

        use_multi_scale (bool): Use multi-scale feature fusion. Default: False.

        use_pyramid_dfrbf (bool): Use pyramid multi-scale decoding. Default: False.
        pyramid_radii (list[int]): Kernel radii for pyramid decoder. Default: [2, 4, 6].
        pyramid_learnable_fusion (bool): Learnable fusion weights. Default: True.

    Note:
        - ``use_rgb_mean`` defaults to False for flow-field data.
        - Output enforces divergence-free structure through the DFRBF Hessian decoder.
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
                 # DFRBF decoder parameters
                 dfrbf_kernel_radius=4,
                 dfrbf_support_h=None,
                 dfrbf_backend='auto',
                 dfrbf_kernel_type='wendlandc4',
                 # Plan A: Enhanced coefficient head
                 use_coeff_head=False,
                 coeff_head_blocks=3,
                 coeff_head_squeeze=8,
                 coeff_head_spatial_attn=True,
                 # Plan B: Multi-scale feature fusion
                 use_multi_scale=False,
                 # Plan C: Pyramid DFRBF decoder
                 use_pyramid_dfrbf=False,
                 pyramid_radii=None,
                 pyramid_learnable_fusion=True,
                 **kwargs):
        # Force num_out_ch to 2 (RBF coefficients -> velocity u, v)
        num_out_ch = 2

        # Determine num_feat based on upsampler (same logic as SwinIR)
        num_feat = 64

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

        # Store configuration flags
        self.use_coeff_head = use_coeff_head
        self.use_multi_scale = use_multi_scale
        self.use_pyramid_dfrbf = use_pyramid_dfrbf

        # Configure DFRBF decoder parameters
        self.dfrbf_kernel_radius = dfrbf_kernel_radius
        self.dfrbf_support_h = dfrbf_support_h
        self.dfrbf_kernel_type = dfrbf_kernel_type
        self.dfrbf_backend = dfrbf_backend

        # Default pyramid radii
        if pyramid_radii is None:
            pyramid_radii = [2, 4, 6]
        self.pyramid_radii = pyramid_radii

        # ---- Plan B: Multi-scale feature fusion ----
        if use_multi_scale and upsampler == 'pixelshuffle':
            num_scales = int(math.log2(upscale))
            # Replace standard upsample with multi-scale version
            self.upsample = MultiScaleUpsample(
                scale=upscale,
                num_feat=num_feat,
                return_multi_scale=True
            )
            self.multi_scale_fusion = MultiScaleFusion(
                num_feat=num_feat,
                num_scales=num_scales
            )
        else:
            self.multi_scale_fusion = None

        # ---- Plan A: Enhanced coefficient head ----
        # ---- Plan C: Pyramid DFRBF with multi-scale coeff head ----
        if use_pyramid_dfrbf:
            # Pyramid mode: generate multiple coefficient sets
            num_scales = len(pyramid_radii)
            if use_coeff_head:
                # Enhanced head + pyramid (not typical, but supported)
                # Use standard coeff head output channels = 2 * num_scales
                self.conv_last = RBFCoefficientHead(
                    in_feat=num_feat,
                    num_coeffs=2 * num_scales,
                    num_blocks=coeff_head_blocks,
                    squeeze_factor=coeff_head_squeeze,
                    use_spatial_attn=coeff_head_spatial_attn
                )
            else:
                # Use MultiScaleCoeffHead for pyramid
                self.conv_last = MultiScaleCoeffHead(
                    in_feat=num_feat,
                    num_scales=num_scales
                )

            # Pyramid decoder
            self.dfrbf_decoder = PyramidDFRBFDecoder(
                radii=pyramid_radii,
                support_h=dfrbf_support_h,
                kernel_type=dfrbf_kernel_type,
                learnable_fusion=pyramid_learnable_fusion
            )
        elif use_coeff_head:
            # Plan A only: enhanced coefficient head
            self.conv_last = RBFCoefficientHead(
                in_feat=num_feat,
                num_coeffs=2,
                num_blocks=coeff_head_blocks,
                squeeze_factor=coeff_head_squeeze,
                use_spatial_attn=coeff_head_spatial_attn
            )
            # Standard single-scale decoder
            self.dfrbf_decoder = get_dfrbf_decoder(
                backend=dfrbf_backend,
                kernel_radius=dfrbf_kernel_radius,
                support_h=dfrbf_support_h,
                kernel_type=dfrbf_kernel_type
            )
        else:
            # Default: standard conv_last (already created by SwinIR.__init__)
            # Just create the DFRBF decoder
            self.dfrbf_decoder = get_dfrbf_decoder(
                backend=dfrbf_backend,
                kernel_radius=dfrbf_kernel_radius,
                support_h=dfrbf_support_h,
                kernel_type=dfrbf_kernel_type
            )

    def forward(self, x):
        """Forward pass: SwinIR backbone -> DFRBF decoding -> denormalize."""
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        if self.upsampler == 'pixelshuffle':
            # Classical SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)

            # Multi-scale fusion path (Plan B)
            if self.multi_scale_fusion is not None:
                x, multi_features = self.upsample(x)
                x = self.multi_scale_fusion(multi_features)
            else:
                x = self.upsample(x)

            coeffs = self.conv_last(x)  # (B, 2 or 2*num_scales, H, W)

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
            x = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            coeffs = self.conv_last(self.lrelu(self.conv_hr(x)))  # (B, 2, H, W)

        else:
            # Denoising / JPEG artifact reduction
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            coeffs = self.conv_last(res)  # (B, 2, H, W) coefficients

        # DFRBF decoding: coefficients -> divergence-free velocity
        velocity = self.dfrbf_decoder(coeffs)

        # Denormalize
        velocity = velocity / self.img_range + self.mean

        return velocity
