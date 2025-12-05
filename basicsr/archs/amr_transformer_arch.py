import math
from typing import List

import torch
import torch.nn as nn

from basicsr.utils.registry import ARCH_REGISTRY
from .physics_attention import PhysicsAttentionIrregularMesh
from .quadtree_ops import pad_to_power_of_k, quadtree_partition, reconstruct_image


class SinusoidalPositionalEncoding2D(nn.Module):
    """2D sinusoidal positional encoding that splits ``d_model`` across x/y."""

    def __init__(self, d_model: int):
        super().__init__()
        if d_model < 2:
            raise ValueError('d_model should be at least 2 for 2D positional encoding.')
        self.d_model = d_model
        self.d_model_x = d_model // 2
        self.d_model_y = d_model - self.d_model_x

    @staticmethod
    def _create_position_encoding(pos: torch.Tensor, dim: int) -> torch.Tensor:
        pe = torch.zeros(pos.size(0), dim, device=pos.device)
        div_term = torch.exp(torch.arange(0, dim, 2, device=pos.device).float() * (-math.log(10000.0) / dim))

        pe[:, 0::2] = torch.sin(pos.unsqueeze(1) * div_term)
        if dim % 2 == 0:
            pe[:, 1::2] = torch.cos(pos.unsqueeze(1) * div_term)
        else:
            pe[:, 1:dim:2] = torch.cos(pos.unsqueeze(1) * div_term[:-1])
        return pe

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.shape != y.shape:
            raise ValueError(f'Positional inputs must share shape, got {x.shape} and {y.shape}')
        batch_size, n = x.shape
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)

        pe_x = self._create_position_encoding(x_flat, self.d_model_x)
        pe_y = self._create_position_encoding(y_flat, self.d_model_y)
        pos_encoding = torch.cat([pe_x, pe_y], dim=1)
        return pos_encoding.view(batch_size, n, self.d_model)


class PhysicsTransformerEncoderLayer(nn.Module):
    """Pre-LN encoder layer with Physics Attention on irregular meshes."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.0,
        slice_num: int = 32,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError('d_model must be divisible by nhead for equal head dimensions.')

        dim_head = d_model // nhead
        self.self_attn = PhysicsAttentionIrregularMesh(
            dim=d_model, heads=nhead, dim_head=dim_head, dropout=dropout, slice_num=slice_num)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)
        self.dropout_out = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # Attention block
        attn_in = self.norm1(src)
        attn_out = self.self_attn(attn_in)
        src = src + self.dropout_attn(attn_out)

        # FFN block
        ffn_in = self.norm2(src)
        ffn_out = self.linear1(ffn_in)
        ffn_out = self.activation(ffn_out)
        ffn_out = self.dropout_ffn(ffn_out)
        ffn_out = self.linear2(ffn_out)
        ffn_out = self.dropout_out(ffn_out)
        return src + ffn_out


@ARCH_REGISTRY.register()
class AMRTransformerSR(nn.Module):
    """Adaptive mesh refinement transformer for flow-field super-resolution."""

    def __init__(
        self,
        in_chans: int = 3,
        num_out_ch: int = None,
        upscale: int = 8,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        k: int = 2,
        min_size: int = 2,
        max_size: int = 16,
        slice_num: int = 32,
        refine_threshold: float = 4.0,
        use_rgb_mean: bool = False,
        img_range: float = 1.0,
    ):
        super().__init__()
        if upscale <= 0 or (upscale & (upscale - 1)) != 0:
            raise ValueError('upscale should be a positive power of 2 (e.g., 8 for x8 SR).')

        self.in_chans = in_chans
        self.num_out_ch = num_out_ch if num_out_ch is not None else in_chans
        self.upscale = upscale
        self.k = k
        self.min_size = min_size
        self.max_size = max_size
        self.slice_num = slice_num
        self.refine_threshold = refine_threshold
        self.img_range = img_range
        self.use_rgb_mean = use_rgb_mean

        if use_rgb_mean and in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, in_chans, 1, 1)

        self.pos_encoding = SinusoidalPositionalEncoding2D(d_model)
        self.input_proj = nn.Linear(in_chans * k * k, d_model)
        self.encoder_layers = nn.ModuleList([
            PhysicsTransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.0,
                slice_num=slice_num) for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(d_model, self.num_out_ch * k * k)

        # Three-stage PixelShuffle upsampling (x8 by default).
        steps = int(math.log2(upscale))
        self.upsample_layers = nn.ModuleList()
        for _ in range(steps):
            self.upsample_layers.append(
                nn.Sequential(
                    nn.Conv2d(self.num_out_ch, self.num_out_ch * 4, kernel_size=3, stride=1, padding=1),
                    nn.PixelShuffle(2),
                )
            )

    def _transform_tokens(self, patches: torch.Tensor, depths: torch.Tensor,
                          pad_h: int, pad_w: int) -> torch.Tensor:
        """Encode patches with positional embeddings and transformer layers."""
        data = patches[..., :-2]  # (N, k, k, C)
        positions = patches[..., -2:]  # (N, k, k, 2)

        token_inputs = data.reshape(data.size(0), -1)  # (N, C*k*k)

        # Use normalized top-left positions for positional encoding.
        pos_x = positions[..., 0].mean(dim=(1, 2)) / float(pad_h)
        pos_y = positions[..., 1].mean(dim=(1, 2)) / float(pad_w)
        pos_enc = self.pos_encoding(pos_x.unsqueeze(0), pos_y.unsqueeze(0)).squeeze(0)

        tokens = self.input_proj(token_inputs) + pos_enc
        # Add batch dim for transformer layers: (N, d_model) -> (1, N, d_model)
        tokens = tokens.unsqueeze(0)
        for layer in self.encoder_layers:
            tokens = layer(tokens)
        tokens = tokens.squeeze(0)  # (1, N, d_model) -> (N, d_model)

        tokens = self.output_proj(tokens)
        tokens = tokens + token_inputs  # residual connection

        updated_patches = tokens.view(data.size(0), self.k, self.k, self.num_out_ch)
        updated_patches = torch.cat([updated_patches, positions], dim=-1)
        return reconstruct_image(
            inputs_shape=(self.num_out_ch, pad_h, pad_w),
            patches=updated_patches,
            depths=depths,
            max_size=self.max_size,
            k=self.k,
            is_residual=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f'Expected input of shape (B, C, H, W), but got {x.shape}')

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        b, c, h, w = x.shape
        x_pad = pad_to_power_of_k(x, fill_value=0.0, k=self.k)
        _, _, pad_h, pad_w = x_pad.shape

        reconstructions: List[torch.Tensor] = []
        for i in range(b):
            patches, depths = quadtree_partition(
                x_pad[i:i + 1],
                k=self.k,
                min_size=self.min_size,
                max_size=self.max_size,
                common_refine_threshold=self.refine_threshold)

            if patches.numel() == 0:
                recon = torch.zeros((self.num_out_ch, pad_h, pad_w), device=x.device, dtype=x.dtype)
            else:
                recon = self._transform_tokens(patches, depths, pad_h, pad_w)
            reconstructions.append(recon)

        recon_img = torch.stack(reconstructions, dim=0)
        recon_img = recon_img[:, :, :h, :w]  # crop to original size

        out = recon_img
        for layer in self.upsample_layers:
            out = layer(out)

        out = out / self.img_range + self.mean
        return out
