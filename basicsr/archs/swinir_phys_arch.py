import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY
from .swinir_arch import SwinIR


class PhysicsChannelExtractor(nn.Module):
    """Compute physics-inspired auxiliary channels from [u, v, p] inputs."""

    def __init__(self, dx, dy):
        super().__init__()
        kernel_dx = torch.tensor([[[[0.0, 0.0, 0.0], [-0.5, 0.0, 0.5], [0.0, 0.0, 0.0]]]])
        kernel_dy = torch.tensor([[[[0.0, -0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]]]])
        self.register_buffer('kernel_dx', kernel_dx / dx)
        self.register_buffer('kernel_dy', kernel_dy / dy)

    def forward(self, x):
        # x: (b, 3, h, w) with channels [u, v, p]
        u = x[:, 0:1]
        v = x[:, 1:2]

        u_pad = F.pad(u, (1, 1, 1, 1), mode='replicate')
        v_pad = F.pad(v, (1, 1, 1, 1), mode='replicate')

        du_dx = F.conv2d(u_pad, self.kernel_dx)
        du_dy = F.conv2d(u_pad, self.kernel_dy)
        dv_dx = F.conv2d(v_pad, self.kernel_dx)
        dv_dy = F.conv2d(v_pad, self.kernel_dy)

        omega = dv_dx - du_dy
        div = du_dx + dv_dy

        phys = torch.cat(
            [du_dx.abs(), du_dy.abs(), dv_dx.abs(), dv_dy.abs(), omega.abs(), div.abs()],
            dim=1)
        phys = phys / phys.amax(dim=(2, 3), keepdim=True).clamp(min=1e-8)
        return phys


@ARCH_REGISTRY.register()
class SwinIR_PhysBaseline(SwinIR):
    """SwinIR backbone augmented with physics-derived channels."""

    def __init__(self, dx=1.0, dy=1.0, **kwargs):
        in_chans = kwargs.get('in_chans', 3)
        if in_chans != 3:
            raise ValueError('SwinIR_PhysBaseline expects in_chans=3 for [u, v, p] input.')
        super().__init__(**kwargs)
        self.physics_extractor = PhysicsChannelExtractor(dx, dy)
        self.conv_first = nn.Conv2d(in_chans + 6, self.embed_dim, 3, 1, 1)

    def forward(self, x):
        phys = self.physics_extractor(x)

        self.mean = self.mean.type_as(x)
        x_norm = (x - self.mean) * self.img_range
        x_with_phys = torch.cat((x_norm, phys), dim=1)

        if self.upsampler == 'pixelshuffle':
            feat = self.conv_first(x_with_phys)
            feat = self.conv_after_body(self.forward_features(feat)) + feat
            feat = self.conv_before_upsample(feat)
            x = self.conv_last(self.upsample(feat))
        elif self.upsampler == 'pixelshuffledirect':
            feat = self.conv_first(x_with_phys)
            feat = self.conv_after_body(self.forward_features(feat)) + feat
            x = self.upsample(feat)
        elif self.upsampler == 'nearest+conv':
            feat = self.conv_first(x_with_phys)
            feat = self.conv_after_body(self.forward_features(feat)) + feat
            feat = self.conv_before_upsample(feat)
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
            x = self.conv_last(self.lrelu(self.conv_hr(feat)))
        else:
            feat = self.conv_first(x_with_phys)
            res = self.conv_after_body(self.forward_features(feat)) + feat
            x = x_norm + self.conv_last(res)

        x = x / self.img_range + self.mean
        return x
