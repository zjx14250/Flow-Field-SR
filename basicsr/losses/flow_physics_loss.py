import torch
from torch import nn as nn

from basicsr.utils.registry import LOSS_REGISTRY


def _validate_flow_tensor(tensor, name):
    """Ensure the tensor has enough spatial support for central differences."""
    if tensor.dim() != 4:
        raise ValueError(f'{name} must be a 4D tensor with shape (N, C, H, W).')
    if tensor.size(1) < 2:
        raise ValueError(f'{name} must contain at least two channels for (u, v).')
    if tensor.size(-1) < 3 or tensor.size(-2) < 3:
        raise ValueError(f'{name} height and width must be at least 3 for central differences.')


@LOSS_REGISTRY.register()
class DivergenceLoss(nn.Module):
    """Penalizes divergence in a predicted incompressible velocity field.

    For incompressible flow, the divergence div(V) = ∂u/∂x + ∂v/∂y should be
    close to zero. This loss enforces that condition by applying a central
    difference stencil on the velocity components and minimizing the squared
    divergence over interior pixels (edges are excluded to avoid undefined
    neighbors).

    Args:
        loss_weight (float): Scaling factor for the loss. Default: 1.0.
        dx (float): Grid spacing in the x (width) direction. Default: 0.00125.
        dy (float): Grid spacing in the y (height) direction. Default: 0.00125.
    """

    def __init__(self, loss_weight=1.0, dx=0.00125, dy=0.00125):
        super(DivergenceLoss, self).__init__()
        self.loss_weight = loss_weight
        self.dx = dx
        self.dy = dy

    def forward(self, pred):
        """
        Args:
            pred (Tensor): Predicted flow with shape (N, C, H, W); channel 0 is
                u (x-velocity) and channel 1 is v (y-velocity).
        """
        _validate_flow_tensor(pred, 'pred')

        u = pred[:, 0]
        v = pred[:, 1]

        du_dx = (u[:, 1:-1, 2:] - u[:, 1:-1, :-2]) / (2 * self.dx)
        dv_dy = (v[:, 2:, 1:-1] - v[:, :-2, 1:-1]) / (2 * self.dy)
        divergence = du_dx + dv_dy

        return self.loss_weight * torch.mean(divergence ** 2)


@LOSS_REGISTRY.register()
class VorticityLoss(nn.Module):
    """Penalizes mismatch in vorticity between prediction and ground truth.

    Vorticity measures local rotation: ω = ∂v/∂x - ∂u/∂y. The loss compares
    predicted and true vorticity using central differences on interior pixels
    (edges are excluded) and minimizes their squared error.

    Args:
        loss_weight (float): Scaling factor for the loss. Default: 1.0.
        dx (float): Grid spacing in the x (width) direction. Default: 0.00125.
        dy (float): Grid spacing in the y (height) direction. Default: 0.00125.
    """

    def __init__(self, loss_weight=1.0, dx=0.00125, dy=0.00125):
        super(VorticityLoss, self).__init__()
        self.loss_weight = loss_weight
        self.dx = dx
        self.dy = dy

    def forward(self, pred, target):
        """
        Args:
            pred (Tensor): Predicted flow with shape (N, C, H, W); channel 0 is
                u (x-velocity) and channel 1 is v (y-velocity).
            target (Tensor): Ground truth flow with the same shape as `pred`.
        """
        _validate_flow_tensor(pred, 'pred')
        _validate_flow_tensor(target, 'target')
        if pred.shape != target.shape:
            raise ValueError('pred and target must have the same shape.')

        u_pred = pred[:, 0]
        v_pred = pred[:, 1]
        u_gt = target[:, 0]
        v_gt = target[:, 1]

        dv_dx_pred = (v_pred[:, 1:-1, 2:] - v_pred[:, 1:-1, :-2]) / (2 * self.dx)
        du_dy_pred = (u_pred[:, 2:, 1:-1] - u_pred[:, :-2, 1:-1]) / (2 * self.dy)
        omega_pred = dv_dx_pred - du_dy_pred

        dv_dx_gt = (v_gt[:, 1:-1, 2:] - v_gt[:, 1:-1, :-2]) / (2 * self.dx)
        du_dy_gt = (u_gt[:, 2:, 1:-1] - u_gt[:, :-2, 1:-1]) / (2 * self.dy)
        omega_gt = dv_dx_gt - du_dy_gt

        return self.loss_weight * torch.mean((omega_pred - omega_gt) ** 2)
