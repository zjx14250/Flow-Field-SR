from copy import deepcopy

from basicsr.utils.registry import METRIC_REGISTRY
from .flow_field_metrics import (calculate_relative_l2, calculate_rmse, calculate_rms_divergence,
                                 calculate_ssim_flow, calculate_vorticity_relative_l2)
from .niqe import calculate_niqe
from .psnr_ssim import calculate_psnr, calculate_ssim

__all__ = [
    'calculate_psnr', 'calculate_ssim', 'calculate_niqe', 'calculate_relative_l2', 'calculate_rmse',
    'calculate_ssim_flow', 'calculate_rms_divergence', 'calculate_vorticity_relative_l2'
]


def calculate_metric(data, opt):
    """Calculate metric from data and options.

    Args:
        opt (dict): Configuration. It must contain:
            type (str): Model type.
    """
    opt = deepcopy(opt)
    metric_type = opt.pop('type')
    metric = METRIC_REGISTRY.get(metric_type)(**data, **opt)
    return metric
