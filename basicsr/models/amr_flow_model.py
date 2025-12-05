import os
from collections import OrderedDict

import numpy as np
import torch
from basicsr.losses import build_loss
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY
from .flow_sr_model import FlowSRModel


@MODEL_REGISTRY.register()
class AMRFlowModel(FlowSRModel):
    """AMR Transformer model for flow field super-resolution.

    Inherits FlowSRModel to ensure:
    - Validation uses float64 numpy arrays without clamp/uint8 conversion
    - Metrics are computed in physical space when denormalize_metrics=True
    - Proper handling of negative values in flow field data
    """

    def init_training_settings(self):
        super().init_training_settings()
        train_opt = self.opt['train']
        logger = get_root_logger()

        # Load normalization stats for physics loss denormalization
        self.physics_mean = None
        self.physics_std = None
        train_dataset_opt = self.opt.get('datasets', {}).get('train', {})
        stat_path = train_dataset_opt.get('stat_path')
        if stat_path and os.path.isfile(stat_path):
            stats = np.load(stat_path)
            self.physics_mean = torch.from_numpy(stats['mean']).float().view(1, -1, 1, 1).to(self.device)
            self.physics_std = torch.from_numpy(stats['std']).float().view(1, -1, 1, 1).to(self.device)
            self.physics_std = torch.clamp(self.physics_std, min=1e-12)
            logger.info(f'Loaded normalization stats from {stat_path} for physics loss.')

        self.cri_div = None
        self.cri_vort = None

        if train_opt.get('div_opt'):
            self.cri_div = build_loss(train_opt['div_opt']).to(self.device)
            logger.info('Enable divergence loss.')

        if train_opt.get('vort_opt'):
            self.cri_vort = build_loss(train_opt['vort_opt']).to(self.device)
            logger.info('Enable vorticity loss.')

    def _denormalize_for_physics(self, tensor):
        """Denormalize tensor to physical space for physics loss computation."""
        if self.physics_mean is not None and self.physics_std is not None:
            return tensor * self.physics_std + self.physics_mean
        return tensor

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        l_total = 0
        loss_dict = OrderedDict()
        # pixel loss
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix
        # perceptual loss
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style
        # divergence loss (computed in physical space)
        if self.cri_div:
            output_phys = self._denormalize_for_physics(self.output)
            l_div = self.cri_div(output_phys)
            l_total += l_div
            loss_dict['l_div'] = l_div
        # vorticity loss (computed in physical space)
        if self.cri_vort:
            output_phys = self._denormalize_for_physics(self.output)
            gt_phys = self._denormalize_for_physics(self.gt)
            l_vort = self.cri_vort(output_phys, gt_phys)
            l_total += l_vort
            loss_dict['l_vort'] = l_vort

        l_total.backward()

        # Gradient clipping
        if self.opt['train'].get('grad_clip'):
            grad_clip = self.opt['train']['grad_clip']
            torch.nn.utils.clip_grad_norm_(
                self.net_g.parameters(),
                max_norm=grad_clip['max_norm'],
                norm_type=grad_clip.get('norm_type', 2)
            )

        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
