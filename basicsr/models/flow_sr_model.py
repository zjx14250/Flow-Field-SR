import numpy as np
import torch
from os import path as osp
from tqdm import tqdm

from basicsr.metrics import calculate_metric
from basicsr.utils import get_root_logger, imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from .sr_model import SRModel


@MODEL_REGISTRY.register()
class FlowSRModel(SRModel):
    """Base SR model variant that keeps flow outputs in float64 for validation."""

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        val_opt = self.opt['val']
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = val_opt.get('metrics') is not None
        use_pbar = val_opt.get('pbar', False)
        denormalize_metrics = val_opt.get('denormalize_metrics', False) and with_metrics

        mean, std = None, None
        if denormalize_metrics and with_metrics:
            mean = getattr(dataloader.dataset, 'mean', None)
            std = getattr(dataloader.dataset, 'std', None)
            gt_channels = getattr(dataloader.dataset, 'gt_channels', None)
            if mean is None or std is None:
                logger = get_root_logger()
                logger.warning('denormalize_metrics=True but dataset does not provide mean/std; '
                               'skipping denormalization.')
                denormalize_metrics = False
            else:
                mean = np.asarray(mean, dtype=np.float64)
                std = np.asarray(std, dtype=np.float64)
                # Select only the channels used for GT output
                if gt_channels is not None:
                    mean = mean[gt_channels]
                    std = std[gt_channels]
                if mean.ndim == 1:
                    mean = mean.reshape(1, 1, -1)
                if std.ndim == 1:
                    std = std.reshape(1, 1, -1)

        if with_metrics:
            if not hasattr(self, 'metric_results'):  # only execute in the first run
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            # initialize the best metric results for each dataset_name (supporting multiple validation datasets)
            self._initialize_best_metric_results(dataset_name)
        # zero self.metric_results
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)
            self.test()

            visuals = self.get_current_visuals()
            sr_img = self._tensor_to_flow(visuals['result'])
            if denormalize_metrics:
                sr_img = sr_img * std + mean
            metric_data['img'] = sr_img
            if 'gt' in visuals:
                gt_img = self._tensor_to_flow(visuals['gt'])
                if denormalize_metrics:
                    gt_img = gt_img * std + mean
                metric_data['img2'] = gt_img
                del self.gt

            # tentative for out of GPU memory
            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                if self.opt['is_train']:
                    save_img_path = osp.join(self.opt['path']['visualization'], img_name,
                                             f'{img_name}_{current_iter}.png')
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                 f'{img_name}_{self.opt["val"]["suffix"]}.png')
                    else:
                        save_img_path = osp.join(self.opt['path']['visualization'], dataset_name,
                                                 f'{img_name}_{self.opt["name"]}.png')
                sr_img_vis = tensor2img([visuals['result']], min_max=(-3, 3))
                imwrite(sr_img_vis, save_img_path)

            if with_metrics:
                # calculate metrics
                for name, opt_ in self.opt['val']['metrics'].items():
                    self.metric_results[name] += calculate_metric(metric_data, opt_)
            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')
        if use_pbar:
            pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)
                # update the best metric result
                self._update_best_metric_result(dataset_name, metric, self.metric_results[metric], current_iter)

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

    def _tensor_to_flow(self, tensor):
        """Convert a BCHW tensor to float64 HWC numpy array without clamping."""
        return tensor.squeeze(0).float().detach().cpu().numpy().transpose(1, 2, 0).astype(np.float64)
