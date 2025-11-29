import os
from bisect import bisect_right

import h5py
import numpy as np
import torch
from torch.utils import data as data

from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class H5MultiConditionDataset(data.Dataset):
    """Paired dataset that stitches multiple H5 conditions together."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.conditions_cfg = opt.get('conditions')
        if not self.conditions_cfg:
            raise ValueError("`conditions` must be a non-empty list in dataset options.")

        self.data_key = opt.get('data_key', 'data')
        self.scale = opt['scale']
        self.gt_size = opt.get('gt_size')
        self.use_hflip = opt.get('use_hflip', False)
        self.use_rot = opt.get('use_rot', False)
        self.normalize = opt.get('normalize', True)
        self.stat_path = opt.get('stat_path')
        self.phase = opt.get('phase', 'train')

        self.conditions = []
        self.cumulative_lengths = []
        total_length = 0
        expected_channels = None

        for idx, cond in enumerate(self.conditions_cfg):
            parsed = self._parse_condition(cond, idx)
            if expected_channels is None:
                expected_channels = parsed['channels']
            elif parsed['channels'] != expected_channels:
                raise ValueError(
                    f"All conditions must share the same channel count; got {parsed['channels']} vs "
                    f"{expected_channels} in condition '{parsed['name']}'."
                )
            total_length += parsed['length']
            self.cumulative_lengths.append(total_length)
            self.conditions.append(parsed)

        if total_length <= 0:
            raise ValueError('No samples available across all conditions.')

        self.length = total_length

        self.mean = None
        self.std = None
        self._gt_files = [None] * len(self.conditions)
        self._lq_files = [None] * len(self.conditions)
        self._gt_datasets = [None] * len(self.conditions)
        self._lq_datasets = [None] * len(self.conditions)

        if self.normalize:
            self.mean, self.std = self._load_or_compute_stats()

    def _parse_condition(self, cond, idx):
        if 'h5_gt' not in cond or 'h5_lq' not in cond:
            raise KeyError("Each condition must specify 'h5_gt' and 'h5_lq'.")

        name = cond.get('name', f'cond{idx}')
        h5_gt = cond['h5_gt']
        h5_lq = cond['h5_lq']

        with h5py.File(h5_gt, 'r') as f_gt, h5py.File(h5_lq, 'r') as f_lq:
            if self.data_key not in f_gt or self.data_key not in f_lq:
                raise KeyError(f"Key '{self.data_key}' not found in given H5 files for condition '{name}'.")
            gt_shape = f_gt[self.data_key].shape
            lq_shape = f_lq[self.data_key].shape

        if len(gt_shape) != 4 or len(lq_shape) != 4:
            raise ValueError('H5 datasets must be 4D with shape (N, H, W, C).')
        if gt_shape[0] != lq_shape[0]:
            raise ValueError(f'GT and LQ lengths differ in condition {name}: {gt_shape[0]} vs {lq_shape[0]}.')

        total_samples = gt_shape[0]
        start_idx = cond.get('start_idx', 0)
        end_idx = cond.get('end_idx', None)

        actual_start = max(0, min(start_idx, total_samples))
        if end_idx is None:
            actual_end = total_samples
        else:
            actual_end = max(actual_start, min(end_idx, total_samples))

        num_samples = cond.get('num_samples')
        if end_idx is None and num_samples is not None and num_samples > 0:
            actual_end = min(actual_end, actual_start + num_samples)

        length = actual_end - actual_start
        if length <= 0:
            raise ValueError(f"Condition '{name}' provides no samples after applying indices.")

        return {
            'name': name,
            'h5_gt': h5_gt,
            'h5_lq': h5_lq,
            'start': actual_start,
            'end': actual_end,
            'length': length,
            'channels': gt_shape[3],
        }

    def _locate_condition(self, global_idx):
        if global_idx < 0 or global_idx >= self.length:
            raise IndexError(f'Index {global_idx} out of range for dataset of length {self.length}.')
        cond_idx = bisect_right(self.cumulative_lengths, global_idx)
        prev_cum = 0 if cond_idx == 0 else self.cumulative_lengths[cond_idx - 1]
        local_idx = global_idx - prev_cum
        return cond_idx, local_idx

    def _ensure_h5_opened(self, cond_idx):
        if self._gt_files[cond_idx] is None:
            self._gt_files[cond_idx] = h5py.File(self.conditions[cond_idx]['h5_gt'], 'r')
            self._gt_datasets[cond_idx] = self._gt_files[cond_idx][self.data_key]
        if self._lq_files[cond_idx] is None:
            self._lq_files[cond_idx] = h5py.File(self.conditions[cond_idx]['h5_lq'], 'r')
            self._lq_datasets[cond_idx] = self._lq_files[cond_idx][self.data_key]

    def _load_or_compute_stats(self):
        if self.stat_path and os.path.isfile(self.stat_path):
            stats = np.load(self.stat_path)
            mean = stats['mean'].astype(np.float32)
            std = np.maximum(stats['std'].astype(np.float32), 1e-12)
            return mean, std

        mean, std = self._compute_stats()
        if self.stat_path:
            dirpath = os.path.dirname(self.stat_path)
            if dirpath:
                os.makedirs(dirpath, exist_ok=True)
            np.savez(self.stat_path, mean=mean, std=std)
        return mean, std

    def _compute_stats(self):
        sum_ = None
        sq_sum = None
        count = 0
        for cond in self.conditions:
            with h5py.File(cond['h5_gt'], 'r') as f_gt:
                data_gt = f_gt[self.data_key]
                _, _, _, c = data_gt.shape
                if sum_ is None:
                    sum_ = np.zeros(c, dtype=np.float64)
                    sq_sum = np.zeros(c, dtype=np.float64)
                for i in range(cond['start'], cond['end']):
                    arr = np.asarray(data_gt[i], dtype=np.float64)
                    pixels = arr.reshape(-1, c)
                    sum_ += pixels.sum(axis=0)
                    sq_sum += np.square(pixels).sum(axis=0)
                    count += pixels.shape[0]
        if count == 0:
            raise ValueError('Failed to compute statistics because no samples were found.')
        mean = sum_ / count
        var = sq_sum / count - mean ** 2
        std = np.sqrt(np.maximum(var, 1e-12))
        return mean.astype(np.float32), std.astype(np.float32)

    def __getitem__(self, index):
        cond_idx, local_idx = self._locate_condition(index)
        cond = self.conditions[cond_idx]
        self._ensure_h5_opened(cond_idx)

        actual_index = cond['start'] + local_idx
        img_gt = np.asarray(self._gt_datasets[cond_idx][actual_index], dtype=np.float32)
        img_lq = np.asarray(self._lq_datasets[cond_idx][actual_index], dtype=np.float32)

        if self.phase == 'train':
            if self.gt_size is not None:
                img_gt, img_lq = paired_random_crop(img_gt, img_lq, self.gt_size, self.scale)
            if self.use_hflip or self.use_rot:
                img_gt, img_lq = augment([img_gt, img_lq], self.use_hflip, self.use_rot)

        if self.phase != 'train':
            h, w = img_lq.shape[0] * self.scale, img_lq.shape[1] * self.scale
            img_gt = img_gt[0:h, 0:w, ...]

        if self.normalize and self.mean is not None and self.std is not None:
            mean = self.mean.reshape(1, 1, -1)
            std = self.std.reshape(1, 1, -1)
            img_gt = (img_gt - mean) / std
            img_lq = (img_lq - mean) / std

        img_gt = torch.from_numpy(np.ascontiguousarray(np.transpose(img_gt, (2, 0, 1))))
        img_lq = torch.from_numpy(np.ascontiguousarray(np.transpose(img_lq, (2, 0, 1))))

        sample_name = f"{cond['name']}_sample_{actual_index:06d}"
        return {
            'lq': img_lq,
            'gt': img_gt,
            'idx': actual_index,
            'cond_name': cond['name'],
            'lq_path': sample_name,
            'gt_path': sample_name,
        }

    def __len__(self):
        return self.length

    def __del__(self):
        for i in range(len(self._gt_files)):
            if self._gt_files[i] is not None:
                self._gt_files[i].close()
                self._gt_files[i] = None
        for i in range(len(self._lq_files)):
            if self._lq_files[i] is not None:
                self._lq_files[i].close()
                self._lq_files[i] = None
