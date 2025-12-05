import os

import h5py
import numpy as np
import torch
from torch.utils import data as data

from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class H5PairedDataset(data.Dataset):
    """Paired flow-field dataset stored in H5 files.

    Expected H5 structure: ``hf[data_key]`` is a 4D array shaped (N, H, W, C).
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.h5_gt_path = opt['h5_gt']
        self.h5_lq_path = opt['h5_lq']
        self.data_key = opt.get('data_key', 'data')
        self.scale = opt['scale']
        self.gt_size = opt.get('gt_size')
        self.use_hflip = opt.get('use_hflip', False)
        self.use_rot = opt.get('use_rot', False)
        self.normalize = opt.get('normalize', True)
        self.stat_path = opt.get('stat_path')
        self.phase = opt.get('phase', 'train')
        self.start_idx = opt.get('start_idx', 0)
        self.end_idx = opt.get('end_idx', None)
        # gt_channels: list of channel indices for GT output, e.g. [0, 1] for u,v only
        self.gt_channels = opt.get('gt_channels', None)

        self.mean = None
        self.std = None
        self._gt_file = None
        self._lq_file = None
        self._gt_dataset = None
        self._lq_dataset = None

        # read meta info
        with h5py.File(self.h5_gt_path, 'r') as f_gt, h5py.File(self.h5_lq_path, 'r') as f_lq:
            if self.data_key not in f_gt or self.data_key not in f_lq:
                raise KeyError(f"Key '{self.data_key}' not found in given H5 files.")
            gt_shape = f_gt[self.data_key].shape
            lq_shape = f_lq[self.data_key].shape
        if len(gt_shape) != 4 or len(lq_shape) != 4:
            raise ValueError('H5 datasets must be 4D with shape (N, H, W, C).')
        if gt_shape[0] != lq_shape[0]:
            raise ValueError(f'GT and LQ lengths differ: {gt_shape[0]} vs {lq_shape[0]}.')
        total_samples = gt_shape[0]

        self.actual_start = max(0, min(self.start_idx, total_samples))
        if self.end_idx is None:
            self.actual_end = total_samples
        else:
            self.actual_end = max(self.actual_start, min(self.end_idx, total_samples))

        self.length = self.actual_end - self.actual_start

        if self.normalize:
            self.mean, self.std = self._load_or_compute_stats()

    def _load_or_compute_stats(self):
        if self.stat_path and os.path.isfile(self.stat_path):
            stats = np.load(self.stat_path)
            mean = stats['mean'].astype(np.float32)
            std = stats['std'].astype(np.float32)
            std = np.maximum(std, 1e-12)
            return mean, std

        mean, std = self._compute_stats()
        if self.stat_path:
            dirpath = os.path.dirname(self.stat_path)
            if dirpath:
                os.makedirs(dirpath, exist_ok=True)
            np.savez(self.stat_path, mean=mean, std=std)
        return mean, std

    def _compute_stats(self):
        """Compute per-channel mean/std from GT data."""
        with h5py.File(self.h5_gt_path, 'r') as f_gt:
            data_gt = f_gt[self.data_key]
            _, _, _, c = data_gt.shape
            sum_ = np.zeros(c, dtype=np.float64)
            sq_sum = np.zeros(c, dtype=np.float64)
            count = 0
            for i in range(self.actual_start, self.actual_end):
                arr = np.asarray(data_gt[i], dtype=np.float64)
                pixels = arr.reshape(-1, c)
                sum_ += pixels.sum(axis=0)
                sq_sum += np.square(pixels).sum(axis=0)
                count += pixels.shape[0]
        mean = sum_ / count
        var = sq_sum / count - mean ** 2
        std = np.sqrt(np.maximum(var, 1e-12))
        return mean.astype(np.float32), std.astype(np.float32)

    def _ensure_h5_opened(self):
        if self._gt_file is None:
            self._gt_file = h5py.File(self.h5_gt_path, 'r')
            self._gt_dataset = self._gt_file[self.data_key]
        if self._lq_file is None:
            self._lq_file = h5py.File(self.h5_lq_path, 'r')
            self._lq_dataset = self._lq_file[self.data_key]

    def __getitem__(self, index):
        self._ensure_h5_opened()

        actual_index = self.actual_start + index
        img_gt = np.asarray(self._gt_dataset[actual_index], dtype=np.float32)
        img_lq = np.asarray(self._lq_dataset[actual_index], dtype=np.float32)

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

        # Select GT channels if specified (for different input/output channel counts)
        if self.gt_channels is not None:
            img_gt = img_gt[..., self.gt_channels]

        img_gt = torch.from_numpy(np.ascontiguousarray(np.transpose(img_gt, (2, 0, 1))))
        img_lq = torch.from_numpy(np.ascontiguousarray(np.transpose(img_lq, (2, 0, 1))))

        return {
            'lq': img_lq,
            'gt': img_gt,
            'idx': actual_index,
            'lq_path': f'sample_{actual_index:06d}',
            'gt_path': f'sample_{actual_index:06d}',
        }

    def __len__(self):
        return self.length

    def __del__(self):
        if self._gt_file is not None:
            self._gt_file.close()
            self._gt_file = None
        if self._lq_file is not None:
            self._lq_file.close()
            self._lq_file = None
