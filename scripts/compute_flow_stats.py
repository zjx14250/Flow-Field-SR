#!/usr/bin/env python3
"""Compute per-channel mean/std for flow-field H5 datasets.

Examples:
    python scripts/compute_flow_stats.py --h5 datasets/data1_chao.h5 --start_idx 0 --end_idx 800 -o datasets/data1_train_stats.npz
    python scripts/compute_flow_stats.py --h5 datasets/data1_chao.h5 datasets/data2_chao.h5 -o datasets/joint_stats.npz
"""

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Compute flow-field statistics (mean/std) from H5 datasets.")
    parser.add_argument("--h5", nargs="+", required=True, help="Path(s) to H5 file(s).")
    parser.add_argument("-o", "--output", required=True, help="Output .npz path to store mean/std.")
    parser.add_argument("--key", default="data", help="Dataset key inside H5 files.")
    parser.add_argument(
        "--start_idx",
        type=int,
        nargs="*",
        default=None,
        help="Optional start index per H5 file (inclusive). Accepts 1 value (broadcast) or one per file.",
    )
    parser.add_argument(
        "--end_idx",
        type=int,
        nargs="*",
        default=None,
        help="Optional end index per H5 file (exclusive). Accepts 1 value (broadcast) or one per file.",
    )
    return parser.parse_args()


def _normalize_indices(values, num_files, name, default):
    if values is None or len(values) == 0:
        return [default] * num_files
    if len(values) == 1 and num_files > 1:
        return [values[0]] * num_files
    if len(values) != num_files:
        raise ValueError(f"--{name} expects 1 or {num_files} values, got {len(values)}.")
    return list(values)


def compute_flow_stats(h5_paths, data_key, start_indices, end_indices):
    sum_ = None
    sq_sum = None
    count_pixels = 0
    count_samples = 0
    channels = None

    for path, start, end in zip(h5_paths, start_indices, end_indices):
        with h5py.File(path, "r") as f:
            if data_key not in f:
                raise KeyError(f"Key '{data_key}' not found in {path}.")
            data = f[data_key]
            if data.ndim != 4:
                raise ValueError(f"{path}:{data_key} must be 4D (N, H, W, C); got shape {data.shape}.")

            total = data.shape[0]
            c = data.shape[3]
            actual_start = 0 if start is None else start
            actual_end = total if end is None else end
            actual_start = max(0, min(actual_start, total))
            actual_end = max(actual_start, min(actual_end, total))

            if channels is None:
                channels = c
                sum_ = np.zeros(channels, dtype=np.float64)
                sq_sum = np.zeros(channels, dtype=np.float64)
            elif c != channels:
                raise ValueError(f"Channel mismatch in {path}: expected {channels}, got {c}.")

            num_samples = actual_end - actual_start
            if num_samples == 0:
                print(f"Skipping {path}: no samples in range [{actual_start}, {actual_end}).")
                continue

            print(f"Processing {path} [{actual_start}, {actual_end}) with shape {data.shape}.")
            for idx in range(actual_start, actual_end):
                arr = np.asarray(data[idx], dtype=np.float64)
                pixels = arr.reshape(-1, channels)
                sum_ += pixels.sum(axis=0)
                sq_sum += np.square(pixels).sum(axis=0)
                count_pixels += pixels.shape[0]
            count_samples += num_samples

    if count_pixels == 0 or sum_ is None or sq_sum is None:
        raise RuntimeError("Failed to compute statistics because no samples were found.")

    mean = sum_ / count_pixels
    var = sq_sum / count_pixels - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32), count_samples, count_pixels


def main():
    args = parse_args()
    h5_paths = args.h5
    num_files = len(h5_paths)
    try:
        start_indices = _normalize_indices(args.start_idx, num_files, "start_idx", 0)
        end_indices = _normalize_indices(args.end_idx, num_files, "end_idx", None)
    except ValueError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        mean, std, num_samples, num_pixels = compute_flow_stats(h5_paths, args.key, start_indices, end_indices)
    except Exception as exc:
        print(f"Failed to compute stats: {exc}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output)
    if output_path.suffix != ".npz":
        output_path = output_path.with_suffix(".npz")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, mean=mean, std=std)

    print(f"\nProcessed {num_samples} samples with {num_pixels} pixels.")
    print(f"Saved stats to {output_path}")
    print(f"Mean: {mean}")
    print(f"Std : {std}")


if __name__ == "__main__":
    main()
