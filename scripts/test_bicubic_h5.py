#!/usr/bin/env python3
"""Baseline evaluation for paired H5 flow-field data with selectable interpolation.

Usage:
    # Default: bicubic interpolation on data2 (validation set, x8)
    python scripts/test_bicubic_h5.py

    #注意
    lg和gt要一一对应, stats要对应训练集的，dx和dy对应的为0.01,0.0005,0.0025,0.00125
    # Select interpolation method: nearest, bilinear, bicubic
    python scripts/test_bicubic_h5.py --method nearest
    python scripts/test_bicubic_h5.py --method bilinear
    python scripts/test_bicubic_h5.py --method bicubic

    # Different resolution targets (x2, x4, x8)
    python scripts/test_bicubic_h5.py --gt datasets/data2_zhong.h5 --scale 2
    python scripts/test_bicubic_h5.py --gt datasets/data2_xi.h5 --scale 4
    python scripts/test_bicubic_h5.py --gt datasets/data2_chao.h5 --scale 8

    # Time-series split evaluation (consistent with train_SwinIR_SRx8_H5_timesplit.yml)
    # Train set (0-800)
    python scripts/test_bicubic_h5.py --start_idx 0 --end_idx 800
    # Val set (800-900)
    python scripts/test_bicubic_h5.py --start_idx 800 --end_idx 900
    # Test set (900-1000)
    python scripts/test_bicubic_h5.py --start_idx 900 --end_idx 1000

    # Evaluate on data2 (different condition)
    python scripts/test_bicubic_h5.py --lq datasets/data2_cu.h5 \\
        --gt datasets/data2_chao.h5 --stats datasets/data2_train_stats_chao.npz

Arguments:
    --lq      : Low-quality H5 file (default: datasets/data1_cu.h5)
    --gt      : Ground-truth H5 file (default: datasets/data1_chao.h5)
    --stats   : Statistics .npz file (default: datasets/data1_train_stats_chao.npz, train-only stats)
    --key     : Dataset key in H5 file (default: data)
    --scale   : Upsampling scale factor (default: 8)
    --method  : Interpolation method: nearest, bilinear, bicubic (default: bicubic)
    --start_idx: Start index (inclusive) for evaluation (default: 0)
    --end_idx  : End index (exclusive) for evaluation (default: None, meaning full dataset)
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys

import h5py
import numpy as np

try:
    from scipy.ndimage import zoom
except ImportError:
    zoom = None

try:
    import cv2
except ImportError:
    cv2 = None


def parse_args():
    parser = argparse.ArgumentParser(description="Run x8 baseline on H5 flow-field data with configurable interpolation.")
    parser.add_argument("--lq", default="datasets/data1_cu.h5", help="Path to the low-quality H5 file.")
    parser.add_argument("--gt", default="datasets/data1_chao.h5", help="Path to the ground-truth H5 file.")
    parser.add_argument("--stats", default="datasets/data1_train_stats_chao.npz", help="Path to the stats file (mean/std, should use train-only stats).")
    parser.add_argument("--key", default="data", help="Dataset key inside the H5 files.")
    parser.add_argument("--scale", type=int, default=8, help="Upsampling scale factor.")
    parser.add_argument(
        "--method",
        default="bicubic",
        choices=["nearest", "bilinear", "bicubic"],
        help="Interpolation method to use for upsampling.",
    )
    parser.add_argument("--dx", type=float, default=None, help="Grid spacing in x-direction. Auto-detected from GT when omitted.")
    parser.add_argument("--dy", type=float, default=None, help="Grid spacing in y-direction. Auto-detected from GT when omitted.")
    parser.add_argument("--start_idx", type=int, default=900, help="Start index (inclusive) for evaluation.")
    parser.add_argument("--end_idx", type=int, default=1000, help="End index (exclusive) for evaluation. Defaults to full length.")
    parser.add_argument("--log_dir", default="experiments/baseline_logs", help="Directory to save evaluation logs.")
    return parser.parse_args()


def resolve_path(path_str, base_dir):
    path = Path(path_str)
    return path if path.is_absolute() else (base_dir / path)


def compute_stats(gt_path, data_key='data'):
    """Compute per-channel mean/std from GT data."""
    print(f"Computing statistics from {gt_path}...")
    with h5py.File(gt_path, 'r') as f:
        data = f[data_key][:]
        mean = data.mean(axis=(0, 1, 2)).astype(np.float32)
        std = data.std(axis=(0, 1, 2)).astype(np.float32)
        std = np.maximum(std, 1e-12)
    return mean, std


def load_or_compute_stats(stats_path, gt_path, data_key='data'):
    """Load stats from file, or compute from GT and save."""
    if stats_path.exists():
        stats = np.load(stats_path)
        mean = stats["mean"].astype(np.float32)
        std = stats["std"].astype(np.float32)
        std = np.maximum(std, 1e-12)
    else:
        mean, std = compute_stats(gt_path, data_key)
        # Save for future use
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(stats_path, mean=mean, std=std)
        print(f"Saved statistics to {stats_path}")
    return mean.reshape(1, 1, -1), std.reshape(1, 1, -1)


def upsample(img, scale, method):
    """Resize HWC image by the given scale using the specified interpolation method."""
    method = method.lower()
    if method not in {"nearest", "bilinear", "bicubic"}:
        raise ValueError(f"Unsupported interpolation method: {method}")

    if zoom is not None:
        order_map = {"nearest": 0, "bilinear": 1, "bicubic": 3}
        return zoom(img, zoom=(scale, scale, 1), order=order_map[method])

    if cv2 is not None:
        interp_map = {
            "nearest": cv2.INTER_NEAREST,
            "bilinear": cv2.INTER_LINEAR,
            "bicubic": cv2.INTER_CUBIC,
        }
        h, w = img.shape[:2]
        return cv2.resize(img, (w * scale, h * scale), interpolation=interp_map[method])

    raise RuntimeError("Neither scipy.ndimage.zoom nor cv2 is available for upsampling.")


def calculate_psnr(pred, gt, data_range=None):
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    mse = np.mean(np.square(pred - gt))
    if mse == 0:
        return float("inf")
    if data_range is None:
        data_range = gt.max() - gt.min()
    data_range = float(data_range) if data_range and not np.isnan(data_range) else 0.0
    if data_range <= 0:
        data_range = 1.0
    return 20.0 * np.log10(data_range / np.sqrt(mse))


def calculate_relative_l2(pred, gt):
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    diff_norm = np.linalg.norm(pred - gt)
    gt_norm = np.linalg.norm(gt)
    if gt_norm == 0:
        return float("inf") if diff_norm != 0 else 0.0
    return diff_norm / gt_norm


def _ssim_dynamic_range(img, img2, data_range):
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (denominator + np.finfo(np.float64).eps)
    return ssim_map.mean()


def calculate_ssim_flow(pred, gt):
    if cv2 is None:
        raise RuntimeError("cv2 is required to compute SSIM. Please install opencv-python.")

    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)

    if pred.shape != gt.shape:
        raise ValueError(f"Pred and GT shapes differ for SSIM: {pred.shape} vs {gt.shape}")
    if pred.ndim != 3 or pred.shape[2] < 1:
        raise ValueError("SSIM expects HWC inputs.")

    data_min = min(pred.min(), gt.min())
    data_max = max(pred.max(), gt.max())
    data_range = data_max - data_min
    if data_range == 0:
        return 1.0

    ssims = []
    for i in range(pred.shape[2]):
        ssims.append(_ssim_dynamic_range(pred[..., i], gt[..., i], data_range))
    return float(np.mean(ssims))


def _central_divergence(u, v, dx, dy):
    if u.shape[0] < 3 or u.shape[1] < 3:
        raise ValueError("Height and width must be at least 3 to compute divergence.")
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)
    return du_dx + dv_dy


def _central_vorticity(u, v, dx, dy):
    if u.shape[0] < 3 or u.shape[1] < 3:
        raise ValueError("Height and width must be at least 3 to compute vorticity.")
    dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx)
    du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)
    return dv_dx - du_dy


def calculate_rms_divergence(pred, gt, dx, dy):
    if pred.shape[-1] < 2 or gt.shape[-1] < 2:
        raise ValueError("Divergence requires at least two channels (u, v).")
    u_pred, v_pred = pred[..., 0], pred[..., 1]
    u_gt, v_gt = gt[..., 0], gt[..., 1]
    div_pred = _central_divergence(u_pred, v_pred, dx, dy)
    div_gt = _central_divergence(u_gt, v_gt, dx, dy)
    return float(np.sqrt(np.mean((div_pred - div_gt) ** 2)))


def calculate_vorticity_relative_l2(pred, gt, dx, dy):
    if pred.shape[-1] < 2 or gt.shape[-1] < 2:
        raise ValueError("Vorticity requires at least two channels (u, v).")
    u_pred, v_pred = pred[..., 0], pred[..., 1]
    u_gt, v_gt = gt[..., 0], gt[..., 1]
    omega_pred = _central_vorticity(u_pred, v_pred, dx, dy)
    omega_gt = _central_vorticity(u_gt, v_gt, dx, dy)
    diff_norm = np.linalg.norm(omega_pred - omega_gt)
    gt_norm = np.linalg.norm(omega_gt)
    if gt_norm == 0:
        return float("inf") if diff_norm != 0 else 0.0
    return diff_norm / gt_norm


def evaluate_sample(lq, gt, mean, std, scale, method, dx, dy):
    """Evaluate one sample and return overall and per-channel metrics."""
    lq_norm = (lq - mean) / std
    sr_norm = upsample(lq_norm, scale, method)
    sr = sr_norm * std + mean

    h = min(gt.shape[0], sr.shape[0])
    w = min(gt.shape[1], sr.shape[1])
    c = min(gt.shape[2], sr.shape[2])
    gt = gt[:h, :w, :c]
    sr = sr[:h, :w, :c]

    diff = sr - gt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    psnr = float(calculate_psnr(sr, gt))
    rel_l2 = float(calculate_relative_l2(sr, gt))
    ssim_flow = float(calculate_ssim_flow(sr, gt))
    rms_div = float(calculate_rms_divergence(sr, gt, dx, dy))
    vort_rel_l2 = float(calculate_vorticity_relative_l2(sr, gt, dx, dy))

    channel_mae = np.mean(np.abs(diff), axis=(0, 1))
    channel_rmse = np.sqrt(np.mean(np.square(diff), axis=(0, 1)))
    channel_psnr = np.array([calculate_psnr(sr[..., i], gt[..., i]) for i in range(c)], dtype=np.float64)

    return {
        "mae": mae,
        "rmse": rmse,
        "psnr": psnr,
        "relative_l2": rel_l2,
        "ssim_flow": ssim_flow,
        "rms_divergence": rms_div,
        "vorticity_rel_l2": vort_rel_l2,
        "channel_mae": channel_mae,
        "channel_rmse": channel_rmse,
        "channel_psnr": channel_psnr,
    }


def aggregate_metrics(results):
    overall = {
        "mae": float(np.mean([m["mae"] for m in results])),
        "rmse": float(np.mean([m["rmse"] for m in results])),
        "psnr": float(np.mean([m["psnr"] for m in results])),
        "relative_l2": float(np.mean([m["relative_l2"] for m in results])),
        "ssim_flow": float(np.mean([m["ssim_flow"] for m in results])),
        "rms_divergence": float(np.mean([m["rms_divergence"] for m in results])),
        "vorticity_rel_l2": float(np.mean([m["vorticity_rel_l2"] for m in results])),
    }
    channel_mae = np.stack([m["channel_mae"] for m in results], axis=0)
    channel_rmse = np.stack([m["channel_rmse"] for m in results], axis=0)
    channel_psnr = np.stack([m["channel_psnr"] for m in results], axis=0)
    channel = {
        "mae": np.mean(channel_mae, axis=0),
        "rmse": np.mean(channel_rmse, axis=0),
        "psnr": np.mean(channel_psnr, axis=0),
    }
    return {"overall": overall, "channel": channel}


def format_channels(values, names):
    parts = []
    for name, val in zip(names, values):
        if np.isfinite(val):
            parts.append(f"{name}: {val:.6f}")
        else:
            parts.append(f"{name}: inf")
    return ", ".join(parts)


def evaluate_dataset(lq_path, gt_path, stats_path, data_key, scale, method, dx, dy, start_idx=0, end_idx=None):
    mean, std = load_or_compute_stats(stats_path, gt_path, data_key)

    with h5py.File(gt_path, "r") as f_gt, h5py.File(lq_path, "r") as f_lq:
        if data_key not in f_gt or data_key not in f_lq:
            raise KeyError(f"Key '{data_key}' not found in the provided H5 files.")
        gt_ds = f_gt[data_key]
        lq_ds = f_lq[data_key]
        if gt_ds.shape[0] != lq_ds.shape[0]:
            raise ValueError(f"GT and LQ sample counts differ: {gt_ds.shape[0]} vs {lq_ds.shape[0]}.")
        num_samples = gt_ds.shape[0]
        start_idx = max(0, min(start_idx, num_samples))
        if end_idx is None:
            end_idx = num_samples
        else:
            end_idx = max(0, min(end_idx, num_samples))
        if end_idx <= start_idx:
            raise ValueError(f"No samples to evaluate in range [{start_idx}, {end_idx}).")
        channels = gt_ds.shape[-1]
        if mean.shape[-1] != channels or std.shape[-1] != channels:
            raise ValueError(
                f"Stats channel count ({mean.shape[-1]}) does not match dataset channels ({channels})."
            )

        results = []
        for idx in range(start_idx, end_idx):
            gt = np.asarray(gt_ds[idx], dtype=np.float32)
            lq = np.asarray(lq_ds[idx], dtype=np.float32)
            results.append(evaluate_sample(lq, gt, mean, std, scale, method, dx, dy))

    if not results:
        raise ValueError("No samples were loaded from the provided H5 files.")

    aggregated = aggregate_metrics(results)
    aggregated["count"] = len(results)
    aggregated["channels"] = channels
    aggregated["start_idx"] = start_idx
    aggregated["end_idx"] = end_idx
    return aggregated


def detect_grid_spacing(gt_path):
    """Infer grid spacing from the GT filename suffix.

    Matches known suffixes: cu -> 0.01, zhong -> 0.005, xi -> 0.0025, chao -> 0.00125.
    Returns (dx, dy) or (None, None) if no match is found.
    """

    mapping = {
        "cu": 0.01,
        "zhong": 0.005,
        "xi": 0.0025,
        "chao": 0.00125,
    }
    name = Path(gt_path).stem.lower()
    suffix = name.split("_")[-1]

    if suffix in mapping:
        spacing = mapping[suffix]
        return spacing, spacing

    for key, spacing in mapping.items():
        if key in name:
            return spacing, spacing

    return None, None


class Tee:
    """Simple stdout tee to mirror prints to a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    lq_path = resolve_path(args.lq, repo_root)
    gt_path = resolve_path(args.gt, repo_root)
    stats_path = resolve_path(args.stats, repo_root)
    log_dir = resolve_path(args.log_dir, repo_root)
    log_dir.mkdir(parents=True, exist_ok=True)
    # Extract dataset name (e.g., "data1" from "data1_chao.h5")
    gt_stem = Path(gt_path).stem
    gt_parts = gt_stem.split("_")
    dataset_name = gt_parts[0] if len(gt_parts) >= 2 else gt_stem
    gt_suffix = gt_parts[-1] if len(gt_parts) >= 2 else ""
    # Build index range string
    start_str = str(args.start_idx) if args.start_idx else "0"
    end_str = str(args.end_idx) if args.end_idx else "all"
    idx_range = f"{start_str}-{end_str}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{dataset_name}_{gt_suffix}_{args.method}_{args.scale}x_{idx_range}_{timestamp}.txt"

    user_dx = args.dx is not None
    user_dy = args.dy is not None
    detected_dx, detected_dy = detect_grid_spacing(gt_path)
    dx = args.dx if user_dx else detected_dx
    dy = args.dy if user_dy else detected_dy
    if dx is None:
        dx = 0.01 / args.scale
    if dy is None:
        dy = 0.01 / args.scale

    with log_path.open("w", encoding="utf-8") as log_file:
        tee = Tee(sys.stdout, log_file)
        original_stdout = sys.stdout
        sys.stdout = tee
        try:
            print(f"Command-line arguments: {vars(args)}")
            if user_dx or user_dy:
                if detected_dx is not None and detected_dy is not None:
                    detected_msg = f"Auto-detected from '{Path(gt_path).name}': dx={detected_dx}, dy={detected_dy}"
                else:
                    detected_msg = f"No grid spacing auto-detected from '{Path(gt_path).name}'."
                print(f"Using user-specified grid spacing: dx={dx}, dy={dy}. {detected_msg}")
            elif detected_dx is not None and detected_dy is not None:
                print(f"Auto-detected grid spacing from '{Path(gt_path).name}': dx={detected_dx}, dy={detected_dy}")
            else:
                print(f"No grid spacing detected from '{Path(gt_path).name}', falling back to defaults: dx={dx}, dy={dy}")
            print(f"Resolved paths -> LQ: {lq_path}, GT: {gt_path}, Stats: {stats_path}")
            print(f"Log file: {log_path}")

            if not lq_path.exists():
                print(f"LQ file not found: {lq_path}")
                sys.exit(1)
            if not gt_path.exists():
                print(f"GT file not found: {gt_path}")
                sys.exit(1)

            results = evaluate_dataset(
                lq_path,
                gt_path,
                stats_path,
                args.key,
                args.scale,
                args.method,
                dx,
                dy,
                start_idx=args.start_idx,
                end_idx=args.end_idx,
            )

            channel_names = ["u", "v", "p"] if results["channels"] == 3 else [f"c{i}" for i in range(results["channels"])]

            print(f"{args.method.capitalize()} x{args.scale} baseline on {lq_path} vs {gt_path}")
            print(f"Interpolation method: {args.method}")
            print(f"Grid spacing: dx={dx}, dy={dy}")
            print(f"Samples: {results['count']} (indices {results['start_idx']} to {results['end_idx']})")
            print("Overall (physical units):")
            print(f"  MAE : {results['overall']['mae']:.6f}")
            print(f"  RMSE: {results['overall']['rmse']:.6f}")
            print(f"  PSNR: {results['overall']['psnr']:.6f} dB")
            print(f"  Relative L2        : {results['overall']['relative_l2']:.6f}")
            print(f"  SSIM (flow, cv2)   : {results['overall']['ssim_flow']:.6f}")
            print(f"  RMS divergence     : {results['overall']['rms_divergence']:.6f}")
            print(f"  Vorticity rel. L2  : {results['overall']['vorticity_rel_l2']:.6f}")
            print("Per-channel (u, v, p):")
            print(f"  MAE : {format_channels(results['channel']['mae'], channel_names)}")
            print(f"  RMSE: {format_channels(results['channel']['rmse'], channel_names)}")
            print(f"  PSNR: {format_channels(results['channel']['psnr'], channel_names)} dB")
        finally:
            sys.stdout = original_stdout


if __name__ == "__main__":
    main()
