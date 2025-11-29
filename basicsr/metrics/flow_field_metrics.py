import cv2
import numpy as np

from basicsr.utils.registry import METRIC_REGISTRY


def _prepare_flow_images(img, img2, crop_border):
    """Validate shapes, optionally crop, and cast to float64."""

    assert img.shape == img2.shape, (f'Image shapes are different: {img.shape}, {img2.shape}.')
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError('Input images must be HWC with three channels for (u, v, p).')

    if crop_border != 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    return img.astype(np.float64), img2.astype(np.float64)


def _ssim_dynamic_range(img, img2, data_range):
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    c1 = (0.01 * data_range)**2
    c2 = (0.03 * data_range)**2

    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (denominator + np.finfo(np.float64).eps)
    return ssim_map.mean()


def _central_divergence(u, v, dx, dy):
    if u.shape[0] < 3 or u.shape[1] < 3:
        raise ValueError('Height and width must be at least 3 to compute central differences.')

    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)
    return du_dx + dv_dy


def _central_vorticity(u, v, dx, dy):
    if u.shape[0] < 3 or u.shape[1] < 3:
        raise ValueError('Height and width must be at least 3 to compute central differences.')

    dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx)
    du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)
    return dv_dx - du_dy


@METRIC_REGISTRY.register()
def calculate_relative_l2(img, img2, crop_border=0, **kwargs):
    """Relative L2 error: ||pred-gt||_2 / ||gt||_2."""

    img, img2 = _prepare_flow_images(img, img2, crop_border)
    diff_norm = np.linalg.norm(img - img2)
    gt_norm = np.linalg.norm(img2)

    if gt_norm == 0:
        return float('inf') if diff_norm != 0 else 0.0
    return diff_norm / gt_norm


@METRIC_REGISTRY.register()
def calculate_rmse(img, img2, crop_border=0, **kwargs):
    """Root mean squared error for flow fields."""

    img, img2 = _prepare_flow_images(img, img2, crop_border)
    return float(np.sqrt(np.mean((img - img2)**2)))


@METRIC_REGISTRY.register()
def calculate_ssim_flow(img, img2, crop_border=0, **kwargs):
    """Flow-field SSIM that adapts to arbitrary value ranges."""

    img, img2 = _prepare_flow_images(img, img2, crop_border)

    data_min = min(img.min(), img2.min())
    data_max = max(img.max(), img2.max())
    data_range = data_max - data_min

    if data_range == 0:
        return 1.0

    ssims = []
    for i in range(img.shape[2]):
        ssims.append(_ssim_dynamic_range(img[..., i], img2[..., i], data_range))
    return float(np.mean(ssims))


@METRIC_REGISTRY.register()
def calculate_rms_divergence(img, img2, crop_border=0, dx=0.00125, dy=0.00125, **kwargs):
    """RMS error of divergence computed with central differences."""

    img, img2 = _prepare_flow_images(img, img2, crop_border)
    u_pred, v_pred = img[..., 0], img[..., 1]
    u_gt, v_gt = img2[..., 0], img2[..., 1]

    div_pred = _central_divergence(u_pred, v_pred, dx, dy)
    div_gt = _central_divergence(u_gt, v_gt, dx, dy)
    return float(np.sqrt(np.mean((div_pred - div_gt)**2)))


@METRIC_REGISTRY.register()
def calculate_vorticity_relative_l2(img, img2, crop_border=0, dx=0.00125, dy=0.00125, **kwargs):
    """Relative L2 error of the vorticity field."""

    img, img2 = _prepare_flow_images(img, img2, crop_border)
    u_pred, v_pred = img[..., 0], img[..., 1]
    u_gt, v_gt = img2[..., 0], img2[..., 1]

    omega_pred = _central_vorticity(u_pred, v_pred, dx, dy)
    omega_gt = _central_vorticity(u_gt, v_gt, dx, dy)

    diff_norm = np.linalg.norm(omega_pred - omega_gt)
    gt_norm = np.linalg.norm(omega_gt)

    if gt_norm == 0:
        return float('inf') if diff_norm != 0 else 0.0
    return diff_norm / gt_norm
