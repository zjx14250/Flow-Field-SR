import math
from typing import Tuple

import torch
import torch.nn.functional as F


def pad_to_power_of_k(inputs: torch.Tensor, fill_value: float, k: int = 2) -> torch.Tensor:
    """Pad a (B, C, H, W) tensor so H and W become the same power-of-k.

    The input is padded on the bottom and right with ``fill_value``. If H and W
    are already the same power-of-k, the original tensor is returned.

    Args:
        inputs (Tensor): Input tensor with shape (B, C, H, W).
        fill_value (float): Constant value used for padding.
        k (int): Power base. Typically 2 for quadtree.

    Returns:
        Tensor: Padded tensor with shape (B, C, H_pad, W_pad).
    """

    def next_power_of_k(x: int, base: int) -> int:
        return int(base ** math.ceil(math.log(x, base)))

    if inputs.dim() != 4:
        raise ValueError(f'Expected inputs with shape (B, C, H, W), but got {inputs.shape}')

    _, _, h, w = inputs.shape
    target_h = next_power_of_k(h, k)
    target_w = next_power_of_k(w, k)
    target_size = max(target_h, target_w)

    pad_h = target_size - h
    pad_w = target_size - w
    if pad_h == 0 and pad_w == 0:
        return inputs

    padding = (0, pad_w, 0, pad_h)  # (pad_left, pad_right, pad_top, pad_bottom)
    return F.pad(inputs, padding, mode='constant', value=fill_value)


def unified_condition_patches(
    regions: torch.Tensor,
    nonzero_ratio_threshold: float,
    min_size: int,
    max_size: int,
    common_refine_threshold: float = 4.0,
    integral_refine_threshold: float = 0.1,
    vorticity_threshold: float = 0.5,
    momentum_threshold: float = 0.5,
    shear_threshold: float = 0.5,
    condition_type: str = 'grad'
) -> torch.Tensor:
    """Decide whether to refine, keep, or prune patches based on flow statistics.

    Args:
        regions (Tensor): Patch tensor with shape (N, C, H, W). The first two
            channels are treated as a 2D velocity field (u, v).
        nonzero_ratio_threshold (float): Minimum ratio of non-zero pixels to
            keep a region without refinement.
        min_size (int): Minimum region size allowed during partition.
        max_size (int): Maximum region size that is not forcibly subdivided.
        common_refine_threshold (float): Multiplier on the mean gradient for the
            common gradient-based refinement condition.
        integral_refine_threshold (float): Top-ratio threshold for gradient
            magnitudes that triggers refinement.
        vorticity_threshold (float): Vorticity magnitude threshold (kept for
            compatibility with the original logic).
        momentum_threshold (float): Momentum magnitude threshold.
        shear_threshold (float): Shear strength threshold.
        condition_type (str): Currently only ``'grad'`` is supported.

    Returns:
        Tensor: A tensor of shape (N,) with values in ``{-1, 1, 2}``.
            - ``-1``: Force subdivide and do not save this level.
            - ``1``: Subdivide and save children.
            - ``2``: Subdivide once, save children, but do not continue deeper.
    """
    if regions.dim() != 4:
        raise ValueError(f'Expected regions with shape (N, C, H, W), but got {regions.shape}')

    num_patches, _, height, width = regions.shape
    device = regions.device

    # Early decisions based on current patch size.
    if height > max_size or width > max_size:
        return torch.full((num_patches,), -1, dtype=torch.int64, device=device)
    if height == max_size and width == max_size:
        return torch.ones((num_patches,), dtype=torch.int64, device=device)
    if height < min_size or width < min_size:
        return torch.full((num_patches,), 2, dtype=torch.int64, device=device)

    results = torch.full((num_patches,), 2, dtype=torch.int64, device=device)

    non_zero_mask = torch.any(regions != 0, dim=1)
    non_zero_counts = non_zero_mask.sum(dim=(1, 2))
    total_elements = float(height * width)

    valid_mask = results == 2
    if not valid_mask.any():
        return results

    nonzero_ratio = non_zero_counts[valid_mask] / total_elements

    # Velocity components
    if regions.shape[1] < 2:
        raise ValueError('unified_condition_patches expects at least two channels (u, v).')
    u = regions[valid_mask, 0]
    v = regions[valid_mask, 1]

    du_dx = torch.gradient(u, dim=2)[0]
    du_dy = torch.gradient(u, dim=1)[0]
    dv_dx = torch.gradient(v, dim=2)[0]
    dv_dy = torch.gradient(v, dim=1)[0]

    gradients_u = torch.sqrt(du_dx ** 2 + du_dy ** 2)
    gradients_v = torch.sqrt(dv_dx ** 2 + dv_dy ** 2)
    gradients_norm = torch.sqrt(gradients_u ** 2 + gradients_v ** 2)
    gradients = gradients_norm.mean(dim=(1, 2))

    avg_gradient = gradients.mean()
    common_condition = gradients > (avg_gradient * common_refine_threshold)

    sorted_gradients = torch.sort(gradients).values
    threshold_index = int(len(sorted_gradients) * (1 - integral_refine_threshold))
    threshold_index = min(max(threshold_index, 0), len(sorted_gradients) - 1)
    integral_condition = gradients >= sorted_gradients[threshold_index]

    vorticity = dv_dx - du_dy
    vorticity_magnitude = torch.abs(vorticity).mean(dim=(1, 2))
    vorticity_condition = vorticity_magnitude > vorticity_threshold * 0.5

    momentum_x = u.sum(dim=(1, 2))
    momentum_y = v.sum(dim=(1, 2))
    momentum_magnitude = torch.sqrt(momentum_x ** 2 + momentum_y ** 2)
    avg_momentum = momentum_magnitude.mean()
    momentum_condition = momentum_magnitude > avg_momentum * momentum_threshold * 9

    shear_strength = torch.abs(du_dy - dv_dx)
    kh_instability_condition = (shear_strength > shear_threshold).flatten(1).any(dim=1)

    ratio_condition = nonzero_ratio <= nonzero_ratio_threshold

    if condition_type == 'grad':
        condition_result = ratio_condition | integral_condition | common_condition
        # Optional dynamics-based cues (kept for parity with the original implementation)
        condition_result = condition_result | vorticity_condition | momentum_condition | kh_instability_condition
    else:
        raise ValueError(f'Invalid condition type: {condition_type}')

    results[valid_mask] = torch.where(condition_result, torch.ones_like(condition_result, dtype=torch.int64), 2)
    return results


def quadtree_partition(
    inputs: torch.Tensor,
    nonzero_ratio_threshold: float = 0.99,
    k: int = 2,
    min_size: int = 1,
    max_size: int = 4,
    common_refine_threshold: float = 0.4,
    integral_refine_threshold: float = 0.1,
    vorticity_threshold: float = 0.5,
    momentum_threshold: float = 0.5,
    shear_threshold: float = 0.5,
    condition_type: str = 'grad'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run quadtree (k-ary) partitioning for a single sample.

    Args:
        inputs (Tensor): Input tensor with shape (1, C, H, W). The first two
            channels are treated as a velocity field used by the refinement
            condition.
        nonzero_ratio_threshold (float): Non-zero ratio threshold passed to
            :func:`unified_condition_patches`.
        k (int): Branching factor (2 for quadtree).
        min_size (int): Minimum patch size.
        max_size (int): Maximum patch size before forced subdivision.
        common_refine_threshold (float): Gradient-based refinement multiplier.
        integral_refine_threshold (float): Integral gradient threshold ratio.
        vorticity_threshold (float): Vorticity threshold.
        momentum_threshold (float): Momentum threshold.
        shear_threshold (float): Shear threshold.
        condition_type (str): Condition type for refinement, ``'grad'`` only.

    Returns:
        Tuple[Tensor, Tensor]: ``(patches, depths)``, where ``patches`` has
        shape (N, k, k, C + 2) containing averaged patch values and their
        top-left ``(x, y)`` positions, and ``depths`` has shape (N,) storing
        the depth metadata for each patch set.
    """
    if inputs.dim() != 4:
        raise ValueError(f'Expected inputs with shape (B, C, H, W), but got {inputs.shape}')
    if inputs.size(0) != 1:
        raise ValueError('quadtree_partition is simplified for single-sample inputs (B=1).')

    img = inputs[0]
    device = img.device
    _, h, w = img.shape

    cur_regions_index = torch.tensor([[0, 0, h - 1, w - 1]], dtype=torch.long, device=device)

    patches_final = []
    depths_final = []
    depth = 0

    def _gather_regions(data: torch.Tensor, x1: torch.Tensor, y1: torch.Tensor, x2: torch.Tensor,
                        y2: torch.Tensor) -> torch.Tensor:
        """Gather regions into a tensor of shape (N, C, h, w)."""
        h_sub = (x2[0] - x1[0] + 1).item()
        w_sub = (y2[0] - y1[0] + 1).item()
        n = x1.shape[0]

        rows = torch.arange(h_sub, device=device).unsqueeze(0).expand(n, -1) + x1.unsqueeze(1)
        cols = torch.arange(w_sub, device=device).unsqueeze(0).expand(n, -1) + y1.unsqueeze(1)

        grid_rows = rows.unsqueeze(2).expand(n, h_sub, w_sub)
        grid_cols = cols.unsqueeze(1).expand(n, h_sub, w_sub)

        regions = data[:, grid_rows, grid_cols]  # (C, N, h_sub, w_sub)
        return regions.permute(1, 0, 2, 3).contiguous()  # (N, C, h_sub, w_sub)

    while cur_regions_index.shape[0] > 0:
        x1s, y1s, x2s, y2s = (cur_regions_index[:, 0], cur_regions_index[:, 1],
                              cur_regions_index[:, 2], cur_regions_index[:, 3])
        h_cur = (x2s[0] - x1s[0] + 1).item()
        w_cur = (y2s[0] - y1s[0] + 1).item()
        h_sub = h_cur // k
        w_sub = w_cur // k

        if h_sub <= 0 or w_sub <= 0 or h_cur < min_size or w_cur < min_size:
            break

        cur_regions = _gather_regions(img, x1s, y1s, x2s, y2s)
        con_res = unified_condition_patches(
            cur_regions,
            nonzero_ratio_threshold=nonzero_ratio_threshold,
            min_size=min_size,
            max_size=max_size,
            common_refine_threshold=common_refine_threshold,
            integral_refine_threshold=integral_refine_threshold,
            vorticity_threshold=vorticity_threshold,
            momentum_threshold=momentum_threshold,
            shear_threshold=shear_threshold,
            condition_type=condition_type)

        mask = (con_res == 1) | (con_res == -1) | (con_res == 2)
        if not mask.any():
            break

        con_res = con_res[mask]
        to_subdivide_regions_index = cur_regions_index[mask]
        subdivide_num = to_subdivide_regions_index.shape[0]

        row_offsets = torch.arange(k, device=device).view(1, k, 1) * h_sub
        col_offsets = torch.arange(k, device=device).view(1, 1, k) * w_sub

        x1_sub = to_subdivide_regions_index[:, 0].view(-1, 1, 1) + row_offsets
        y1_sub = to_subdivide_regions_index[:, 1].view(-1, 1, 1) + col_offsets

        x2_sub = x1_sub + h_sub - 1
        y2_sub = y1_sub + w_sub - 1

        x1_sub = x1_sub.expand(-1, k, k).reshape(subdivide_num, k * k)
        y1_sub = y1_sub.expand(-1, k, k).reshape(subdivide_num, k * k)
        x2_sub = x2_sub.expand(-1, k, k).reshape(subdivide_num, k * k)
        y2_sub = y2_sub.expand(-1, k, k).reshape(subdivide_num, k * k)

        subdivided_regions_index = torch.stack([x1_sub, y1_sub, x2_sub, y2_sub], dim=-1)

        next_loop_regions_index = subdivided_regions_index[(con_res == 1) | (con_res == -1)]
        cur_regions_index = next_loop_regions_index.reshape(-1, 4)

        subdivide_save_regions_index = subdivided_regions_index[(con_res == 1) | (con_res == 2)]
        subdivide_save_num = subdivide_save_regions_index.shape[0]
        if subdivide_save_num == 0:
            continue

        subdivide_save_regions_index = subdivide_save_regions_index.reshape(-1, 4)
        regions_tensor = _gather_regions(
            img,
            subdivide_save_regions_index[:, 0],
            subdivide_save_regions_index[:, 1],
            subdivide_save_regions_index[:, 2],
            subdivide_save_regions_index[:, 3],
        )  # (save_num * k*k, C, h_sub, w_sub)

        patch_values = regions_tensor.mean(dim=(2, 3))  # (save_num * k*k, C)
        patch_values = patch_values.view(subdivide_save_num, k, k, -1)

        subdivide_save_regions_index = subdivide_save_regions_index.view(subdivide_save_num, k, k, 4)
        x1_pos = subdivide_save_regions_index[..., 0].to(patch_values.dtype)
        y1_pos = subdivide_save_regions_index[..., 1].to(patch_values.dtype)
        patch_with_pos = torch.cat([patch_values, x1_pos.unsqueeze(-1), y1_pos.unsqueeze(-1)], dim=-1)

        patches_final.append(patch_with_pos)
        depths_final.append(torch.full((subdivide_save_num,), depth, dtype=torch.int64, device=device))
        depth += 1

    if len(patches_final) == 0:
        c = inputs.size(1)
        empty_patches = torch.empty((0, k, k, c + 2), device=device)
        empty_depths = torch.empty((0,), dtype=torch.int64, device=device)
        return empty_patches, empty_depths

    patches_final = torch.cat(patches_final, dim=0)
    depths_final = torch.cat(depths_final, dim=0)
    return patches_final, depths_final


def reconstruct_image(
    inputs_shape: Tuple[int, int, int],
    patches: torch.Tensor,
    depths: torch.Tensor,
    max_size: int,
    k: int,
    is_residual: bool = False
) -> torch.Tensor:
    """Reconstruct an image from AMR patches.

    Args:
        inputs_shape (Tuple[int, int, int]): Target shape (C, H, W).
        patches (Tensor): Patch tensor with shape (N, k, k, C + 2). The last
            two channels store top-left ``(x, y)`` positions.
        depths (Tensor): Depth metadata with shape (N,).
        max_size (int): The base patch size used during partition.
        k (int): Branching factor (2 for quadtree).
        is_residual (bool): If True, add patch values to the existing canvas;
            otherwise overwrite.

    Returns:
        Tensor: Reconstructed image with shape ``inputs_shape`` (C, H, W).
    """
    c, h, w = inputs_shape
    device = patches.device

    if patches.numel() == 0:
        return torch.full((c, h, w), float('nan'), device=device)

    data = patches[..., :-2]
    positions = patches[..., -2:]

    output = torch.zeros((c, h, w), device=device) if is_residual else torch.full((c, h, w), float('nan'), device=device)

    for depth in sorted(torch.unique(depths).tolist()):
        depth_mask = depths == depth
        cur_data = data[depth_mask]  # (N, k, k, C)
        if cur_data.numel() == 0:
            continue

        channels = cur_data.shape[-1]
        cur_data = cur_data.reshape(-1, channels)  # (N*k*k, C)

        cur_x = positions[depth_mask, ..., 0].reshape(-1).long()
        cur_y = positions[depth_mask, ..., 1].reshape(-1).long()

        cell_size = max_size // (k ** (int(depth) + 1))
        offset = torch.arange(cell_size, device=device)
        dx, dy = torch.meshgrid(offset, offset)
        dx = dx.reshape(-1)
        dy = dy.reshape(-1)

        full_x = (cur_x[:, None] + dx).reshape(-1)
        full_y = (cur_y[:, None] + dy).reshape(-1)

        values = cur_data.repeat_interleave(cell_size * cell_size, dim=0)  # (num_pixels, C)
        values = values.t()  # (C, num_pixels)

        if is_residual:
            existing = output[:, full_x, full_y]
            existing = torch.where(torch.isnan(existing), torch.zeros_like(existing), existing)
            output[:, full_x, full_y] = existing + values
        else:
            output[:, full_x, full_y] = values

    return output
