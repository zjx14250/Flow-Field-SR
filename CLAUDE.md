# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

BasicSR is a PyTorch-based open-source image and video restoration toolbox supporting super-resolution, denoising, deblurring, and JPEG artifact removal. It powers projects like Real-ESRGAN and GFPGAN.

## Common Commands

### Installation (Development)
```bash
pip install -r requirements.txt
python setup.py develop

# With CUDA extensions (optional, for dcn/StyleGAN ops)
BASICSR_EXT=True python setup.py develop
```

### Training
```bash
# Single GPU
PYTHONPATH="./:${PYTHONPATH}" python basicsr/train.py -opt options/train/<model>/<config>.yml

# Multi-GPU (e.g., 4 GPUs)
./scripts/dist_train.sh 4 options/train/<model>/<config>.yml

# Resume training (auto-find latest checkpoint)
PYTHONPATH="./:${PYTHONPATH}" python basicsr/train.py -opt options/train/<model>/<config>.yml --auto_resume
```

### Testing
```bash
# Single GPU
PYTHONPATH="./:${PYTHONPATH}" python basicsr/test.py -opt options/test/<model>/<config>.yml

# Multi-GPU
./scripts/dist_test.sh 4 options/test/<model>/<config>.yml
```

### Running Tests
```bash
pytest tests/
# or single test file
pytest tests/test_archs/test_srresnet_arch.py
```

### Debug Mode
Add "debug" to experiment name (e.g., `debug_SwinIR_SRx4`) to enable:
- Verbose logging per iteration
- Disable tensorboard/wandb
- Faster iteration for debugging

### Linting
```bash
flake8 --config=setup.cfg basicsr/
yapf -i -r basicsr/  # auto-format
isort basicsr/  # sort imports
```

## Architecture

The codebase uses **dynamic instantiation** via `importlib` - classes are auto-discovered and loaded by name from config files:

| Module | File Suffix | Location | Example |
|--------|-------------|----------|---------|
| Dataset | `_dataset.py` | `basicsr/data/` | `paired_image_dataset.py` |
| Model | `_model.py` | `basicsr/models/` | `sr_model.py` |
| Architecture | `_arch.py` | `basicsr/archs/` | `srresnet_arch.py` |

To add a new component:
1. Create file with correct suffix (auto-scanned)
2. Decorate class with appropriate registry: `@ARCH_REGISTRY.register()`, `@MODEL_REGISTRY.register()`, `@DATASET_REGISTRY.register()`, `@LOSS_REGISTRY.register()`, `@METRIC_REGISTRY.register()`
3. Registry module: `basicsr/utils/registry.py`

### Key Directories
- `basicsr/` - Main package (archs, data, losses, metrics, models, ops, utils)
- `options/` - YAML configs for train/test (`options/train/`, `options/test/`)
- `inference/` - Inference scripts for specific models
- `scripts/` - Data preparation, metrics, model conversion utilities

### Config System
- YAML-based configuration in `options/`
- Adding "debug" to experiment name enables debug mode (more logging, no tensorboard/wandb)
- Loss items should start with `l_` prefix for proper tensorboard grouping

### CUDA Extensions
- Optional C++ extensions in `basicsr/ops/` (dcn, fused_act, upfirdn2d)
- Compile at install: `BASICSR_EXT=True`
- JIT compile at runtime: `BASICSR_JIT=True python ...`
- For torchvision >= 0.9.0, deformable convolution uses `torchvision.ops.deform_conv2d`

## Code Style
- Max line length: 120 characters
- Uses yapf (PEP8 based), isort, flake8
- Pre-commit hooks configured in `.pre-commit-config.yaml`

## Flow Field (2D CFD) Data Support

This repository supports 2D flow field super-resolution in addition to natural images.

### Key Differences from Natural Images
| Aspect | Natural Images | Flow Field Data |
|--------|---------------|-----------------|
| Input Channels | RGB (3) | u, v, p (3) - velocity + pressure |
| Output Channels | RGB (3) | **u, v (2)** - velocity only |
| Value Range | [0, 255] or [0, 1] | Arbitrary (normalized to ~±1) |
| Mean Subtraction | ImageNet RGB mean | **Disabled** (`use_rgb_mean: false`) |
| Data Format | PNG/JPG files | H5 files (N, H, W, C) |
| Metrics | PSNR, SSIM | Relative L2, RMSE, Divergence, Vorticity |
| Data Augmentation | hflip, rotation | **Disabled** (physical directionality) |

### Data Augmentation for Flow Fields

**禁用所有数据增强**：流场数据具有物理方向性，不适用图像增强技术。

```yaml
datasets:
  train:
    use_hflip: false  # 禁用水平翻转 - 流场速度方向有物理意义
    use_rot: false    # 禁用旋转 - 数据非正方形且有物理方向
```

原因：
- **水平翻转**：会反转速度分量 u 的方向，破坏物理一致性
- **旋转**：会混合 u, v 分量，且数据非正方形 (10×25)
- 流场数据的物理约束（如散度为零）在翻转/旋转后可能不再成立

### Default Channel Configuration for 2D Flow Fields

**Input: 3 channels (u, v, p) → Output: 2 channels (u, v)**

This is the default configuration for 2D flow field super-resolution:
- **Input (LQ)**: All 3 channels (u, v, p) - pressure provides useful context
- **Output (SR)**: Only 2 channels (u, v) - velocity components for physical metrics
- **GT**: Only 2 channels (u, v) - selected via `gt_channels: [0, 1]`

Rationale:
- Divergence and vorticity metrics only require velocity (u, v)
- Pressure field (p) can be reconstructed from velocity via Poisson equation if needed
- Reduces model output parameters while retaining input context

Dataset config:
```yaml
datasets:
  train:
    type: H5PairedDataset
    gt_channels: [0, 1]  # Select u, v channels for GT (output target)
    # LQ automatically uses all 3 channels as input
```

Network config:
```yaml
network_g:
  type: SwinIR
  in_chans: 3      # Input: u, v, p
  num_out_ch: 2    # Output: u, v only
```

### Checklist for Adding New Architectures
When adding a new model architecture that may be used for flow field data:

1. **Support `in_chans` and `num_out_ch` parameters** for asymmetric input/output:
   ```python
   def __init__(self, in_chans=3, num_out_ch=None, ...):
       num_out_ch = num_out_ch if num_out_ch is not None else in_chans
       # Use in_chans for input layers, num_out_ch for output layers
   ```

2. **Add `use_rgb_mean` parameter** (default `True` for backward compatibility):
   ```python
   def __init__(self, ..., use_rgb_mean=True, **kwargs):
       if use_rgb_mean and in_chans == 3:
           rgb_mean = (0.4488, 0.4371, 0.4040)
           self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
       else:
           self.mean = torch.zeros(1, 1, 1, 1)
   ```

3. **Set `img_range: 1.`** for normalized flow data (not 255)

4. **Create H5 config variants** in `options/train/<Model>/` with:
   ```yaml
   network_g:
     in_chans: 3        # Input: u, v, p
     num_out_ch: 2      # Output: u, v only
     use_rgb_mean: false
     img_range: 1.
   ```

5. **Use flow-specific metrics** in validation with correct `better` direction (6 standard metrics):
   ```yaml
   metrics:
     psnr:
       type: calculate_psnr
       crop_border: 0
       test_y_channel: false  # 流场数据不转换 Y 通道
       # better: higher (default)
     relative_l2:
       type: calculate_relative_l2
       crop_border: 0
       better: lower    # REQUIRED: error metric, lower is better
     rmse:
       type: calculate_rmse
       crop_border: 0
       better: lower    # REQUIRED: error metric, lower is better
     ssim:
       type: calculate_ssim_flow
       crop_border: 0
       # better: higher (default, no need to specify)
     rms_div:
       # Absolute divergence RMS (physical constraint): RMS(div_pred) → 0 for incompressible flow
       type: calculate_rms_divergence
       crop_border: 0
       dx: 0.00125  # grid spacing
       dy: 0.00125
       better: lower    # 物理约束：不可压缩流 div→0
     vort_l2:
       type: calculate_vorticity_relative_l2
       crop_border: 0
       dx: 0.00125
       dy: 0.00125
       better: lower    # REQUIRED: error metric, lower is better
   ```

   **六个标准评价指标说明**:
   | 指标 | 类型 | better | 说明 |
   |------|------|--------|------|
   | psnr | calculate_psnr | higher | 峰值信噪比，越高越好 |
   | relative_l2 | calculate_relative_l2 | lower | 相对 L2 误差，越低越好 |
   | rmse | calculate_rmse | lower | 均方根误差，越低越好 |
   | ssim | calculate_ssim_flow | higher | 结构相似性，越高越好 |
   | rms_div | calculate_rms_divergence | lower | 散度 RMS，物理约束 |
   | vort_l2 | calculate_vorticity_relative_l2 | lower | 涡度相对误差，越低越好 |

   > **⚠️ IMPORTANT**: The `better` parameter controls how BasicSR tracks the "Best" metric value during training. Default is `higher`, which is WRONG for error-based metrics. Without `better: lower`, the training log will incorrectly report increasing errors as "Best". See `basicsr/models/base_model.py:60`.

6. **Enable `denormalize_metrics: true`** for physical-space metric calculation:
   ```yaml
   val:
     val_freq: 2500
     save_img: false
     denormalize_metrics: true  # IMPORTANT: calculate metrics in physical space
   ```

   > **⚠️ CRITICAL**: Without `denormalize_metrics: true`, validation metrics are computed in **normalized space** (after z-score normalization), while `scripts/test_bicubic_h5.py` computes metrics in **physical space** (original units). This causes:
   > - RMSE values differ by orders of magnitude (not comparable)
   > - Divergence/Vorticity metrics are in different units
   > - Only Relative L2 is scale-invariant and comparable
   >
   > With `denormalize_metrics: true`, `FlowSRModel.nondist_validation()` will denormalize outputs using dataset mean/std before computing metrics. See `basicsr/models/flow_sr_model.py:21-38`.

7. **Use `FlowSRModel`** for correct metric calculation:
   ```yaml
   model_type: FlowSRModel
   ```

   > **⚠️ CRITICAL**: The default `SRModel` uses `tensor2img()` which clamps data to [0,1] and converts to uint8. This completely corrupts flow field metrics:
   > - RMSE is inflated ~100x (due to 255 scaling)
   > - Negative values are lost (clamp to 0)
   > - Divergence/vorticity calculations fail (uint8 quantization)
   >
   > `FlowSRModel` overrides `nondist_validation()` to keep data as float64 numpy arrays without clamp/uint8 conversion.

### Flow Field Dataset Hierarchy
| Resolution | Suffix | Grid Spacing | Scale |
|------------|--------|--------------|-------|
| 10×25 (coarse) | `_cu` | dx=0.01 | base |
| 20×50 (medium) | `_zhong` | dx=0.005 | 2x |
| 40×100 (fine) | `_xi` | dx=0.0025 | 4x |
| 80×200 (super) | `_chao` | dx=0.00125 | 8x |

### Adding New Flow Field Architectures

流场超分只需要一个 `FlowSRModel`，新增架构只需添加 arch 文件：

```
basicsr/
├── archs/
│   ├── swinir_arch.py    # 网络结构（含 window padding）
│   ├── cfat_arch.py      # 网络结构（含 window padding）
│   └── new_arch.py       # 新增架构只需这一个文件
└── models/
    └── flow_sr_model.py  # 所有流场任务共用
```

**添加新架构的步骤：**

1. 创建 `basicsr/archs/xxx_arch.py`，实现网络结构
2. 在 `forward()` 方法内部处理 window padding（参考 SwinIR/CFAT）
3. 配置文件中使用 `model_type: FlowSRModel`

**Window padding 模板**（在 arch 的 `forward()` 中）：
```python
def forward(self, x):
    # ... mean subtraction ...

    # Padding to window_size multiple
    _, _, h, w = x.size()
    mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
    mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
    if mod_pad_h != 0 or mod_pad_w != 0:
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')

    # ... forward pass ...

    # Remove padding
    if mod_pad_h != 0 or mod_pad_w != 0:
        x = x[:, :, :h * self.upscale, :w * self.upscale]

    # ... mean addition ...
    return x
```

配置示例：
```yaml
model_type: FlowSRModel  # 统一使用 FlowSRModel
network_g:
  type: NewArch  # 你的新架构名称
  # ... 其他参数
```

### Dataset Index Range Support

`H5PairedDataset` supports `start_idx` and `end_idx` for time-series splitting:

```yaml
datasets:
  train:
    type: H5PairedDataset
    h5_gt: datasets/data1_chao.h5
    h5_lq: datasets/data1_cu.h5
    start_idx: 0      # Start index (inclusive), default 0
    end_idx: 800      # End index (exclusive), default None (all)
    stat_path: datasets/data1_train_stats.npz
  val:
    type: H5PairedDataset
    h5_gt: datasets/data1_chao.h5
    h5_lq: datasets/data1_cu.h5
    start_idx: 800
    end_idx: 900
    stat_path: datasets/data1_train_stats.npz  # Use train stats!
```

> **Note**: Always use training set statistics for val/test to ensure consistent normalization.

### Multi-Condition Joint Training

Use `H5MultiConditionDataset` for multi-condition experiments:

```yaml
datasets:
  train:
    type: H5MultiConditionDataset
    conditions:
      - name: cond1
        h5_gt: datasets/data1_chao.h5
        h5_lq: datasets/data1_cu.h5
        # start_idx/end_idx optional per condition
      - name: cond2
        h5_gt: datasets/data2_chao.h5
        h5_lq: datasets/data2_cu.h5
    stat_path: datasets/joint_stats.npz
    normalize: true
    phase: train
  val:
    type: H5PairedDataset  # New condition for generalization test
    h5_gt: datasets/data3_chao.h5
    h5_lq: datasets/data3_cu.h5
    stat_path: datasets/joint_stats.npz
```

### Statistics Computation Script

```bash
# Single condition (train portion only)
python scripts/compute_flow_stats.py \
    --h5 datasets/data1_chao.h5 \
    --start_idx 0 --end_idx 800 \
    -o datasets/data1_train_stats.npz

# Multi-condition joint stats
python scripts/compute_flow_stats.py \
    --h5 datasets/data1_chao.h5 datasets/data2_chao.h5 \
    -o datasets/joint_cond12_stats.npz
```

### Config Naming Convention

Config files follow the pattern: `{train|test}_{Model}_{Scale}_{Dataset}_{Variant}.yml`

Examples:
- `train_SwinIR_SRx8_Data1_TimeSplit.yml` - Data1, time-series split
- `train_SwinIR_SRx8_H5_multicond.yml` - Multi-condition joint training

### Config Templates

| Experiment | Config File |
|------------|-------------|
| Data1 time-split | `options/train/SwinIR/train_SwinIR_SRx8_Data1_TimeSplit.yml` |
| Multi-condition | `options/train/SwinIR/train_SwinIR_SRx8_H5_multicond.yml` |

### Related Files
- Dataset: `basicsr/data/h5_paired_dataset.py`
- Multi-condition Dataset: `basicsr/data/h5_multi_condition_dataset.py`
- Stats Script: `scripts/compute_flow_stats.py`
- Base Model: `basicsr/models/flow_sr_model.py` (inherit this for new flow field models)
- SwinIR Flow: `basicsr/models/swinir_flow_model.py`
- Metrics: `basicsr/metrics/flow_field_metrics.py`
- Baseline script: `scripts/test_bicubic_h5.py`
- Config examples: `options/train/SwinIR/train_SwinIR_SRx8_Data1_TimeSplit.yml`
