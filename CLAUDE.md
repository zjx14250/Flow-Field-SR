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
| Channels | RGB (3) | u, v, p (3) - velocity + pressure |
| Value Range | [0, 255] or [0, 1] | Arbitrary (normalized to ~±1) |
| Mean Subtraction | ImageNet RGB mean | **Disabled** (`use_rgb_mean: false`) |
| Data Format | PNG/JPG files | H5 files (N, H, W, C) |
| Metrics | PSNR, SSIM | Relative L2, RMSE, Divergence, Vorticity |

### Checklist for Adding New Architectures
When adding a new model architecture that may be used for flow field data:

1. **Add `use_rgb_mean` parameter** (default `True` for backward compatibility):
   ```python
   def __init__(self, ..., use_rgb_mean=True, **kwargs):
       if use_rgb_mean and in_chans == 3:
           rgb_mean = (0.4488, 0.4371, 0.4040)
           self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
       else:
           self.mean = torch.zeros(1, 1, 1, 1)
   ```

2. **Set `img_range: 1.`** for normalized flow data (not 255)

3. **Create H5 config variants** in `options/train/<Model>/` with:
   ```yaml
   network_g:
     use_rgb_mean: false
     img_range: 1.
   ```

4. **Use flow-specific metrics** in validation with correct `better` direction:
   ```yaml
   metrics:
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
       type: calculate_rms_divergence
       crop_border: 0
       dx: 0.00125  # grid spacing
       dy: 0.00125
       better: lower    # REQUIRED: error metric, lower is better
     vort_l2:
       type: calculate_vorticity_relative_l2
       crop_border: 0
       dx: 0.00125
       dy: 0.00125
       better: lower    # REQUIRED: error metric, lower is better
   ```

   > **⚠️ IMPORTANT**: The `better` parameter controls how BasicSR tracks the "Best" metric value during training. Default is `higher`, which is WRONG for error-based metrics. Without `better: lower`, the training log will incorrectly report increasing errors as "Best". See `basicsr/models/base_model.py:60`.

5. **Enable `denormalize_metrics: true`** for physical-space metric calculation:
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

6. **Use `SwinIRFlowModel` instead of `SwinIRModel`** for correct metric calculation:
   ```yaml
   model_type: SwinIRFlowModel  # NOT SwinIRModel
   ```

   > **⚠️ CRITICAL**: The default `SwinIRModel` (inherited from `SRModel`) uses `tensor2img()` which clamps data to [0,1] and converts to uint8. This completely corrupts flow field metrics:
   > - RMSE is inflated ~100x (due to 255 scaling)
   > - Negative values are lost (clamp to 0)
   > - Divergence/vorticity calculations fail (uint8 quantization)
   >
   > `SwinIRFlowModel` (`basicsr/models/swinir_flow_model.py`) overrides validation to keep data as float64 numpy arrays without clamp/uint8 conversion.

### Flow Field Dataset Hierarchy
| Resolution | Suffix | Grid Spacing | Scale |
|------------|--------|--------------|-------|
| 10×25 (coarse) | `_cu` | dx=0.01 | base |
| 20×50 (medium) | `_zhong` | dx=0.005 | 2x |
| 40×100 (fine) | `_xi` | dx=0.0025 | 4x |
| 80×200 (super) | `_chao` | dx=0.00125 | 8x |

### Adding New Flow Field Models

The flow field support uses a **base class + multi-inheritance** pattern:

```
SRModel (images)              FlowSRModel (flow fields, inherits SRModel)
    │                              │
    ├── SwinIRModel               │
    │       └──────────────────────┴── SwinIRFlowModel
    ├── EDSRModel                 │
    │       └──────────────────────┴── EDSRFlowModel (example)
    └── ...
```

**To add a new flow field model** (e.g., for EDSR):

```python
# basicsr/models/edsr_flow_model.py
from basicsr.utils.registry import MODEL_REGISTRY
from .edsr_model import EDSRModel
from .flow_sr_model import FlowSRModel

@MODEL_REGISTRY.register()
class EDSRFlowModel(EDSRModel, FlowSRModel):
    """EDSR model for flow field data."""
    pass  # All logic inherited from parents
```

Then in config:
```yaml
model_type: EDSRFlowModel
```

**MRO ensures**:
- `test()` comes from the specific model (e.g., `SwinIRModel` with window padding)
- `nondist_validation()` comes from `FlowSRModel` (float64, no clamp/uint8)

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
