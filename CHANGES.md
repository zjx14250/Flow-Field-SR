# Git 分支变更记录

## 已修改文件 (Modified)

### 1. `basicsr/archs/swinir_arch.py`
- **变更位置**: L744
- **变更内容**: 添加 `use_rgb_mean` 参数 (默认 `True`)
- **目的**: 允许禁用 RGB 均值减法以支持流场数据
```python
def __init__(self, ..., use_rgb_mean=True, **kwargs):
    if use_rgb_mean and in_chans == 3:
        rgb_mean = (0.4488, 0.4371, 0.4040)
        self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
    else:
        self.mean = torch.zeros(1, 1, 1, 1)
```

### 2. `basicsr/metrics/__init__.py`
- **变更内容**: 导入并导出流场指标函数
- **新增导出**: `calculate_relative_l2`, `calculate_rmse`, `calculate_ssim_flow`, `calculate_rms_divergence`, `calculate_vorticity_relative_l2`

---

## 新增未跟踪文件 (Untracked)

### 数据集类

#### `basicsr/data/h5_paired_dataset.py`
- **类名**: `H5PairedDataset`
- **功能**: H5 格式配对数据集，支持时间序列分割
- **关键参数**:
  - `h5_gt`: GT H5 文件路径
  - `h5_lq`: LQ H5 文件路径
  - `start_idx` / `end_idx`: 索引范围 (支持时间序列分割)
  - `normalize`: 是否进行 z-score 归一化
  - `stat_path`: 统计量文件路径

#### `basicsr/data/h5_multi_condition_dataset.py`
- **类名**: `H5MultiConditionDataset`
- **功能**: 多条件联合训练数据集，拼接多个 H5 数据源
- **关键参数**:
  - `conditions`: 条件列表，每个包含 `h5_gt`, `h5_lq`, `name`
  - `stat_path`: 联合统计量文件路径

### 模型类

#### `basicsr/models/flow_sr_model.py`
- **类名**: `FlowSRModel`
- **继承**: `SRModel`
- **功能**: 流场 SR 基类
- **关键特性**:
  - 覆写 `nondist_validation()` 保持 float64 精度
  - 支持 `denormalize_metrics` 在物理空间计算指标
  - `_tensor_to_flow()` 转换张量为 HWC numpy 数组 (无 clamp/uint8)

#### `basicsr/models/swinir_flow_model.py`
- **类名**: `SwinIRFlowModel`
- **继承**: `SwinIRModel`, `FlowSRModel` (多继承)
- **功能**: SwinIR 流场模型
- **MRO 保证**:
  - `test()` 来自 `SwinIRModel` (window padding)
  - `nondist_validation()` 来自 `FlowSRModel` (float64 指标)

### 指标模块

#### `basicsr/metrics/flow_field_metrics.py`
- **包含函数**:
  - `calculate_relative_l2`: 相对 L2 误差 ||pred-gt||/||gt||
  - `calculate_rmse`: 均方根误差
  - `calculate_ssim_flow`: 动态范围 SSIM
  - `calculate_rms_divergence`: 散度 RMS 误差
  - `calculate_vorticity_relative_l2`: 涡量相对 L2 误差

### 配置文件

#### `options/train/SwinIR/train_SwinIR_SRx8_Data1_TimeSplit.yml`
- **用途**: Data1 时间序列分割训练
- **数据划分**:
  - Train: 0-800
  - Val: 800-900
  - Test: 900-1000 (需使用测试配置)
- **关键设置**:
  - `model_type: SwinIRFlowModel`
  - `use_rgb_mean: false`
  - `denormalize_metrics: true`
  - 指标设置 `better: lower`

#### `options/train/SwinIR/train_SwinIR_SRx8_H5_multicond.yml`
- **用途**: 多条件联合训练
- **训练数据**: data1 + data2 联合
- **验证数据**: data2 (模拟新工况泛化)

#### `options/test/SwinIR/test_SwinIR_SRx8_Data1_TimeSplit.yml`
- **用途**: Data1 时间序列分割测试
- **测试范围**: 900-1000
- **模型路径**: `experiments/train_SwinIR_SRx8_Data1_TimeSplit/models/net_g_latest.pth`

### 脚本

#### `scripts/compute_flow_stats.py`
- **功能**: 计算流场数据统计量 (mean/std)
- **用法**:
```bash
# 单条件 (仅训练集)
python scripts/compute_flow_stats.py \
    --h5 datasets/data1_chao.h5 \
    --start_idx 0 --end_idx 800 \
    -o datasets/data1_train_stats.npz

# 多条件联合
python scripts/compute_flow_stats.py \
    --h5 datasets/data1_chao.h5 datasets/data2_chao.h5 \
    -o datasets/joint_stats.npz
```

#### `scripts/test_bicubic_h5.py`
- **功能**: 插值基线评估脚本
- **支持方法**: nearest, bilinear, bicubic
- **用法**:
```bash
# 验证集评估
python scripts/test_bicubic_h5.py --start_idx 800 --end_idx 900

# 测试集评估
python scripts/test_bicubic_h5.py --start_idx 900 --end_idx 1000

# 指定插值方法
python scripts/test_bicubic_h5.py --method bilinear
```

---

## 模型继承结构

```
SRModel (images)              FlowSRModel (flow fields)
    │                              │
    ├── SwinIRModel               │
    │       └──────────────────────┴── SwinIRFlowModel
```

---

## 流场数据与自然图像的关键区别

| 方面 | 自然图像 | 流场数据 |
|------|---------|---------|
| 通道 | RGB (3) | u, v, p (3) - 速度 + 压力 |
| 值域 | [0, 255] 或 [0, 1] | 任意 (归一化到 ~±1) |
| 均值减法 | ImageNet RGB 均值 | **禁用** (`use_rgb_mean: false`) |
| 数据格式 | PNG/JPG 文件 | H5 文件 (N, H, W, C) |
| 指标 | PSNR, SSIM | Relative L2, RMSE, 散度, 涡量 |

---

## 重要配置说明

### `better` 参数
误差指标需设置 `better: lower`，否则 BasicSR 会错误地将增大的误差报告为 "Best"：
```yaml
metrics:
  rmse:
    type: calculate_rmse
    better: lower  # 必须设置!
```

### `denormalize_metrics` 参数
在物理空间计算指标，与 bicubic baseline 可比：
```yaml
val:
  denormalize_metrics: true
```

---

## 网格间距对照表

| 分辨率 | 后缀 | 网格间距 | 放大倍数 |
|--------|------|----------|----------|
| 10×25 (粗) | `_cu` | dx=0.01 | base |
| 20×50 (中) | `_zhong` | dx=0.005 | 2x |
| 40×100 (细) | `_xi` | dx=0.0025 | 4x |
| 80×200 (超细) | `_chao` | dx=0.00125 | 8x |
