# 流场数据超分辨率使用指南

本文档说明如何在 BasicSR 框架中使用新的流场数据集进行训练和测试。

---

## 目录

1. [数据准备](#1-数据准备)
2. [计算统计量](#2-计算统计量)
3. [创建配置文件](#3-创建配置文件)
4. [训练模型](#4-训练模型)
5. [测试模型](#5-测试模型)
6. [基线对比](#6-基线对比)
7. [多条件联合训练](#7-多条件联合训练)

---

## 1. 数据准备

### 1.1 数据格式要求

H5 文件结构：
```
data.h5
└── data          # 数据集键名 (可配置)
    └── shape: (N, H, W, C)
        - N: 样本数量
        - H: 高度
        - W: 宽度
        - C: 通道数 (通常为 3: u, v, p)
```

### 1.2 分辨率命名约定

| 分辨率 | 后缀 | 网格间距 | 放大倍数 |
|--------|------|----------|----------|
| 10×25 | `_cu` | dx=0.01 | 基准 |
| 20×50 | `_zhong` | dx=0.005 | 2x |
| 40×100 | `_xi` | dx=0.0025 | 4x |
| 80×200 | `_chao` | dx=0.00125 | 8x |

### 1.3 文件组织

```
datasets/
├── data1_cu.h5        # 低分辨率 (LQ)
├── data1_chao.h5      # 高分辨率 (GT)
├── data1_train_stats_chao.npz  # 训练集统计量
├── data2_cu.h5
├── data2_chao.h5
└── joint_cond12_stats_chao.npz # 联合统计量
```

---

## 2. 计算统计量

### 2.1 单条件时间序列分割

假设数据集有 1000 个样本，按 8:1:1 划分：
- 训练集: 0-800
- 验证集: 800-900
- 测试集: 900-1000

**仅使用训练集计算统计量**：

```bash
python scripts/compute_flow_stats.py \
    --h5 datasets/data1_chao.h5 \
    --start_idx 0 --end_idx 800 \
    -o datasets/data1_train_stats_chao.npz
```

### 2.2 多条件联合统计量

```bash
python scripts/compute_flow_stats.py \
    --h5 datasets/data1_chao.h5 datasets/data2_chao.h5 \
    -o datasets/joint_cond12_stats_chao.npz
```

### 2.3 输出说明

```
Processed 800 samples with 1600000 pixels.
Saved stats to datasets/data1_train_stats_chao.npz
Mean: [0.00123456, -0.00034567, 0.85234567]  # u, v, p 各自均值
Std : [0.04567890,  0.02345678, 0.11234567]  # u, v, p 各自标准差
```

> **重要**: 验证集和测试集必须使用训练集的统计量，确保归一化一致性。

---

## 3. 创建配置文件

### 3.1 训练配置模板

创建 `options/train/SwinIR/train_SwinIR_SRx8_MyData.yml`:

```yaml
# general settings
name: train_SwinIR_SRx8_MyData
model_type: SwinIRFlowModel  # 必须使用 FlowModel
scale: 8
num_gpu: auto
manual_seed: 0

# dataset and data loader settings
datasets:
  train:
    name: MyDataTrain
    type: H5PairedDataset
    h5_gt: datasets/mydata_chao.h5
    h5_lq: datasets/mydata_cu.h5
    data_key: data
    scale: 8
    gt_size: ~              # 流场数据通常不裁剪
    use_hflip: true         # 水平翻转增强
    use_rot: false          # 非正方形数据禁用旋转
    normalize: true
    stat_path: datasets/mydata_train_stats_chao.npz
    start_idx: 0
    end_idx: 800
    phase: train

    # data loader
    num_worker_per_gpu: 4
    batch_size_per_gpu: 32
    dataset_enlarge_ratio: 1
    prefetch_mode: ~

  val:
    name: MyDataVal
    type: H5PairedDataset
    h5_gt: datasets/mydata_chao.h5
    h5_lq: datasets/mydata_cu.h5
    data_key: data
    scale: 8
    normalize: true
    stat_path: datasets/mydata_train_stats_chao.npz  # 使用训练集统计量!
    start_idx: 800
    end_idx: 900
    phase: val

# network structures
network_g:
  type: SwinIR
  upscale: 8
  in_chans: 3
  img_size: 10             # LQ 图像高度
  window_size: 5           # 建议为 img_size 的约数
  img_range: 1.
  use_rgb_mean: false      # 流场数据必须禁用!
  depths: [6, 6, 6, 6, 6, 6]
  embed_dim: 180
  num_heads: [6, 6, 6, 6, 6, 6]
  mlp_ratio: 2
  upsampler: 'pixelshuffle'
  resi_connection: '1conv'

# path
path:
  pretrain_network_g: ~
  strict_load_g: true
  resume_state: ~

# training settings
train:
  ema_decay: 0.999
  optim_g:
    type: Adam
    lr: !!float 2e-4
    weight_decay: 0
    betas: [0.9, 0.99]

  scheduler:
    type: CosineAnnealingRestartLR
    periods: [25000, 25000]
    restart_weights: [1, 0.5]
    eta_min: !!float 1e-7

  total_iter: 50000
  warmup_iter: -1

  # losses
  pixel_opt:
    type: L1Loss
    loss_weight: 1.0
    reduction: mean

# validation settings
val:
  val_freq: 1000
  save_img: false
  denormalize_metrics: true  # 在物理空间计算指标!

  metrics:
    relative_l2:
      type: calculate_relative_l2
      crop_border: 0
      better: lower          # 误差指标必须设置!
    rmse:
      type: calculate_rmse
      crop_border: 0
      better: lower
    ssim:
      type: calculate_ssim_flow
      crop_border: 0
      # better: higher (默认，无需设置)
    rms_div:
      type: calculate_rms_divergence
      crop_border: 0
      dx: 0.00125            # 根据 GT 分辨率设置
      dy: 0.00125
      better: lower
    vort_l2:
      type: calculate_vorticity_relative_l2
      crop_border: 0
      dx: 0.00125
      dy: 0.00125
      better: lower

# logging settings
logger:
  print_freq: 100
  save_checkpoint_freq: !!float 5e3
  use_tb_logger: true
  wandb:
    project: ~
    resume_id: ~

# dist training settings
dist_params:
  backend: nccl
  port: 29500
```

### 3.2 测试配置模板

创建 `options/test/SwinIR/test_SwinIR_SRx8_MyData.yml`:

```yaml
name: test_SwinIR_SRx8_MyData
model_type: SwinIRFlowModel
scale: 8
num_gpu: 1
manual_seed: 0

datasets:
  test:
    name: MyDataTest
    type: H5PairedDataset
    h5_gt: datasets/mydata_chao.h5
    h5_lq: datasets/mydata_cu.h5
    data_key: data
    scale: 8
    normalize: true
    stat_path: datasets/mydata_train_stats_chao.npz
    start_idx: 900
    end_idx: 1000
    phase: test

network_g:
  type: SwinIR
  upscale: 8
  in_chans: 3
  img_size: 10
  window_size: 5
  img_range: 1.
  use_rgb_mean: false
  depths: [6, 6, 6, 6, 6, 6]
  embed_dim: 180
  num_heads: [6, 6, 6, 6, 6, 6]
  mlp_ratio: 2
  upsampler: 'pixelshuffle'
  resi_connection: '1conv'

path:
  pretrain_network_g: experiments/train_SwinIR_SRx8_MyData/models/net_g_latest.pth
  strict_load_g: true

val:
  save_img: false
  suffix: ~
  denormalize_metrics: true

  metrics:
    relative_l2:
      type: calculate_relative_l2
      crop_border: 0
      better: lower
    rmse:
      type: calculate_rmse
      crop_border: 0
      better: lower
    ssim:
      type: calculate_ssim_flow
      crop_border: 0
    rms_div:
      type: calculate_rms_divergence
      crop_border: 0
      dx: 0.00125
      dy: 0.00125
      better: lower
    vort_l2:
      type: calculate_vorticity_relative_l2
      crop_border: 0
      dx: 0.00125
      dy: 0.00125
      better: lower
```

---

## 4. 训练模型

### 4.1 单 GPU 训练

```bash
PYTHONPATH="./:${PYTHONPATH}" python basicsr/train.py \
    -opt options/train/SwinIR/train_SwinIR_SRx8_MyData.yml
```

### 4.2 多 GPU 训练

```bash
./scripts/dist_train.sh 4 options/train/SwinIR/train_SwinIR_SRx8_MyData.yml
```

### 4.3 断点续训

```bash
PYTHONPATH="./:${PYTHONPATH}" python basicsr/train.py \
    -opt options/train/SwinIR/train_SwinIR_SRx8_MyData.yml \
    --auto_resume
```

### 4.4 调试模式

在配置名称中加入 `debug` 前缀：
```yaml
name: debug_SwinIR_SRx8_MyData
```

---

## 5. 测试模型

```bash
PYTHONPATH="./:${PYTHONPATH}" python basicsr/test.py \
    -opt options/test/SwinIR/test_SwinIR_SRx8_MyData.yml
```

输出示例：
```
Testing MyDataTest...
  relative_l2: 0.0234 (Best: 0.0234 @ iter 50000)
  rmse: 0.00456 (Best: 0.00456 @ iter 50000)
  ssim: 0.9876 (Best: 0.9876 @ iter 50000)
  rms_div: 0.00123 (Best: 0.00123 @ iter 50000)
  vort_l2: 0.0345 (Best: 0.0345 @ iter 50000)
```

---

## 6. 基线对比

### 6.1 双三次插值基线

```bash
# 验证集
python scripts/test_bicubic_h5.py \
    --lq datasets/mydata_cu.h5 \
    --gt datasets/mydata_chao.h5 \
    --stats datasets/mydata_train_stats_chao.npz \
    --scale 8 \
    --method bicubic \
    --start_idx 800 --end_idx 900

# 测试集
python scripts/test_bicubic_h5.py \
    --lq datasets/mydata_cu.h5 \
    --gt datasets/mydata_chao.h5 \
    --stats datasets/mydata_train_stats_chao.npz \
    --scale 8 \
    --method bicubic \
    --start_idx 900 --end_idx 1000
```

### 6.2 其他插值方法

```bash
# 最近邻
python scripts/test_bicubic_h5.py --method nearest ...

# 双线性
python scripts/test_bicubic_h5.py --method bilinear ...
```

### 6.3 结果对比

| 方法 | Relative L2 | RMSE | SSIM | RMS Div | Vort L2 |
|------|-------------|------|------|---------|---------|
| Bicubic | 0.0456 | 0.0089 | 0.9234 | 0.0234 | 0.0567 |
| SwinIR | **0.0234** | **0.0045** | **0.9876** | **0.0123** | **0.0345** |

---

## 7. 多条件联合训练

### 7.1 计算联合统计量

```bash
python scripts/compute_flow_stats.py \
    --h5 datasets/data1_chao.h5 datasets/data2_chao.h5 \
    -o datasets/joint_cond12_stats_chao.npz
```

### 7.2 配置文件

参考 `options/train/SwinIR/train_SwinIR_SRx8_H5_multicond.yml`:

```yaml
datasets:
  train:
    name: FlowFieldTrainMultiCond
    type: H5MultiConditionDataset
    data_key: data
    scale: 8
    normalize: true
    stat_path: datasets/joint_cond12_stats_chao.npz
    conditions:
      - name: cond1
        h5_gt: datasets/data1_chao.h5
        h5_lq: datasets/data1_cu.h5
      - name: cond2
        h5_gt: datasets/data2_chao.h5
        h5_lq: datasets/data2_cu.h5
    phase: train

  val:
    name: FlowFieldValNewCond
    type: H5PairedDataset
    h5_gt: datasets/data3_chao.h5    # 新工况泛化测试
    h5_lq: datasets/data3_cu.h5
    stat_path: datasets/joint_cond12_stats_chao.npz
    phase: val
```

---

## 常见问题

### Q1: 为什么必须使用 `SwinIRFlowModel` 而不是 `SwinIRModel`?

`SwinIRModel` 继承自 `SRModel`，其验证方法会将输出 clamp 到 [0,1] 并转换为 uint8，导致：
- 负值丢失
- 精度损失
- 指标计算错误

`SwinIRFlowModel` 保持 float64 精度，正确计算流场指标。

### Q2: 为什么 `better: lower` 很重要?

BasicSR 默认认为指标值越高越好。对于误差指标 (RMSE, Relative L2 等)，需要设置 `better: lower`，否则训练日志会错误地将增大的误差报告为 "Best"。

### Q3: 为什么要设置 `denormalize_metrics: true`?

训练时数据经过 z-score 归一化。如果在归一化空间计算指标：
- 数值量级与物理单位不同
- 无法与 bicubic 基线对比
- 不同归一化参数下结果不可比

设置 `denormalize_metrics: true` 后，模型输出会先反归一化再计算指标。

### Q4: `window_size` 如何选择?

- 必须能整除输入图像尺寸
- 对于 10×25 的 LQ 图像，可选 5 (能整除 10 和 25)
- 过大会增加计算量，过小会限制感受野

---

## 快速开始清单

1. [ ] 准备 H5 数据文件 (LQ + GT)
2. [ ] 运行 `compute_flow_stats.py` 计算训练集统计量
3. [ ] 复制训练配置模板，修改路径和参数
4. [ ] 运行 `test_bicubic_h5.py` 获取基线结果
5. [ ] 启动训练
6. [ ] 复制测试配置模板，修改模型路径
7. [ ] 运行测试，对比基线
