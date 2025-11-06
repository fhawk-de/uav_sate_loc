# DINOv2 Backbone 集成指南

## 概述

已成功将 Facebook 的 DINOv2 (Self-Supervised Vision Transformer) 集成到 DRL 项目中,用于替换现有的主干网络。

## DINOv2 简介

**DINOv2** 是 Facebook AI Research 开发的自监督视觉 Transformer 模型:

- **优势**:
  - 强大的视觉特征提取能力
  - 在大规模数据上预训练(142M 图像)
  - 无需标签的自监督学习
  - 优秀的跨域泛化能力
  - 适合跨视角匹配任务(UAV-Satellite)

- **模型变体**:
  - DINOv2-S (Small): 384 维, ~21M 参数
  - DINOv2-B (Base): 768 维, ~86M 参数
  - DINOv2-L (Large): 1024 维, ~300M 参数
  - DINOv2-G (Giant): 1536 维, ~1.1B 参数

## 已完成的修改

### 1. 新增文件

#### `/models/Backbone/dinov2.py`
- **DINOv2Backbone** 类:实现 DINOv2 backbone 封装
- 支持 4 种模型变体(S/B/L/G)
- 自动从 `torch.hub` 加载预训练权重
- 输出 `[B, C, H, W]` 格式特征图

**关键功能**:
```python
# 创建 DINOv2-S backbone
model = dinov2_vits14(pretrained=True, img_size=224)
features = model(images)  # [B, 384, 16, 16] for 224x224 input
```

### 2. 修改文件

#### `/models/Backbone/backbone.py`
添加了 DINOv2 支持:

1. **导入 DINOv2 模块** (第9行):
   ```python
   from .dinov2 import dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14, DINOV2_DIMS
   ```

2. **`init_backbone` 方法** (第81-92行):
   添加 4 种 DINOv2 变体的初始化:
   ```python
   elif backbone == "DINOv2-S":
       backbone_model = dinov2_vits14(pretrained=pretrain, img_size=img_size)
       backbone_out_channel = [DINOV2_DIMS['dinov2_vits14']]  # [384]
   ```

3. **`forward` 方法** (第131-134行):
   添加 DINOv2 前向传播逻辑:
   ```python
   elif self.backbone_type in ["DINOv2-S", "DINOv2-B", "DINOv2-L", "DINOv2-G"]:
       features = self.backbone.forward_features(image)
       features = [features[ind] for ind in self.output_index]
   ```

### 3. 配置文件

#### `/configs/#Backbone/DINOv2S_CCN_SGF_Balance_cr1_nw15.py`
DINOv2-S 的完整训练配置:
- **输入尺寸**: UAV 224x224, Satellite 448x448
- **Batch size**: 8
- **学习率**: 1e-4
- **特征维度**: 384 → 128 (通过 CCN)

#### `/configs/#Backbone/DINOv2B_CCN_SGF_Balance_cr1_nw15.py`
DINOv2-B 的配置:
- **输入尺寸**: UAV 224x224, Satellite 448x448
- **Batch size**: 6 (更大模型需要更少 batch)
- **学习率**: 8e-5
- **特征维度**: 768 → 128

## 使用方法

### 方法 1: 使用配置文件训练

```bash
cd /Users/demea13/Desktop/工作/跨视角定位/DRL

# 训练 DINOv2-S
python train.py --config configs/#Backbone/DINOv2S_CCN_SGF_Balance_cr1_nw15.py \
                --name dinov2s_experiment

# 训练 DINOv2-B
python train.py --config configs/#Backbone/DINOv2B_CCN_SGF_Balance_cr1_nw15.py \
                --name dinov2b_experiment
```

### 方法 2: 自定义配置

创建新配置文件:

```python
# my_dinov2_config.py
model = dict(
    backbone=dict(
        type="DINOv2-S",     # 或 "DINOv2-B", "DINOv2-L", "DINOv2-G"
        pretrain=True,       # 加载预训练权重
        output_index=[0],    # 使用最后一层特征
    ),
    neck=dict(
        type="CCN",
        output_dims=128,     # 输出通道数
        UAV_output_index=[0],
        Satellite_ouput_index=0,
    ),
    head=dict(
        type="SingleGroupFusionHead",
        head_pool="avg",
    ),
    # ... 其他配置
)

data_config = dict(
    UAVhw=[224, 224],       # DINOv2 推荐 224x224
    Satellitehw=[448, 448],  # 2倍尺寸用于卫星图
    # ... 其他配置
)
```

### 方法 3: 代码中直接使用

```python
from models.Backbone.dinov2 import dinov2_vits14
import torch

# 创建模型
model = dinov2_vits14(pretrained=True, img_size=224)

# 前向传播
images = torch.randn(4, 3, 224, 224)
features = model(images)
# features[0].shape = [4, 384, 16, 16]
```

## 重要参数说明

### 1. 输入尺寸

DINOv2 使用 **patch_size=14**:
- 推荐输入: **224x224** (16x16 patches)
- 也支持: 196, 238, 252, 266, 280, ... (14 的倍数)

**特征图尺寸计算**:
```
feature_map_size = (img_size // 14, img_size // 14)

示例:
- 224x224 → 16x16 feature map
- 448x448 → 32x32 feature map
```

### 2. 输出通道数

| 模型 | 输出维度 | 参数量 | 显存占用 (batch=8) |
|------|---------|--------|-------------------|
| DINOv2-S | 384 | 21M | ~4GB |
| DINOv2-B | 768 | 86M | ~8GB |
| DINOv2-L | 1024 | 300M | ~16GB |
| DINOv2-G | 1536 | 1.1B | ~32GB |

### 3. 预训练权重

首次运行时会自动从 `torch.hub` 下载:
```python
# 自动下载路径
~/.cache/torch/hub/facebookresearch_dinov2_main/
```

**手动下载**:
```bash
# 进入 Python 环境预先下载
python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"
```

## 训练建议

### 1. 学习率设置

DINOv2 已经预训练,建议使用较低学习率:

| Backbone | 推荐学习率 | 原因 |
|----------|-----------|------|
| DINOv2-S | 1e-4 | 参数少,可稍高 |
| DINOv2-B | 8e-5 | 平衡性能和收敛 |
| DINOv2-L | 5e-5 | 大模型需要更稳定 |
| DINOv2-G | 3e-5 | 非常大,极低LR |

### 2. Batch Size

根据显存调整:

| GPU | DINOv2-S | DINOv2-B | DINOv2-L |
|-----|---------|---------|---------|
| 12GB | 8-10 | 4-6 | 2-3 |
| 24GB | 16-20 | 10-12 | 6-8 |
| 48GB | 32-40 | 20-24 | 12-16 |

### 3. 微调策略

**选项 A: 全量微调** (推荐)
```python
model = dict(
    backbone=dict(
        type="DINOv2-S",
        pretrain=True,    # 加载预训练权重
        frozen=False,     # 允许梯度更新
    ),
    # ...
)
```

**选项 B: 冻结 Backbone**
```python
# 修改 dinov2.py 或配置
backbone_model = dinov2_vits14(pretrained=True, frozen=True)
```

## 与其他 Backbone 对比

| Backbone | 维度 | Patch Size | 预训练数据 | 特点 |
|----------|------|-----------|-----------|------|
| ViT-S | 384 | 16 | ImageNet-21K | 经典ViT |
| DeiT-S | 384 | 16 | ImageNet-1K | 蒸馏训练 |
| DINOv2-S | 384 | 14 | 142M 图像 | **自监督,强泛化** |
| DINOv2-B | 768 | 14 | 142M 图像 | **更强特征** |

**DINOv2 优势**:
1. 更大规模预训练数据
2. 自监督学习,特征更通用
3. 跨域泛化能力强
4. 无需 ImageNet 标签依赖

## 测试与评估

### 测试单个模型

```bash
cd checkpoints/dinov2s_experiment

python test_meter.py --config DINOv2S_CCN_SGF_Balance_cr1_nw15.py
```

### 性能评估指标

- **RDS** (Relative Distance Score): 主指标
- **MA@K** (Meter Accuracy): K=1,3,5,10,20,30,50,100
- **SDM** (Spatial Distance Metric)

### 可视化结果

```bash
python demo_visualization.py \
  --config configs/#Backbone/DINOv2S_CCN_SGF_Balance_cr1_nw15.py \
  --checkpoint checkpoints/dinov2s_experiment/output/net_best.pth
```

## 高级用法

### 1. 多层特征融合

修改 `dinov2.py` 使用多层输出:

```python
model = dinov2_vits14(
    pretrained=True,
    img_size=224,
    output_layers=[3, 7, 11]  # 输出3个不同层的特征
)
```

对应配置:
```python
model = dict(
    backbone=dict(
        type="DINOv2-S",
        pretrain=True,
        output_index=[0, 1, 2],  # 使用所有3层
    ),
    neck=dict(
        type="FPN",  # 使用FPN处理多尺度特征
        # ...
    ),
    # ...
)
```

### 2. 自定义预训练权重路径

```python
model = dict(
    backbone=dict(
        type="DINOv2-S",
        pretrain=False,  # 不自动加载
        pretrain_path="/path/to/custom_dinov2_weights.pth",
    ),
    # ...
)
```

## 故障排除

### 问题 1: 下载预训练权重失败

**解决方案**:
```bash
# 手动下载
wget https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
# 放到 ~/.cache/torch/hub/checkpoints/
```

### 问题 2: 显存不足

**解决方案**:
1. 减小 batch size
2. 使用 DINOv2-S 而非 -B/-L
3. 启用混合精度训练 (`autocast=True`)
4. 减小输入图像尺寸

### 问题 3: 特征维度不匹配

**检查配置**:
```python
# neck 的 input_dims 应匹配 backbone 输出
model = dict(
    backbone=dict(type="DINOv2-S"),  # 输出 384 维
    neck=dict(
        type="CCN",
        # 会自动从 opt.backbone_output_channel 获取输入维度
        output_dims=128,
    ),
)
```

## 性能基准 (预期)

基于 DINOv2 的跨视角匹配能力,预期性能:

| Metric | ViT-S | DINOv2-S | DINOv2-B |
|--------|-------|----------|----------|
| RDS | ~85% | ~88-90% | ~90-92% |
| MA@5m | ~70% | ~75-78% | ~78-82% |
| 推理速度 | ~20ms | ~22ms | ~35ms |

*(实际性能需通过实验验证)*

## 下一步

1. **运行训练**:
   ```bash
   python train.py --config configs/#Backbone/DINOv2S_CCN_SGF_Balance_cr1_nw15.py --name dinov2s_exp1
   ```

2. **监控训练**:
   检查 `checkpoints/dinov2s_exp1/log.txt`

3. **评估性能**:
   ```bash
   cd checkpoints/dinov2s_exp1
   python test_meter.py
   ```

4. **与 ViT-S 对比**:
   训练原始 ViT-S 作为 baseline 对比

## 参考资料

- **DINOv2 论文**: [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
- **GitHub**: https://github.com/facebookresearch/dinov2
- **官方博客**: https://ai.facebook.com/blog/dino-v2-computer-vision-self-supervised-learning/

---

**创建时间**: 2025-10-24
**项目路径**: `/Users/demea13/Desktop/工作/跨视角定位/DRL/`
