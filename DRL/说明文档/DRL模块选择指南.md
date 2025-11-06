# DRL 项目模块选择指南

## 概述

DRL (Drone Referring Localization) 项目采用模块化设计,分为 4 个主要组件:
1. **Backbone** - 特征提取
2. **Neck** - 特征处理
3. **Head** - 特征融合
4. **PostProcess** - 输出精炼

---

## 1. Backbone (特征提取器)

### 支持的 Backbone

| 类型 | 名称 | 输出维度 | 参数量 | 特点 | 配置示例 |
|------|------|---------|--------|------|---------|
| **CNN** | ResNet50 | [128,256,512,1024,2048] | 25M | 经典CNN,稳定 | `type="ResNet50"` |
| **CNN** | ConvNeXt-T | [96,192,384,768] | 28M | 现代化CNN | `type="ConvneXt-T"` |
| **CNN** | ConvNeXt-S | [96,192,384,768] | 50M | 更大容量 | `type="ConvneXt-S"` |
| **CNN** | EfficientNet-B5 | [24,40,64,176,512] | 30M | 高效架构 | `type="EfficientNet-B5"` |
| **ViT** | ViT-S | [384] | 22M | 纯Transformer,patch=16 | `type="ViT-S"` |
| **ViT** | ViT-B | [768] | 86M | 大容量ViT | `type="ViT-B"` |
| **ViT** | DeiT-S | [384] | 22M | 蒸馏训练ViT | `type="DeiT-S"` |
| **Hybrid** | PvT-T | [64,128,320,512] | 13M | Pyramid ViT,小型 | `type="PvT-T"` |
| **Hybrid** | PvT-S | [64,128,320,512] | 25M | Pyramid ViT,标准 | `type="PvT-S"` |
| **Hybrid** | PvTv2-B2 | [64,128,320,512] | 25M | PvT v2版本 | `type="PvTv2-b2"` |
| **Hybrid** | PcPvT-S | [64,128,320,512] | 24M | 带位置编码的PvT | `type="PcPvT-S"` |
| **Hybrid** | CvT-13 | 根据配置 | 20M | Convolutional ViT | `type="CvT"` |
| **Hybrid** | CvT-21 | 根据配置 | 32M | 更深的CvT | `type="CvT"` |
| **Self-Supervised** | DINOv2-S | [384] | 21M | 自监督预训练,强泛化 | `type="DINOv2-S"` |
| **Self-Supervised** | DINOv2-B | [768] | 86M | 更强特征提取 | `type="DINOv2-B"` |
| **Self-Supervised** | DINOv2-L | [1024] | 300M | 大模型,高性能 | `type="DINOv2-L"` |
| **Self-Supervised** | DINOv2-G | [1536] | 1.1B | 巨型模型 | `type="DINOv2-G"` |
| **Unified** | MixFormer | 根据配置 | 变化 | 联合处理UAV+Satellite | `type="MixFormer"` |

### Backbone 配置示例

#### 分离式 Backbone (推荐)
```python
# UAV 和 Satellite 使用不同的 Backbone
model = dict(
    backbone=dict(
        type="DINOv2-S",     # Backbone 类型
        pretrain=True,       # 是否加载预训练权重
        output_index=[0],    # 使用哪几层的输出 (0=最后一层)
        share=False,         # 不共享权重 (默认)
    ),
)
```

#### 共享权重 Backbone
```python
# UAV 和 Satellite 共享同一个 Backbone
model = dict(
    backbone=dict(
        type="ViT-S",
        pretrain=True,
        output_index=[0],
        share=True,  # 共享权重,减少参数量
    ),
)
```

#### 多尺度特征
```python
# 使用多层特征 (适用于有多层输出的模型)
model = dict(
    backbone=dict(
        type="ResNet50",
        pretrain=True,
        output_index=[1, 2, 3],  # 使用第2,3,4层 (256,512,1024维)
    ),
)
```

#### 联合 Backbone (MixFormer)
```python
# 特殊的联合处理模式
model = dict(
    backbone=dict(
        type="MixFormer",
        satellite_size=384,   # Satellite图像尺寸
        uav_size=128,         # UAV图像尺寸
        # ... MixFormer特定参数
    ),
)
```

### Backbone 选择建议

| 场景 | 推荐Backbone | 理由 |
|------|-------------|------|
| 快速原型 | ViT-S, PvT-S | 训练快,效果好 |
| 最佳性能 | DINOv2-B, DINOv2-L | 强大的预训练,跨域泛化 |
| 低资源 | PvT-T, ConvNeXt-T | 参数少,速度快 |
| 多尺度任务 | ResNet50, PvT-S | 提供多层特征 |
| 研究实验 | DINOv2-S | 新颖,自监督 |

---

## 2. Neck (特征处理器)

### 支持的 Neck

| 名称 | 全称 | 功能 | 适用场景 | 配置示例 |
|------|------|------|---------|---------|
| **CCN** | Channel Convert Neck | 通道维度转换 | 单层特征 | `type="CCN"` |
| **FPN** | Feature Pyramid Network | 多尺度特征融合 | 多层特征 | `type="FPN"` |
| **FPN_I3** | FPN with 3 inputs | 3层FPN | 使用3层backbone输出 | `type="FPN_I3"` |
| **FPN_I4** | FPN with 4 inputs | 4层FPN | 使用4层backbone输出 | `type="FPN_I4"` |
| **PAFPN** | Path Aggregation FPN | 双向特征融合 | 需要强特征融合 | `type="PAFPN"` |
| **None** | 无Neck | 直接使用Backbone输出 | 简单任务 | `type="None"` |

### Neck 配置示例

#### CCN (Channel Convert Neck) - 最常用
```python
model = dict(
    neck=dict(
        type="CCN",
        input_dims=[384],      # 自动从backbone获取
        output_dims=128,       # 输出通道数
        UAV_output_index=[0],  # UAV使用第0层neck输出
        Satellite_ouput_index=0,  # Satellite使用第0层
    ),
)
```

#### FPN (Feature Pyramid Network)
```python
model = dict(
    backbone=dict(
        type="ResNet50",
        output_index=[1, 2, 3],  # 使用3层特征
    ),
    neck=dict(
        type="FPN",
        input_dims=[256, 512, 1024],  # 对应backbone输出
        output_dims=128,              # 统一输出到128维
        UAV_output_index=[0, 1, 2],   # 使用所有FPN输出
        Satellite_ouput_index=2,       # 只使用最高层
    ),
)
```

#### PAFPN (Path Aggregation FPN)
```python
model = dict(
    neck=dict(
        type="PAFPN",
        input_dims=[64, 128, 320, 512],  # PvT输出
        output_dims=128,
        UAV_output_index=[3],      # 使用最后一层
        Satellite_ouput_index=3,
    ),
)
```

#### 无Neck
```python
model = dict(
    neck=dict(
        type="None",  # 跳过Neck,直接使用Backbone输出
        UAV_output_index=[0],
        Satellite_ouput_index=0,
    ),
)
```

### Neck 选择建议

| Backbone输出 | 推荐Neck | 理由 |
|-------------|---------|------|
| 单层特征 | CCN | 简单高效,只需调整通道 |
| 多层特征 | FPN, FPN_I3/I4 | 融合多尺度信息 |
| 需要强融合 | PAFPN | 双向特征传递 |
| 已经是目标维度 | None | 无需额外处理 |

---

## 3. Head (特征融合器)

### 支持的 Head

| 名称 | 类型 | 融合方式 | 特点 | 适用场景 | 配置示例 |
|------|------|---------|------|---------|---------|
| **SingleGroupFusionHead** | Group Fusion | 分组卷积相关 | 快速,高效 | 通用,推荐 | `type="SingleGroupFusionHead"` |
| **MultiGroupFusionHead** | Group Fusion | 多组融合 | 多尺度融合 | 多层特征输入 | `type="MultiGroupFusionHead"` |
| **MultiEnhanceGroupFusionHead** | Group Fusion | 增强多组融合 | 更强特征表达 | 性能优先 | `type="MultiEnhanceGroupFusionHead"` |
| **DepthwiseFusion** | Depthwise XCorr | 深度可分离卷积 | 轻量级 | 低资源场景 | `type="DepthwiseFusion"` |
| **CrossAttentionFusion** | Self-Attention | 交叉注意力 | 全局建模 | 需要长距离依赖 | `type="CrossAttentionFusion"` |
| **MultiCrossAttentionFusion** | Self-Attention | 多层交叉注意力 | 更强建模能力 | 复杂场景 | `type="MultiCrossAttentionFusion"` |
| **AttentionFusionBlock** | Self-Attention | Attention Block | Transformer风格 | 研究实验 | `type="AttentionFusionBlock"` |
| **AttentionFusionLib** | Self-Attention库 | 可配置Attention | 灵活 | 自定义实验 | `type="AttentionFusionLib"` |
| **ChannelEmbedding** | Channel-wise | 通道嵌入 | 特征对齐 | 特定任务 | `type="ChannelEmbedding"` |
| **ChannelPooling** | Channel-wise | 通道池化 | 降维 | 简化特征 | `type="ChannelPooling"` |

### Head 配置示例

#### SingleGroupFusionHead (最常用,推荐)
```python
model = dict(
    head=dict(
        type="SingleGroupFusionHead",
        input_ndim=128,         # 输入特征维度 (来自Neck)
        mid_ndim=128,           # 中间特征维度
        out_scale=0.001,        # 输出缩放因子
        num_classes=1,          # 分类数 (定位任务=1)
        padding=True,           # 交叉相关padding
        enable_reg=False,       # 是否启用回归分支
        scale_learnable=True,   # 缩放因子可学习
        head_pool="avg",        # 池化方式
    ),
)
```

#### MultiGroupFusionHead (多尺度)
```python
model = dict(
    head=dict(
        type="MultiGroupFusionHead",
        muti_level_nums=3,      # 多尺度层数
        input_ndim=128,
        mid_ndim=128,
        out_scale=0.001,
        enable_reg=False,
        head_pool="avg",
    ),
)
```

#### CrossAttentionFusion (注意力机制)
```python
model = dict(
    head=dict(
        type="CrossAttentionFusion",
        # 从opt自动获取配置
    ),
)
```

#### DepthwiseFusion (轻量级)
```python
model = dict(
    head=dict(
        type="DepthwiseFusion",
        input_ndim=128,
        mid_ndim=128,
        padding=True,
        enable_reg=False,
    ),
)
```

### Head 选择建议

| 需求 | 推荐Head | 理由 |
|------|---------|------|
| 通用任务 | SingleGroupFusionHead | 简单高效,性能好 |
| 多尺度输入 | MultiGroupFusionHead | 融合多层特征 |
| 提升性能 | MultiEnhanceGroupFusionHead | 更强表达能力 |
| 低资源 | DepthwiseFusion | 轻量级,速度快 |
| 全局建模 | CrossAttentionFusion | 长距离依赖 |
| 研究实验 | AttentionFusionLib | 灵活可配置 |

---

## 4. PostProcess (后处理器)

### 支持的 PostProcess

| 名称 | 功能 | 上采样方式 | 适用场景 | 配置示例 |
|------|------|-----------|---------|---------|
| **NearstUpsample** | 最近邻上采样 | 最近邻插值 | 快速,保持清晰度 | `upsample_method="NearstUpsample"` |
| **TransConvUpsample** | 转置卷积上采样 | 可学习上采样 | 更好的细节恢复 | `upsample_method="TransConvUpsample"` |
| **None** | 无后处理 | 不上采样 | 输出已是目标尺寸 | `upsample_to_original=False` |

### PostProcess 配置示例

#### 启用后处理 (上采样到原始分辨率)
```python
model = dict(
    postprocess=dict(
        upsample_to_original=True,   # 启用上采样
        upsample_method="NearstUpsample",  # 上采样方式
        out_stride=1,                # 输出stride (1=原始分辨率)
    ),
)
```

#### 使用转置卷积上采样
```python
model = dict(
    postprocess=dict(
        upsample_to_original=True,
        upsample_method="TransConvUpsample",  # 可学习的上采样
        out_stride=1,
    ),
)
```

#### 禁用后处理 (常用)
```python
model = dict(
    postprocess=dict(
        upsample_to_original=False,  # 不上采样
    ),
)
```

### PostProcess 选择建议

| 场景 | 推荐配置 | 理由 |
|------|---------|------|
| 快速训练 | upsample_to_original=False | 减少计算量 |
| 精细定位 | TransConvUpsample | 可学习,细节好 |
| 推理速度优先 | NearstUpsample | 快速,无参数 |
| 直接输出目标尺寸 | False | Head已输出正确尺寸 |

---

## 完整配置示例

### 示例 1: 高性能配置 (DINOv2-B + FPN + Multi-Head)
```python
model = dict(
    backbone=dict(
        type="DINOv2-B",
        pretrain=True,
        output_index=[0],
    ),
    neck=dict(
        type="CCN",
        output_dims=256,  # 更大维度
        UAV_output_index=[0],
        Satellite_ouput_index=0,
    ),
    head=dict(
        type="MultiEnhanceGroupFusionHead",
        input_ndim=256,
        mid_ndim=256,
        out_scale=0.001,
        enable_reg=True,  # 启用回归
        head_pool="avg",
    ),
    postprocess=dict(
        upsample_to_original=False,
    ),
)
```

### 示例 2: 轻量级配置 (PvT-T + CCN + Single-Head)
```python
model = dict(
    backbone=dict(
        type="PvT-T",
        pretrain=True,
        output_index=[3],  # 只用最后一层
    ),
    neck=dict(
        type="CCN",
        output_dims=64,   # 小维度
        UAV_output_index=[0],
        Satellite_ouput_index=0,
    ),
    head=dict(
        type="DepthwiseFusion",  # 轻量级Head
        input_ndim=64,
        mid_ndim=64,
        padding=True,
    ),
    postprocess=dict(
        upsample_to_original=False,
    ),
)
```

### 示例 3: 多尺度配置 (ResNet50 + FPN + Multi-Head)
```python
model = dict(
    backbone=dict(
        type="ResNet50",
        pretrain=True,
        output_index=[1, 2, 3],  # 多层输出
    ),
    neck=dict(
        type="FPN",
        input_dims=[256, 512, 1024],
        output_dims=128,
        UAV_output_index=[0, 1, 2],  # 使用所有层
        Satellite_ouput_index=2,      # 只用最高层
    ),
    head=dict(
        type="MultiGroupFusionHead",
        muti_level_nums=3,  # 对应3个UAV特征层
        input_ndim=128,
        mid_ndim=128,
        head_pool="avg",
    ),
    postprocess=dict(
        upsample_to_original=True,
        upsample_method="NearstUpsample",
        out_stride=1,
    ),
)
```

### 示例 4: 研究配置 (DINOv2-S + 注意力融合)
```python
model = dict(
    backbone=dict(
        type="DINOv2-S",
        pretrain=True,
        output_index=[0],
    ),
    neck=dict(
        type="CCN",
        output_dims=128,
        UAV_output_index=[0],
        Satellite_ouput_index=0,
    ),
    head=dict(
        type="CrossAttentionFusion",  # 注意力机制
    ),
    postprocess=dict(
        upsample_to_original=False,
    ),
)
```

---

## 模块组合建议

### 按任务类型选择

#### 1. 快速原型 (Baseline)
```
Backbone: ViT-S
Neck: CCN (output_dims=128)
Head: SingleGroupFusionHead
PostProcess: False
```

#### 2. 最佳性能 (SOTA)
```
Backbone: DINOv2-B / DINOv2-L
Neck: CCN (output_dims=256)
Head: MultiEnhanceGroupFusionHead (enable_reg=True)
PostProcess: TransConvUpsample
```

#### 3. 实时推理 (Fast)
```
Backbone: PvT-T / ConvNeXt-T
Neck: CCN (output_dims=64)
Head: DepthwiseFusion
PostProcess: False
```

#### 4. 多尺度任务
```
Backbone: ResNet50 / PvT-S (output_index=[1,2,3])
Neck: FPN / PAFPN
Head: MultiGroupFusionHead
PostProcess: NearstUpsample
```

### 按显存大小选择

| 显存 | Backbone | Neck | Head | Batch Size |
|------|---------|------|------|-----------|
| 8GB | PvT-T, ViT-S | CCN(64) | SingleGroupFusion | 4-6 |
| 12GB | PvT-S, DINOv2-S | CCN(128) | MultiGroupFusion | 6-8 |
| 24GB | DINOv2-B, ResNet50 | FPN | MultiEnhanceGroupFusion | 10-16 |
| 48GB | DINOv2-L | PAFPN | CrossAttentionFusion | 16-32 |

---

## 参数说明

### 通用参数

| 参数 | 含义 | 常用值 | 说明 |
|------|------|--------|------|
| `pretrain` | 是否加载预训练 | True | ImageNet/自监督预训练 |
| `output_index` | 使用哪几层输出 | [0] or [1,2,3] | 单层或多层 |
| `output_dims` | Neck输出维度 | 64/128/256 | 越大特征越强 |
| `input_ndim` | Head输入维度 | 同Neck输出 | 自动匹配 |
| `mid_ndim` | Head中间维度 | 64/128/256 | 控制容量 |
| `enable_reg` | 启用回归分支 | False/True | 精细定位 |
| `head_pool` | 池化方式 | "avg"/"max" | 特征聚合 |

### 高级参数

| 参数 | 含义 | 典型值 | 场景 |
|------|------|--------|------|
| `share` | Backbone权重共享 | False/True | 减少参数 |
| `frozen` | 冻结Backbone | False/True | 微调 |
| `out_scale` | 输出缩放 | 0.001 | 数值稳定 |
| `scale_learnable` | 缩放可学习 | True | 自适应 |
| `padding` | 交叉相关padding | True | 边界处理 |

---

## 实验建议

### 消融实验

1. **Backbone消融**:
   ```
   ViT-S vs PvT-S vs DINOv2-S
   ```

2. **Neck消融**:
   ```
   CCN vs FPN vs PAFPN vs None
   ```

3. **Head消融**:
   ```
   SingleGroupFusion vs MultiGroupFusion vs CrossAttention
   ```

4. **PostProcess消融**:
   ```
   False vs NearstUpsample vs TransConvUpsample
   ```

### 性能优化

1. **提升精度**: 增大特征维度 (128→256)
2. **加速推理**: 减小特征维度 (128→64), 使用轻量级模块
3. **降低显存**: 共享Backbone权重, 减小batch size
4. **提升泛化**: 使用DINOv2, 启用数据增强

---

## 常见组合

| 论文/方法 | Backbone | Neck | Head | PostProcess |
|----------|---------|------|------|------------|
| FPI Baseline | MixCvT-13 | FPN | SingleGroupFusion | False |
| ViT Baseline | ViT-S | CCN | SingleGroupFusion | False |
| Multi-Scale | ResNet50 | FPN | MultiGroupFusion | NearstUpsample |
| Lightweight | PvT-T | CCN | DepthwiseFusion | False |
| DINOv2 (新) | DINOv2-S | CCN | SingleGroupFusion | False |

---

**创建时间**: 2025-10-24
**项目路径**: `/Users/demea13/Desktop/工作/跨视角定位/DRL/`
