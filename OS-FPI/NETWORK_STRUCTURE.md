# OS-FPI 网络结构分析

## 项目概述

**OS-FPI (One-Stream Feature Pyramid Interaction)** 是一个用于无人机地理定位的粗到细（Coarse-to-Fine）单流网络。

**任务目标**: 给定无人机图像（UAV）和卫星图像（Satellite），在卫星图像中定位无人机的位置。

## 整体网络架构

```
Input: UAV Image (z) + Satellite Image (x)
    ↓
[Backbone: Transformer/CNN]
    ↓
[Neck: Feature Pyramid Network]
    ↓
[Head: Cross-correlation + Classification/Localization]
    ↓
Output: Classification Map (cls) + Localization Map (loc)
```

## 详细网络结构

### 1. 主模型结构 (`models/model.py`)

#### 1.1 SiamUAV_Transformer_Model (Transformer版本)

这是项目的主要模型架构，用于Transformer backbone：

```python
SiamUAV_Transformer_Model
├── model_uav: build_transformer
│   └── 单流Transformer，同时处理UAV和Satellite图像
│       ├── 输入: (x: Satellite, z: UAV)
│       └── 输出: features字典 {x: [feat1, feat2, feat3], z: [feat1, feat2, feat3]}
├── model_neck: Neck模块
│   ├── GC: 简单全局相关
│   ├── WAMF: 加权自适应多特征融合
│   └── X_FPN_ASPP_conv_12_24_32_HEAD_Z0_xy: FPN+ASPP+定位头
└── 输出: (cls, loc)
    ├── cls: 分类热力图
    └── loc: 位置偏移图 (可选)
```

#### 1.2 SiamUAV_CNN_Model (CNN版本)

用于CNN backbone的模型结构：

```python
SiamUAV_CNN_Model
├── model_uav: build_CNN (UAV特征提取)
├── model_satellite: build_CNN (Satellite特征提取, opt.share=False时)
└── head: SiamFC_HEAD (特征匹配)
```

### 2. Backbone架构 (`models/Backbone/`)

#### 2.1 Transformer Backbone

**支持的Transformer类型**:
- **Deit-S**: Data-efficient Image Transformer Small
- **Vit-S**: Vision Transformer Small  
- **Swin-Transformer-S**: Swin Transformer Small
- **os_pcpvt_small**: One-Stream Pyramid Vision Transformer Small (默认)

**关键特性**:
- **单流架构**: 同时处理UAV和Satellite图像
- **多尺度特征**: 提取3个尺度的特征图 [C3, C4, C5]
  - C3: 64通道
  - C4: 128通道  
  - C5: 320通道

**输入尺寸**:
- UAV: 96×96
- Satellite: 384×384

#### 2.2 CNN Backbone

**支持的CNN类型**:
- **Resnet50**: 标准ResNet50
- **Resnest50**: ResNeSt50

**特征提取**: 
- 提取最后一层特征图 C5
- 步长调整为1，保持空间分辨率

### 3. Neck模块 (`models/model_neck_query.py`)

#### 3.1 GC (Global Correlation)

最简单的neck结构：
```python
GC
├── 输入: feature_in["x"][2], feature_in["z"][2]  # 使用C5特征
├── SiamFC_HEAD: 快速交叉相关
└── 输出: cls热力图
```

#### 3.2 WAMF (Weight-Adaptive Multi-Feature Fusion)

加权自适应多特征融合：
```python
WAMF
├── FPN: PyramidFeatures (上采样融合多尺度特征)
│   └── 输入: [C3, C4, C5] -> 输出: P3 (64通道)
├── FPN2: 对UAV特征也做FPN处理
├── SiamFC_HEAD: 在3个尺度上进行交叉相关
├── 加权融合: w1[0]*feat0 + w1[1]*feat1 + w1[2]*feat2
└── 输出: cls热力图
```

#### 3.3 X_FPN_ASPP_conv_12_24_32_HEAD_Z0_xy

最复杂的neck结构，包含定位分支：
```python
X_FPN_ASPP_conv_12_24_32_HEAD_Z0_xy
├── FPN: PyramidFeatures
│   └── 融合多尺度特征，输出128通道
├── ASPP: Atrous Spatial Pyramid Pooling
│   ├── 膨胀率: [12, 24, 32]
│   └── 输出: 64通道
├── Classification Branch
│   └── SiamFC_HEAD: 使用C3特征和ASPP输出进行匹配
└── Localization Branch
    └── project_xy: 预测位置偏移 (2通道)
        ├── Conv2d(64->32) + BN + ReLU
        └── Conv2d(32->2)  # (dx, dy)
```

### 4. Head模块 (`models/head.py`)

#### 4.1 SiamFC_HEAD

标准Siamese网络头部，用于快速交叉相关：
```python
SiamFC_HEAD
├── _fast_xcorr: 快速交叉相关
│   ├── 输入: z (kernel), x (search)
│   ├── 使用分组卷积实现互相关
│   └── padding = zh // 2 (保持尺寸)
└── 输出: 相似度热力图 × out_scale (0.01)
```

#### 4.2 其他Head变体

- **SiamFC_HEAD_tree**: 同时输出cls和loc
- **SiamRPN_HEAD**: RPN风格的头，用于目标检测
- **cross_HEAD**: 使用交叉注意力机制

### 5. 特征金字塔网络 (`models/neck.py`)

#### 5.1 PyramidFeatures (FPN)

标准特征金字塔网络：
```python
PyramidFeatures
├── P5: C5 -> Conv1x1 -> Upsample -> P5_2
├── P4: C4 + P5_up -> Conv1x1 -> Upsample -> P4_2
├── P3: C3 + P4_up -> Conv1x1 -> P3_2
└── 输出: [P3, P4, P5]  # 多尺度特征
```

#### 5.2 PANET

路径聚合网络（Path Aggregation Network）：
```python
PANET
├── 自上而下路径: FPN标准路径
├── 自下而上路径: 
│   ├── N2: P3
│   ├── N3: N2_down + P4
│   └── N4: N3_down + P5
└── 输出: [N2, N3, N4]
```

#### 5.3 ASPP (Atrous Spatial Pyramid Pooling)

空洞空间金字塔池化：
```python
ASPP
├── 输入: 特征图
├── 并行分支:
│   ├── Conv1x1 (标准卷积)
│   ├── ASPPConv (膨胀率=12)
│   ├── ASPPConv (膨胀率=24)
│   └── ASPPConv (膨胀率=32)
├── Concat: 拼接所有分支
└── Project: Conv1x1 -> BN -> ReLU -> Dropout
```

### 6. 数据流

#### 6.1 训练/推理流程

```
1. 输入处理
   ├── UAV Image (z): 96×96×3
   └── Satellite Image (x): 384×384×3

2. Backbone特征提取
   ├── 单流Transformer同时处理z和x
   └── 输出多尺度特征:
       ├── x: [[C3, C4, C5], ...]
       └── z: [[C3, C4, C5], ...]

3. Neck处理
   ├── 多尺度特征融合 (FPN)
   ├── 上下文增强 (ASPP, 可选)
   └── 特征对齐

4. Head匹配
   ├── 交叉相关计算相似度
   ├── 生成分类热力图 (cls)
   └── 生成位置偏移图 (loc, 可选)

5. 输出后处理
   ├── 插值到目标尺寸 (384×384)
   ├── Sigmoid激活 (cls)
   └── 生成最终预测
```

### 7. 配置参数 (`opts.yaml`)

**关键配置**:
```yaml
backbone: os_pcpvt_small          # Backbone类型
neck: X_FPN_ASPP_conv_12_24_32_HEAD_Z0_xy  # Neck类型
UAVhw: [96, 96]                  # UAV图像尺寸
Satellitehw: [384, 384]          # Satellite图像尺寸
share: 0                         # 是否共享backbone
centerR: 33                      # 中心区域半径
```

## 网络特点

### 1. 单流架构
- 不同于传统的双流Siamese网络，OS-FPI使用单流Transformer同时处理两个输入
- 更高效的参数共享和特征交互

### 2. 多尺度特征
- 提取3个尺度的特征图（C3, C4, C5）
- 通过FPN融合多尺度信息

### 3. 粗到细定位
- 首先通过分类热力图进行粗定位
- 再通过位置偏移图进行细定位

### 4. 上下文增强
- 使用ASPP模块增强感受野
- 多尺度空洞卷积捕获不同尺度的上下文信息

## 损失函数

根据代码结构推断：
- **分类损失**: 可能是平衡损失 (balanceLoss.py)
- **定位损失**: Smooth L1损失 (loc_loss: smooth_l1_loss)
- **Triplet损失**: 可能用于特征学习 (triplet_loss.py)

## 总结

OS-FPI网络是一个专为无人机地理定位设计的端到端深度学习网络，具有以下特点：

1. **单流Transformer架构**: 高效处理跨视角匹配
2. **多尺度特征金字塔**: 捕获不同尺度的语义信息
3. **粗到细定位策略**: 先分类后定位，提高精度
4. **灵活的模块化设计**: 支持多种backbone和neck组合

网络通过将UAV图像与卫星图像进行匹配，在卫星图像上生成相似度热力图，从而实现无人机的精确定位。

