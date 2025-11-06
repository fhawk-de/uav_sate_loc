# 跨视角定位项目 - Cross-View Localization

本项目包含了基于无人机（UAV）与卫星图像匹配的跨视角定位系统的多个实现方案。

## 📋 项目概述

本项目主要包含两个核心实现方案：
1. **DRL (Drone Referring Localization)** - 基于异质空间特征交互的无人机自定位方法
2. **OS-FPI (One-Stream Feature Pyramid Interaction)** - 基于单流网络从粗到细的无人机地理定位方法

此外，项目还集成了多个辅助技术模块，包括特征匹配、图像超分辨率等。

## 🗂️ 项目结构

```
跨视角定位/
├── DRL/                    # DRL项目主目录
│   ├── CascadeLocalization/  # DRL-级联定位方案
│   ├── models/              # 模型定义（包含DINOv2/3主干网络）
│   ├── configs/             # 训练配置文件
│   └── README.md            # DRL详细文档
├── OS-FPI/                  # OS-FPI项目主目录
│   ├── models/              # 模型定义（包含DINOv2/3主干网络）
│   ├── configs/             # 训练配置文件
│   └── README.md            # OS-FPI详细文档
├── SwinIR/                  # 图像超分辨率模块
├── LightGlue/               # 特征点匹配模块
├── dinov2/                  # DINOv2模型库
└── datasets/                # 数据集目录
```

## 🚀 方案详情

### 1. DRL-级联定位方案

**位置**: `DRL/CascadeLocalization/`

**技术路线**:
- **第一阶段**: DRL模型进行初步粗定位
- **第二阶段**: 使用SIFT等传统特征点提取 + SuperGlue特征点匹配进行精细化定位
- **增强技术**: 
  - 图像金字塔技术提高特征点质量
  - SwinIR图像超分辨率技术提升图像质量，进而提高特征点与匹配点质量

**核心文件**:
- `refiner_enhanced.py` - 增强版精细化模块
- `refiner_homography.py` - 单应性矩阵精细化模块
- `config.py` - 级联定位配置
- `example_usage.py` - 使用示例

**使用方法**:
```python
from CascadeLocalization.refiner_enhanced import EnhancedRefiner
from CascadeLocalization.config import CascadeConfig

# 加载配置
config = CascadeConfig.get_preset("superpoint")

# 初始化精细化模块
refiner = EnhancedRefiner(config)

# 执行精细化（需要先有DRL粗定位结果）
refined_x, refined_y, info = refiner.refine(
    uav_img, satellite_img, coarse_x, coarse_y
)
```

**详细文档**: 请参考 `DRL/CascadeLocalization/example_usage.py` 和 `DRL/CascadeLocalization/example_config.py`

### 2. DRL训练方案（含DINOv2/3主干网络）

**位置**: `DRL/`

**主要特性**:
- 支持多种主干网络替换方案
- **DINOv2集成**: 已集成DINOv2-S/B/L/G四种变体作为主干网络
- **DINOv3集成**: 支持DINOv3作为主干网络（详见配置）

**支持的DINOv2变体**:
- DINOv2-S (Small): 384维, ~21M参数
- DINOv2-B (Base): 768维, ~86M参数  
- DINOv2-L (Large): 1024维, ~300M参数
- DINOv2-G (Giant): 1536维, ~1.1B参数

**配置文件示例**:
```python
# configs/#Backbone/DINOv2B_CCN_SGF_Balance_cr1_nw15.py
backbone=dict(
    type="DINOv2-B",  # 或 "DINOv2-S", "DINOv2-L", "DINOv2-G"
    pretrain=True,
    output_index=[0]
)
```

**训练命令**:
```bash
cd DRL
python train.py --config configs/#Backbone/DINOv2B_CCN_SGF_Balance_cr1_nw15.py
```

**详细文档**: 
- 主干网络集成指南: `DRL/说明文档/DINOv2集成指南.md`
- 模块选择指南: `DRL/说明文档/DRL模块选择指南.md`
- 项目阅读指导: `DRL/说明文档/项目阅读指导.md`

**⚠️ 重要说明**: 
- DINOv2/3主干网络的训练效果目前低于基础模型（MixCvT13）
- 详细配置差异分析请参考: `DRL/my_config/配置差异分析报告.md`

### 3. OS-FPI方案

**位置**: `OS-FPI/`

**主要特性**:
- **基础性能**: 基础指标高于DRL模型
- **主干网络支持**: 同样支持DINOv2/3主干网络替换方案
- **Adapt微调策略**: 正在实现基于Adapt块的微调方案

**Adapt微调策略**:
- 在原本的基础骨干网络上加入Adapt块
- 冻结原本网络参数，只训练Adapt块
- 这是一种参数高效的微调方法，适合在有限资源下进行模型适配

**⚠️ 重要说明**:
- DINOv2/3主干网络的训练效果目前低于基础模型
- Adapt微调策略正在训练中，结果待定

**训练命令**:
```bash
cd OS-FPI
bash train_test_local.sh
```

**详细文档**: 请参考 `OS-FPI/README.md`

## 📊 方案对比

| 方案 | 基础性能 | DINOv2/3支持 | 级联定位 | Adapt微调 | 状态 |
|------|---------|-------------|---------|----------|------|
| DRL基础 | 基准 | ❌ | ❌ | ❌ | ✅ 已完成 |
| DRL+DINOv2/3 | 低于基准 | ✅ | ❌ | ❌ | ✅ 已完成 |
| DRL-级联 | - | ❌ | ✅ | ❌ | ✅ 已完成 |
| OS-FPI基础 | 高于DRL | ❌ | ❌ | ❌ | ✅ 已完成 |
| OS-FPI+DINOv2/3 | 低于基准 | ✅ | ❌ | ❌ | ✅ 已完成 |
| OS-FPI+Adapt | - | ✅ | ❌ | ✅ | 🚧 训练中 |

## 🔧 环境配置

### 基础要求
- Python 3.7+
- GPU Memory >= 8GB
- PyTorch 2.0.0+ (推荐CUDA 11.8)
- CUDA 11.8

### 安装步骤

1. **创建虚拟环境**:
```bash
conda create -n cross_view_loc python=3.9 -y
conda activate cross_view_loc
```

2. **安装PyTorch**:
```bash
# 根据您的系统选择
# Apple Silicon (M1/M2/M3):
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 -c pytorch -y

# Intel芯片:
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 -c pytorch -y
```

3. **安装依赖**:
```bash
# 安装通用依赖
pip install -r requirements.txt

# DRL项目依赖
cd DRL
pip install -r requirements.txt

# OS-FPI项目依赖
cd ../OS-FPI
pip install -r requirement.txt
```

**详细配置说明**: 请参考 `项目说明.txt`

## 📚 数据集

本项目使用UL14和University-Release数据集。数据集结构如下：

```
datasets/
├── map2019/              # Map2019数据集
│   ├── train/           # 训练集
│   ├── val/             # 验证集
│   └── test/            # 测试集
└── University-Release/  # University数据集
    ├── train/
    └── test/
```

**数据集获取**: 
- DRL数据集: 请参考 `DRL/docs/request.md`
- 数据集说明: 请参考 `datasets/map2019/数据集说明.txt`

## 🎯 使用指南

### DRL项目

1. **训练基础模型**:
```bash
cd DRL
bash train_test_local.sh
```

2. **训练DINOv2主干网络**:
```bash
python train.py --config configs/#Backbone/DINOv2B_CCN_SGF_Balance_cr1_nw15.py
```

3. **使用级联定位**:
```python
from CascadeLocalization.refiner_enhanced import EnhancedRefiner
# 详见 CascadeLocalization/example_usage.py
```

### OS-FPI项目

1. **训练基础模型**:
```bash
cd OS-FPI
bash train_test_local.sh
```

2. **训练DINOv2主干网络**:
```bash
# 修改配置文件中的backbone类型
python train.py --config <your_dinov2_config.py>
```

## 📝 重要说明

### 性能对比

1. **基础模型性能**:
   - OS-FPI基础模型指标 > DRL基础模型
   - 两者都作为项目的基准方案

2. **DINOv2/3主干网络**:
   - **当前状态**: DRL和OS-FPI中使用DINOv2/3作为主干网络的训练效果均低于基础模型
   - **可能原因**: 
     - 特征维度不匹配
     - 训练策略需要调整
     - 预训练权重适配问题
   - **解决方案**: 正在通过配置优化和Adapt微调策略进行改进

3. **Adapt微调策略**:
   - **当前状态**: OS-FPI项目正在实现并训练Adapt微调方案
   - **预期效果**: 通过参数高效微调，在保持基础网络性能的同时，提升对特定任务的适配能力

### 技术细节

- **级联定位**: 结合了深度学习粗定位和传统特征匹配精细化，提高了定位精度
- **图像超分**: 使用SwinIR技术提升图像质量，改善特征点提取和匹配效果
- **特征匹配**: 使用SuperGlue和LightGlue进行高质量特征点匹配

## 📖 相关文档

- **DRL项目**: 
  - 主README: `DRL/README.md`
  - DINOv2集成指南: `DRL/说明文档/DINOv2集成指南.md`
  - 模块选择指南: `DRL/说明文档/DRL模块选择指南.md`

- **OS-FPI项目**:
  - 主README: `OS-FPI/README.md`
  - 网络结构: `OS-FPI/NETWORK_STRUCTURE.md`

- **辅助模块**:
  - SwinIR: `SwinIR/README.md`
  - LightGlue: `LightGlue/README.md`

## 🤝 贡献

本项目包含多个研究方向的实现，欢迎提出问题和建议。

## 📄 许可证

各子项目遵循各自的许可证：
- DRL: Apache 2.0
- OS-FPI: 详见各项目LICENSE文件
- SwinIR: 详见 `SwinIR/LICENSE`
- LightGlue: 详见 `LightGlue/LICENSE`

## 📧 联系方式

如有问题，请参考各子项目的README文档或提交Issue。

---

**最后更新**: 2025年1月

**项目状态**: 
- ✅ DRL基础模型: 已完成
- ✅ DRL+DINOv2/3: 已完成（性能待优化）
- ✅ DRL-级联定位: 已完成
- ✅ OS-FPI基础模型: 已完成
- ✅ OS-FPI+DINOv2/3: 已完成（性能待优化）
- 🚧 OS-FPI+Adapt微调: 训练中

