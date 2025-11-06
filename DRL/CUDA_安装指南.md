# CUDA 版本选择指南 - PyTorch 2.0.1

## PyTorch 2.0.1 支持的 CUDA 版本

PyTorch 2.0.1 官方支持以下 CUDA 版本：
- **CUDA 11.7** 
- **CUDA 11.8** (推荐)

## 🎯 推荐配置

### 方案1：CUDA 11.8 (推荐)
```bash
# 1. 下载安装 CUDA 11.8
# 从 NVIDIA 官网下载: https://developer.nvidia.com/cuda-11-8-0-download-archive

# 2. 安装 PyTorch 2.0.1 with CUDA 11.8
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118
```

### 方案2：CUDA 11.7
```bash
# 1. 下载安装 CUDA 11.7
# 从 NVIDIA 官网下载: https://developer.nvidia.com/cuda-11-7-0-download-archive

# 2. 安装 PyTorch 2.0.1 with CUDA 11.7
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu117
```

### 方案3：CPU Only (无需 CUDA)
如果你使用 macOS 或没有 GPU：
```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
```

## 📋 检查当前 CUDA 版本

### 查看系统已安装的 CUDA 版本
```bash
# 方法1: 使用 nvcc
nvcc --version

# 方法2: 使用 nvidia-smi
nvidia-smi

# 方法3: 查看 CUDA 安装目录
cat /usr/local/cuda/version.txt  # Linux
```

### 检查 PyTorch 识别的 CUDA 版本
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); \
           print(f'CUDA available: {torch.cuda.is_available()}'); \
           print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
```

## ⚙️ CUDA 兼容性说明

### 向后兼容性
- PyTorch 2.0.1 (cu118) 可以在 **CUDA 12.x** 环境中运行
- NVIDIA 驱动支持向后兼容，新驱动可以运行旧版本 CUDA toolkit

### 最低 GPU 驱动版本要求
- **CUDA 11.8**: 需要 NVIDIA Driver >= 450.80.02 (Linux) / 452.39 (Windows)
- **CUDA 11.7**: 需要 NVIDIA Driver >= 450.80.02 (Linux) / 452.39 (Windows)

## 🔧 完整安装步骤 (Linux/Windows GPU 环境)

### Step 1: 检查 GPU 和驱动
```bash
# 查看 GPU 型号
lspci | grep -i nvidia

# 查看驱动版本
nvidia-smi
```

### Step 2: 安装 CUDA Toolkit 11.8
```bash
# Ubuntu/Debian 示例
wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run
sudo sh cuda_11.8.0_520.61.05_linux.run

# 或使用包管理器
# Ubuntu:
sudo apt-get install cuda-11-8

# CentOS/RHEL:
sudo yum install cuda-11-8
```

### Step 3: 配置环境变量
```bash
# 添加到 ~/.bashrc 或 ~/.zshrc
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH

# 使配置生效
source ~/.bashrc
```

### Step 4: 安装 PyTorch
```bash
# 创建虚拟环境
conda create -n uav_loc python=3.10
conda activate uav_loc

# 安装 PyTorch 2.0.1 with CUDA 11.8
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118

# 验证安装
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Step 5: 安装 DRL 项目依赖
```bash
cd /path/to/DRL
pip install -r requirements.txt
```

## 🍎 macOS 用户

macOS 不支持 CUDA (Apple Silicon 使用 Metal Performance Shaders)。

**建议配置：**
```bash
# 使用 CPU 版本
conda create -n uav_loc python=3.10
conda activate uav_loc
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
pip install -r requirements.txt

# 训练时会自动使用 CPU
python train.py --config configs/xxx.py
```

## 🐳 Docker 环境 (推荐用于服务器部署)

使用官方 NVIDIA PyTorch 镜像：
```bash
# 拉取包含 CUDA 11.8 和 PyTorch 2.0.1 的镜像
docker pull pytorch/pytorch:2.0.1-cuda11.8-cudnn8-runtime

# 运行容器
docker run --gpus all -it -v /path/to/DRL:/workspace \
    pytorch/pytorch:2.0.1-cuda11.8-cudnn8-runtime bash

# 在容器内安装依赖
cd /workspace
pip install -r requirements.txt
```

## 🔍 常见问题

### Q1: 我的 CUDA 是 12.x，可以用吗？
**A:** 可以！安装 PyTorch 2.0.1 cu118 版本，它可以在 CUDA 12.x 环境中运行。

### Q2: 提示 "CUDA out of memory" 怎么办？
**A:** 
- 减小 batch_size (在配置文件中修改)
- 使用 gradient accumulation
- 使用混精度训练 (`autocast=True`)

### Q3: 如何同时支持多个 CUDA 版本？
**A:** 使用 conda 环境隔离不同版本：
```bash
# CUDA 11.8 环境
conda create -n torch_cu118 python=3.10
conda activate torch_cu118
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
```

## 📚 参考资料

- NVIDIA CUDA Toolkit Archive: https://developer.nvidia.com/cuda-toolkit-archive
- PyTorch Installation Guide: https://pytorch.org/get-started/locally/
- PyTorch Previous Versions: https://pytorch.org/get-started/previous-versions/
- CUDA Compatibility Guide: https://docs.nvidia.com/deploy/cuda-compatibility/
