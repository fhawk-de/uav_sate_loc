# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research codebase for **Drone Referring Localization (DRL)**, which performs UAV self-localization by matching drone (UAV) images with satellite imagery. The project implements a Feature Position Interaction (FPI) method using deep learning to localize UAV positions on satellite maps.

**Key Task**: Given a UAV-view image and a satellite-view image, predict the precise location of the UAV within the satellite image using heatmap-based localization.

## Common Commands

### Training
```bash
# Train a model using a specific config
python train.py --config configs/Head/ViTS_CCN_SGF_Balance_cr1_nw15.py --name <experiment_name>

# Full training and testing pipeline
bash train_test_local.sh
```

Before training, you must:
1. Create the checkpoints directory: `mkdir checkpoints`
2. Update paths in config files: `pretrain_path`, `train_dir`, `val_dir`, `test_dir`

### Testing and Evaluation
```bash
# Navigate to checkpoint directory and run evaluation
cd checkpoints/<experiment_name>
python test_meter.py --config <config_filename>

# Example for baseline evaluation
cd checkpoints/baseline
python test.py --test_dir <dataset_root>/test
python test_meter.py --config <config_name>
```

### Model Analysis
```bash
# Calculate inference time, parameters, and GFLOPs
bash Calc_inferTime_Params_GMacs.sh
```

## Architecture Overview

The codebase follows a **modular pipeline design** with four main stages:

### 1. Backbone (Feature Extraction)
- **Location**: `models/Backbone/`
- **Purpose**: Extracts features from UAV and satellite images
- **Key Components**:
  - Supports multiple backbones: ViT (ViT-S, ViT-B), PVT, CvT, ConvNeXt, ResNet50, EfficientNet
  - **MixFormer**: Special unified backbone that processes both views jointly
  - **Separate Backbones**: Most configs use separate backbones for UAV and satellite (can be weight-shared)

### 2. Neck (Feature Processing)
- **Location**: `models/Neck/`
- **Purpose**: Processes backbone features before fusion
- **Key Components**:
  - `CCN` (Channel Convert Neck): Adjusts channel dimensions
  - `FPN` variants: Multi-scale feature pyramid networks
  - Controlled by `UAV_output_index` and `Satellite_ouput_index` in configs

### 3. Head (Feature Fusion)
- **Location**: `models/Head/`
- **Purpose**: Fuses UAV and satellite features to produce heatmaps
- **Key Fusion Methods**:
  - `SingleGroupFusionHead` (SGF): Groups features for efficient fusion
  - `ChannelEmbedding` (CE): Embeds features in channel space
  - `AttentionFusion` variants (SA/MSA/SSA): Self-attention based fusion
  - `GroupFusion`: Multi-group fusion strategies

### 4. PostProcess (Output Refinement)
- **Location**: `models/PostProcess/`
- **Purpose**: Upsamples predictions to original resolution
- **Configuration**: Controlled by `upsample_to_original` flag

### Main Model Flow
```python
# models/taskflow.py - FPI class
z = uav features from backbone
x = satellite features from backbone
neck_z = neck_uav(z)  # Process UAV features
neck_x = neck_satellite(x)  # Process satellite features
cls_out, reg_out = head(neck_z, neck_x)  # Fusion and heatmap generation
# Optional: upsample to original resolution
```

## Configuration System

Configs use **mmcv Config** format (Python dicts) located in `configs/` organized by experiment type:

### Config Structure
1. **model**: Backbone, neck, head, and loss configuration
2. **data_config**: Batch size, dataset paths, image dimensions (UAVhw, Satellitehw)
3. **pipline_config**: Data augmentation pipelines for training
4. **lr_config**: Learning rate, scheduler type, warmup settings
5. **train_config**: Training epochs, autocast (mixed precision)
6. **test_config**: Test batch size, checkpoint path, filterR (Hanning filter radius)
7. **checkpoint_config**: Save intervals, when to start saving, only_save_best flag
8. **Runtime**: log_interval, load_from, seed

### Key Config Parameters
- **center_R**: Positive sample radius around ground truth (typically 1, 7, 15, 31)
- **neg_weight**: Weight for negative samples in BalanceLoss (typically 15)
- **filterR**: Hanning filter radius for test-time smoothing (typically 1)
- **UAVhw / Satellitehw**: Input image dimensions (e.g., [128,128] and [384,384])

## Loss Functions

Located in `losses/`:
- **BalanceLoss** (most common): Balances positive/negative samples using center_R and neg_weight
- **FocalLoss**: Handles class imbalance
- **LocSmoothL1Loss**: Regression loss for location bias refinement
- **CenterBalanceLoss**: Variant with center-focused weighting

Two outputs:
- `cls_loss`: Classification loss on heatmap prediction
- `loc_loss` or `reg_loss`: Optional regression loss for sub-pixel refinement

## Dataset Structure

Uses **UL14 dataset** with custom dataloaders in `datasets/`:
- **SiamUAVCenter**: Training dataloader (returns UAV image, satellite image, and ground truth ratios)
- **SiamUAV_val**: Validation dataloader
- **SiamUAV_test**: Test dataloader with GPS metadata

Expected dataset format:
```
UL14/
  train/PlaceName_Height_Index/
    UAV/0.JPG
    Satellite/0.tif
  test/PlaceName_Height_Index/
    UAV/0.JPG
    Satellite/0.jpg, 1.jpg, ...
    GPS_info.json
    label.json
```

## Evaluation Metrics

The codebase computes three main metrics (in `test_meter.py` and `train.py`):

1. **RDS (Relative Distance Score)**: Main metric, measures localization accuracy
2. **MA@K (Meter Accuracy at K meters)**: Percentage of samples within K meters (K = 1, 3, 5, 10, 20, 30, 50, 100)
3. **SDM (Spatial Distance Metric)**: Alternative distance-based metric

## Experiment Organization

Configs are organized by ablation study:
- `#Backbone/`: Different backbone architectures
- `#Structure/` or `Head/`: Different fusion head architectures
- `Pretrain/`: Pretraining experiments
- `Augment/`: Data augmentation ablations
- `UAVSize/`: Input resolution experiments
- `Up2ori/`: Output upsampling experiments

## Important Implementation Details

1. **Mixed Precision Training**: Controlled by `train_config["autocast"]` - use `GradScaler` for gradient scaling
2. **Checkpoint Saving**: Best model saved based on validation RDS; configurable save intervals
3. **Data Augmentation**: Separate pipelines for UAV (RandomErasing, RotateAndCrop) and Satellite (RandomCrop with cover_rate)
4. **Test-time Filtering**: Hanning window filtering (`filterR`) smooths heatmap predictions
5. **Pretrained Weights**: Load via `load_from` config parameter (typically ImageNet-pretrained backbones)

## Key Files to Modify

- **New model components**: Add to respective folders (`models/Backbone/`, `models/Head/`, `models/Neck/`)
- **New loss functions**: Add to `losses/` and register in `losses/make_loss.py`
- **New augmentations**: Add to `datasets/Augmentation.py`
- **Experiment configs**: Create new config in appropriate `configs/` subdirectory
