# DINOv2-B Backbone Configuration for DRL
# Model: DINOv2 with ViT-B/14 (768-dim embeddings)
# Task: Drone Referring Localization

# 1. 模型配置(models) =========================================
model = dict(
    backbone=dict(
        type="DINOv2-B",  # DINOv2 Base variant
        pretrain=True,    # Load pretrained weights from Facebook
        output_index=[0], # Use last layer features
    ),
    neck=dict(
        type="CCN",  # Channel Convert Neck
        output_dims=128,  # Convert to 128 channels
        UAV_output_index=[0],
        Satellite_ouput_index=0,
    ),
    head=dict(
        type="SingleGroupFusionHead",
        head_pool="avg",
    ),
    postprocess=dict(
        upsample_to_original=False,
    ),
    loss=dict(
        cls_loss=dict(type="BalanceLoss", center_R=1, neg_weight=15),
    ),
)


# 2. 数据集配置(datasets) =========================================
data_config = dict(
    batchsize=6,  # Smaller batch size for larger model
    num_worker=8,
    val_batchsize=6,
    train_dir="/Users/demea13/Desktop/工作/跨视角定位/datasets/map2019/train",
    val_dir="/Users/demea13/Desktop/工作/跨视角定位/datasets/map2019/merge_test_700-1800_cr0.95_stride100",
    test_dir="/Users/demea13/Desktop/工作/跨视角定位/datasets/map2019",
    test_mode='merge_test_700-1800_cr0.95_stride100', # test_SR_super merge_test_700-1800_cr0.95_stride100
    # test_mode="test_SR",  # 使用test_SR测试集
    UAVhw=[224, 224],  # DINOv2 works best with 224x224
    Satellitehw=[448, 448],
)

pipline_config = dict(
    train_pipeline=dict(
        UAV=dict(
            RandomErasing=dict(probability=0.3),
            RandomResize=dict(img_size=data_config["UAVhw"]),
            ToTensor=dict(),
        ),
        Satellite=dict(
            RandomCrop=dict(cover_rate=0.85, map_size=(512, 1000)),
            RandomResize=dict(img_size=data_config["Satellitehw"]),
            ToTensor=dict(),
        ),
    ),
)

# 3. 训练策略配置(schedules) =========================================
lr_config = dict(
    lr=8.0e-5,  # Lower LR for larger DINOv2-B
    type="cosine",
    warmup_iters=500,
    warmup_ratio=0.01
)
train_config = dict(
    autocast=True,  # Use mixed precision
    num_epochs=12
)
test_config = dict(
    num_worker=8,
    filterR=1,
    checkpoint="output/net_best.pth",
)

# 4. 运行配置(runtime) =========================================
checkpoint_config = dict(
    interval=1,
    epoch_start_save=6,
    only_save_best=True,
)
log_interval = 50
load_from = None
resume_from = None
debug = True
seed = 666
