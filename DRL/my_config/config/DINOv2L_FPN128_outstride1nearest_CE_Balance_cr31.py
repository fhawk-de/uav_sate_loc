# DINOv2-L Backbone Configuration for DRL (Fixed Version)
# Model: DINOv2 with ViT-L/14 + FPN + ChannelEmbedding
# Task: Drone Referring Localization
# Fixed: Aligned with MixCvT13 successful configuration

# 1. 模型配置(models) =========================================
model = dict(
    backbone=dict(
        type="DINOv2-L",  # DINOv2 Large variant
        pretrain=True,    # Load pretrained weights from Facebook
        output_index=[0, 1, 2],  # ✅ 使用多层特征（与MixCvT13一致）
    ),
    neck=dict(
        type="FPN_I3",  # ✅ 使用FPN多尺度融合（与MixCvT13一致）
        output_dims=128,
        UAV_output_index=[0],
        Satellite_ouput_index=0,
    ),
    head=dict(
        type="ChannelEmbedding",  # ✅ 使用ChannelEmbedding（与MixCvT13一致）
        input_ndim=128,
        mid_process_channels=[64, 16, 1]
    ),
    postprocess=dict(
        upsample_to_original=True,  # ✅ 上采样到原始尺寸
        upsample_method="NearstUpsample",
        output_size=[448, 448],  # ✅ 匹配Satellite尺寸
    ),
    loss=dict(
        cls_loss=dict(
            type="BalanceLoss",
            center_R=31,  # ✅ 使用合理的中心区域（与MixCvT13一致）
            neg_weight=130  # ✅ 匹配MixCvT13的权重
        ),
    )
)


# 2. 数据集配置(datasets) =========================================
data_config = dict(
    batchsize=4,  # DINOv2-L显存占用更大，减小batch size
    num_worker=8,
    val_batchsize=4,
    train_dir="/Users/demea13/Desktop/工作/跨视角定位/datasets/map2019/train",
    val_dir="/Users/demea13/Desktop/工作/跨视角定位/datasets/map2019/merge_test_700-1800_cr0.95_stride100",
    test_dir="/Users/demea13/Desktop/工作/跨视角定位/datasets/map2019",
    test_mode='merge_test_700-1800_cr0.95_stride100',
    UAVhw=[224, 224],  # DINOv2 works best with 224x224
    Satellitehw=[448, 448],  # 保持2:1比例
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
    lr=8.0e-5,  # DINOv2-L更低的学习率
    type="cosine",
    warmup_iters=500,
    warmup_ratio=0.01
)
train_config = dict(
    autocast=True,
    num_epochs=12
)
test_config = dict(
    num_worker=8,
    filterR=31,  # ✅ 使用合理的过滤半径（与MixCvT13一致）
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

