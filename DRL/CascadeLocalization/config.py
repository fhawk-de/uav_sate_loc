"""
配置文件：级联定位系统参数设置
Configuration file for Cascade Localization System
"""


class CascadeConfig:
    """级联定位系统配置类"""

    # ==================== DRL粗定位参数 ====================
    # DRL模型配置文件路径（相对于DRL根目录）
    DRL_CONFIG = "configs/Head/ViTS_CCN_SGF_Balance_cr1_nw15.py"

    # DRL模型权重路径
    DRL_CHECKPOINT = "checkpoints/baseline/net_best.pth"

    # 测试数据集路径
    TEST_DATA_DIR = "/data/datasets/crossview/FPI/map2019"
    TEST_MODE = "merge_test_700-1800_cr0.95_stride100"


    # ==================== LightGlue精细化参数 ====================
    # 精细化方法选择
    REFINE_METHOD = "homography"  # "homography": 单应性矩阵法（方案A，推荐）, "offset": 偏移量中位数法

    # 裁剪窗口大小（像素）- 可配置
    CROP_SIZE = 256  # 增大到256像素以获取更多上下文信息

    # 特征提取器类型: "sift", "superpoint", "disk", "aliked"
    FEATURE_TYPE = "sift"

    # SIFT特征点数量上限
    SIFT_NUM_FEATURES = 2048  # 增加到2048以提取更多特征

    # LightGlue匹配置信度阈值（0-1之间，越高越严格）
    MATCH_CONFIDENCE_THRESHOLD = 0.2  # 降低到0.2以获取更多匹配

    # 最小匹配点数（少于此数量则使用DRL粗定位结果）
    MIN_MATCH_COUNT = 5  # 降低到5，更宽松的阈值

    # 是否使用RANSAC过滤外点
    USE_RANSAC = True

    # RANSAC重投影误差阈值（像素）
    RANSAC_REPROJ_THRESHOLD = 5.0  # 增加到5.0以容忍更大的重投影误差

    # 是否将卫星裁剪窗口resize到与UAV图像相同尺寸（重要！）
    MATCH_IMAGE_SIZE = True  # 启用图像尺寸匹配，提高特征匹配成功率

    # 是否使用CLAHE直方图均衡化预处理
    USE_CLAHE = True  # 启用CLAHE以增强对比度

    # CLAHE参数
    CLAHE_CLIP_LIMIT = 2.0  # 对比度限制
    CLAHE_GRID_SIZE = (8, 8)  # 网格大小

    # 增强模块参数
    USE_ENHANCED_REFINER = False  # 是否使用增强版精细化模块
    USE_MULTISCALE = True  # 是否使用多尺度特征提取


    # ==================== 评估参数 ====================
    # RDS评估的k值
    RDS_K = 10

    # MA@K评估的K值列表（米）
    MA_K_LIST = [1, 3, 5, 10, 20, 30, 50, 100]

    # Hanning滤波器半径（用于DRL输出平滑）
    HANNING_FILTER_R = 1


    # ==================== 输出参数 ====================
    # 结果保存目录
    OUTPUT_DIR = "output/cascade_localization"

    # 是否保存可视化结果（匹配点图像）
    SAVE_VISUALIZATION = True

    # 可视化结果保存目录
    VIS_OUTPUT_DIR = "output/cascade_localization/visualizations"

    # 是否打印详细日志
    VERBOSE = True


    # ==================== 预设配置 ====================
    @classmethod
    def get_preset(cls, preset_name):
        """
        获取预设配置

        Args:
            preset_name: 预设名称
                - "fast": 快速模式（小窗口，少特征点）
                - "balanced": 平衡模式（中等配置，推荐）
                - "accurate": 精确模式（大窗口，多特征点）
                - "aggressive": 激进模式（最大特征点，最低阈值，适合匹配困难场景）

        Returns:
            config: 配置对象
        """
        config = cls()

        if preset_name == "fast":
            # 快速模式：小窗口，少特征点，标准阈值
            config.CROP_SIZE = 128
            config.SIFT_NUM_FEATURES = 1024
            config.MATCH_CONFIDENCE_THRESHOLD = 0.25
            config.MIN_MATCH_COUNT = 8
            config.MATCH_IMAGE_SIZE = True
            config.USE_CLAHE = False
            config.RANSAC_REPROJ_THRESHOLD = 3.0

        elif preset_name == "balanced":
            # 平衡模式：使用默认配置（已优化）
            pass

        elif preset_name == "accurate":
            # 精确模式：大窗口，多特征点，中等阈值
            config.CROP_SIZE = 384
            config.SIFT_NUM_FEATURES = 3072
            config.MATCH_CONFIDENCE_THRESHOLD = 0.25
            config.MIN_MATCH_COUNT = 10
            config.MATCH_IMAGE_SIZE = True
            config.USE_CLAHE = True
            config.RANSAC_REPROJ_THRESHOLD = 4.0

        elif preset_name == "aggressive":
            # 激进模式：最大特征点，最低阈值，适合难匹配场景
            config.CROP_SIZE = 320
            config.SIFT_NUM_FEATURES = 4096
            config.MATCH_CONFIDENCE_THRESHOLD = 0.15  # 非常低的阈值
            config.MIN_MATCH_COUNT = 3  # 最低要求
            config.MATCH_IMAGE_SIZE = True
            config.USE_CLAHE = True
            config.CLAHE_CLIP_LIMIT = 3.0  # 更强的增强
            config.RANSAC_REPROJ_THRESHOLD = 8.0  # 更宽松的外点过滤

        elif preset_name == "superpoint":
            # SuperPoint模式：使用深度学习特征提取器
            config.FEATURE_TYPE = "superpoint"
            config.CROP_SIZE = 384
            config.MATCH_CONFIDENCE_THRESHOLD = 0.2
            config.MIN_MATCH_COUNT = 5
            config.MATCH_IMAGE_SIZE = True
            config.USE_CLAHE = True
            config.USE_ENHANCED_REFINER = True
            config.USE_MULTISCALE = True
            config.RANSAC_REPROJ_THRESHOLD = 5.0

        elif preset_name == "disk":
            # DISK模式：使用DISK特征提取器
            config.FEATURE_TYPE = "disk"
            config.CROP_SIZE = 384
            config.MATCH_CONFIDENCE_THRESHOLD = 0.2
            config.MIN_MATCH_COUNT = 5
            config.MATCH_IMAGE_SIZE = True
            config.USE_CLAHE = True
            config.USE_ENHANCED_REFINER = True
            config.USE_MULTISCALE = True
            config.RANSAC_REPROJ_THRESHOLD = 5.0

        elif preset_name == "enhanced":
            # 增强模式：SuperPoint + 中位数偏移方法 + 保守策略
            # 改进：弃用H矩阵，改用匹配点对的中位数偏移（更鲁棒）
            config.FEATURE_TYPE = "superpoint"
            config.CROP_SIZE = 256
            config.SIFT_NUM_FEATURES = 4096
            config.MATCH_CONFIDENCE_THRESHOLD = 0.15  # 更严格的置信度
            config.MIN_MATCH_COUNT = 15  # 需要足够多的匹配点以确保中位数稳定
            config.MATCH_IMAGE_SIZE = True
            config.USE_CLAHE = False
            config.CLAHE_CLIP_LIMIT = 2.0
            config.USE_ENHANCED_REFINER = True
            config.USE_MULTISCALE = False
            config.RANSAC_REPROJ_THRESHOLD = 3.5  # 不再使用（H矩阵已弃用）

        else:
            raise ValueError(f"Unknown preset: {preset_name}. "
                           f"Choose from: 'fast', 'balanced', 'accurate', 'aggressive', "
                           f"'superpoint', 'disk', 'enhanced'")

        return config


    def __repr__(self):
        """打印配置信息"""
        config_str = "=" * 60 + "\n"
        config_str += "Cascade Localization Configuration\n"
        config_str += "=" * 60 + "\n"
        config_str += f"DRL Config: {self.DRL_CONFIG}\n"
        config_str += f"DRL Checkpoint: {self.DRL_CHECKPOINT}\n"
        config_str += f"Test Data: {self.TEST_DATA_DIR}/{self.TEST_MODE}\n"
        config_str += "-" * 60 + "\n"
        config_str += f"Refine Method: {self.REFINE_METHOD}\n"
        config_str += f"Crop Size: {self.CROP_SIZE} pixels\n"
        config_str += f"Feature Type: {self.FEATURE_TYPE}\n"
        config_str += f"SIFT Features: {self.SIFT_NUM_FEATURES}\n"
        config_str += f"Match Confidence: {self.MATCH_CONFIDENCE_THRESHOLD}\n"
        config_str += f"Min Matches: {self.MIN_MATCH_COUNT}\n"
        config_str += f"Use RANSAC: {self.USE_RANSAC}\n"
        config_str += f"Match Image Size: {self.MATCH_IMAGE_SIZE}\n"
        config_str += f"Use CLAHE: {self.USE_CLAHE}\n"
        if self.USE_CLAHE:
            config_str += f"  - Clip Limit: {self.CLAHE_CLIP_LIMIT}\n"
            config_str += f"  - Grid Size: {self.CLAHE_GRID_SIZE}\n"
        config_str += "-" * 60 + "\n"
        config_str += f"Output Directory: {self.OUTPUT_DIR}\n"
        config_str += f"Save Visualization: {self.SAVE_VISUALIZATION}\n"
        config_str += "=" * 60
        return config_str


# 创建默认配置实例
default_config = CascadeConfig()
