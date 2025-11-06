"""
示例配置文件
Example Configuration File

复制此文件并修改为你自己的配置：
Copy this file and modify for your own configuration:
    cp example_config.py my_config.py

然后编辑my_config.py中的路径和参数
Then edit the paths and parameters in my_config.py
"""

from config import CascadeConfig

# 创建配置实例
config = CascadeConfig()

# ==================== 修改DRL路径 ====================
# 修改为你的DRL配置文件路径（相对于DRL根目录）
config.DRL_CONFIG = "configs/Head/ViTS_CCN_SGF_Balance_cr1_nw15.py"

# 修改为你的DRL模型权重路径
config.DRL_CHECKPOINT = "checkpoints/baseline/net_best.pth"

# 修改为你的测试数据集路径
config.TEST_DATA_DIR = "/data/datasets/crossview/FPI/map2019"
config.TEST_MODE = "merge_test_700-1800_cr0.95_stride100"


# ==================== 调整LightGlue参数 ====================
# 裁剪窗口大小（像素）
# 100: 快速，适合粗定位精度高的情况
# 150: 平衡（推荐）
# 200: 精确，适合粗定位精度低的情况
config.CROP_SIZE = 150

# SIFT特征点数量
# 512: 快速
# 1024: 平衡（推荐）
# 2048: 精确
config.SIFT_NUM_FEATURES = 1024

# 匹配置信度阈值（0-1）
# 0.2: 宽松，匹配点多但可能有噪声
# 0.3: 平衡（推荐）
# 0.4: 严格，匹配点少但质量高
config.MATCH_CONFIDENCE_THRESHOLD = 0.3

# 最小匹配点数
# 少于此数量则不进行精细化，直接使用粗定位结果
config.MIN_MATCH_COUNT = 10

# 是否使用RANSAC过滤外点
config.USE_RANSAC = True


# ==================== 输出设置 ====================
# 结果保存目录
config.OUTPUT_DIR = "output/cascade_localization"

# 是否保存可视化结果（匹配点图像）
config.SAVE_VISUALIZATION = True

# 可视化结果保存目录
config.VIS_OUTPUT_DIR = "output/cascade_localization/visualizations"

# 是否打印详细日志
config.VERBOSE = True


# ==================== 预设配置示例 ====================

# 示例1：快速模式配置
def get_fast_config():
    """快速模式：小窗口，少特征点，快速但精度略低"""
    fast_config = CascadeConfig()
    fast_config.CROP_SIZE = 100
    fast_config.SIFT_NUM_FEATURES = 512
    fast_config.MATCH_CONFIDENCE_THRESHOLD = 0.2
    fast_config.MIN_MATCH_COUNT = 8
    return fast_config


# 示例2：精确模式配置
def get_accurate_config():
    """精确模式：大窗口，多特征点，慢但精度高"""
    accurate_config = CascadeConfig()
    accurate_config.CROP_SIZE = 200
    accurate_config.SIFT_NUM_FEATURES = 2048
    accurate_config.MATCH_CONFIDENCE_THRESHOLD = 0.4
    accurate_config.MIN_MATCH_COUNT = 15
    return accurate_config


# 示例3：自定义实验配置
def get_experiment_config():
    """实验配置：用于对比实验"""
    exp_config = CascadeConfig()

    # 实验参数
    exp_config.CROP_SIZE = 150
    exp_config.SIFT_NUM_FEATURES = 1024
    exp_config.MATCH_CONFIDENCE_THRESHOLD = 0.3
    exp_config.MIN_MATCH_COUNT = 10

    # 保存实验结果到特定目录
    exp_config.OUTPUT_DIR = "output/cascade_localization/experiment_1"
    exp_config.VIS_OUTPUT_DIR = "output/cascade_localization/experiment_1/vis"

    return exp_config


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 使用方式1：直接使用默认配置
    print("Default Config:")
    print(config)
    print()

    # 使用方式2：使用预设配置
    print("Fast Config:")
    fast_config = get_fast_config()
    print(f"  CROP_SIZE: {fast_config.CROP_SIZE}")
    print(f"  SIFT_NUM_FEATURES: {fast_config.SIFT_NUM_FEATURES}")
    print()

    print("Accurate Config:")
    accurate_config = get_accurate_config()
    print(f"  CROP_SIZE: {accurate_config.CROP_SIZE}")
    print(f"  SIFT_NUM_FEATURES: {accurate_config.SIFT_NUM_FEATURES}")
    print()

    # 使用方式3：从命令行运行
    print("To run with this config:")
    print("  python cascade_test.py --config configs/your_config.py")
    print()
    print("To run with custom crop size:")
    print("  python cascade_test.py --crop_size 200")
    print()
    print("To run with preset:")
    print("  python cascade_test.py --preset accurate")
