"""
快速开始示例 - 如何在现有代码中使用增强版精细化模块
Quick Start Example - How to use enhanced refinement in existing code
"""

import cv2
import numpy as np
from CascadeLocalization.config import CascadeConfig
from CascadeLocalization.refiner_enhanced import EnhancedRefiner
from CascadeLocalization.refiner_homography import HomographyRefiner


# =============================================================================
# 示例 1: 使用SuperPoint预设 (推荐,需要GPU)
# =============================================================================

def example_superpoint():
    """使用SuperPoint特征提取器的示例"""

    # 1. 加载配置
    config = CascadeConfig.get_preset("superpoint")

    # 2. 初始化精细化模块
    refiner = EnhancedRefiner(config)

    # 3. 准备图像数据
    # uav_img: [H, W, 3] RGB格式
    # satellite_img: [H, W, 3] RGB格式
    # coarse_x, coarse_y: DRL粗定位结果
    uav_img = ...  # 你的UAV图像
    satellite_img = ...  # 你的卫星图像
    coarse_x, coarse_y = ...  # DRL粗定位坐标

    # 4. 执行精细化
    refined_x, refined_y, info = refiner.refine(
        uav_img, satellite_img, coarse_x, coarse_y
    )

    # 5. 查看结果
    print(f"特征点: UAV={info['num_uav_features']}, SAT={info['num_sat_features']}")
    print(f"匹配点: {info['num_matches']}, 内点: {info['num_inliers']}")
    print(f"成功: {info['success']}")
    print(f"精细化坐标: ({refined_x}, {refined_y})")

    return refined_x, refined_y, info


# =============================================================================
# 示例 2: 使用增强版SIFT (无需GPU,兼容性好)
# =============================================================================

def example_enhanced_sift():
    """使用增强版SIFT的示例 (多尺度 + 自适应匹配)"""

    # 1. 加载配置
    config = CascadeConfig.get_preset("enhanced")

    # 2. 自定义参数 (可选)
    config.CROP_SIZE = 512  # 更大的裁剪窗口
    config.CLAHE_CLIP_LIMIT = 4.0  # 更强的对比度增强

    # 3. 初始化精细化模块
    refiner = EnhancedRefiner(config)

    # 4. 执行精细化
    refined_x, refined_y, info = refiner.refine(
        uav_img, satellite_img, coarse_x, coarse_y
    )

    return refined_x, refined_y, info


# =============================================================================
# 示例 3: 在现有级联定位系统中集成
# =============================================================================

def example_integration_in_cascade():
    """在级联定位系统中集成增强版模块"""

    # 1. 配置
    config = CascadeConfig()
    config.USE_ENHANCED_REFINER = True
    config.FEATURE_TYPE = "superpoint"  # 或 "disk", "enhanced", "sift"

    # 2. 根据配置选择精细化模块
    if config.USE_ENHANCED_REFINER:
        refiner = EnhancedRefiner(config)
        print("使用增强版精细化模块")
    else:
        refiner = HomographyRefiner(config)
        print("使用标准精细化模块")

    # 3. 批量处理
    results = []
    for sample in test_dataset:  # 你的测试数据集
        # DRL粗定位
        coarse_x, coarse_y = drl_model.predict(sample['uav'], sample['satellite'])

        # 精细化
        refined_x, refined_y, info = refiner.refine(
            sample['uav'], sample['satellite'], coarse_x, coarse_y
        )

        results.append({
            'coarse': (coarse_x, coarse_y),
            'refined': (refined_x, refined_y),
            'info': info
        })

    return results


# =============================================================================
# 示例 4: 自定义配置进行对比实验
# =============================================================================

def example_ablation_study():
    """消融实验: 对比不同配置的效果"""

    # 准备测试数据
    test_samples = [...]  # 你的测试样本

    # 测试不同配置
    configs = {
        "baseline": CascadeConfig.get_preset("balanced"),
        "enhanced_sift": CascadeConfig.get_preset("enhanced"),
        "superpoint": CascadeConfig.get_preset("superpoint"),
        "disk": CascadeConfig.get_preset("disk"),
    }

    results = {}

    for name, config in configs.items():
        print(f"\n测试配置: {name}")

        if config.USE_ENHANCED_REFINER:
            refiner = EnhancedRefiner(config)
        else:
            refiner = HomographyRefiner(config)

        # 统计指标
        total_matches = 0
        total_inliers = 0
        success_count = 0

        for sample in test_samples:
            refined_x, refined_y, info = refiner.refine(
                sample['uav'], sample['satellite'],
                sample['coarse_x'], sample['coarse_y']
            )

            total_matches += info['num_matches']
            total_inliers += info['num_inliers']
            if info['success']:
                success_count += 1

        # 保存结果
        results[name] = {
            'avg_matches': total_matches / len(test_samples),
            'avg_inliers': total_inliers / len(test_samples),
            'success_rate': success_count / len(test_samples) * 100
        }

    # 打印对比
    print("\n" + "="*70)
    print("消融实验结果对比")
    print("="*70)
    for name, metrics in results.items():
        print(f"{name:20} | "
              f"平均匹配点: {metrics['avg_matches']:6.1f} | "
              f"平均内点: {metrics['avg_inliers']:6.1f} | "
              f"成功率: {metrics['success_rate']:5.1f}%")

    return results


# =============================================================================
# 示例 5: 可视化匹配结果
# =============================================================================

def example_visualization():
    """可视化匹配结果"""

    # 1. 配置
    config = CascadeConfig.get_preset("superpoint")
    config.SAVE_VISUALIZATION = True
    config.VIS_OUTPUT_DIR = "output/visualizations"

    # 2. 初始化
    refiner = EnhancedRefiner(config)

    # 3. 精细化
    refined_x, refined_y, info = refiner.refine(
        uav_img, satellite_img, coarse_x, coarse_y
    )

    # 4. 生成可视化
    vis_img = refiner.visualize_matches(
        uav_img, satellite_img,
        coarse_x, coarse_y,
        refined_x, refined_y,
        info
    )

    # 5. 保存或显示
    import os
    os.makedirs(config.VIS_OUTPUT_DIR, exist_ok=True)
    vis_path = os.path.join(config.VIS_OUTPUT_DIR, "match_result.jpg")
    cv2.imwrite(vis_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
    print(f"可视化结果已保存: {vis_path}")

    # 或者直接显示
    # cv2.imshow("Matches", vis_img)
    # cv2.waitKey(0)

    return vis_img


# =============================================================================
# 示例 6: 处理困难场景
# =============================================================================

def example_difficult_cases():
    """处理困难场景的策略"""

    # 准备一个困难样本 (特征稀疏、视角差异大等)
    difficult_sample = ...

    # 策略1: 使用更激进的配置
    config = CascadeConfig()
    config.USE_ENHANCED_REFINER = True
    config.FEATURE_TYPE = "superpoint"
    config.USE_MULTISCALE = True
    config.CROP_SIZE = 512  # 更大的窗口
    config.CLAHE_CLIP_LIMIT = 4.0  # 更强的增强
    config.MIN_MATCH_COUNT = 3  # 更低的要求
    config.RANSAC_REPROJ_THRESHOLD = 8.0  # 更宽松的过滤

    refiner = EnhancedRefiner(config)

    # 策略2: 尝试多个特征提取器
    feature_types = ["superpoint", "disk", "aliked", "sift"]

    best_result = None
    best_score = 0

    for feature_type in feature_types:
        config.FEATURE_TYPE = feature_type
        refiner = EnhancedRefiner(config)

        refined_x, refined_y, info = refiner.refine(
            difficult_sample['uav'],
            difficult_sample['satellite'],
            difficult_sample['coarse_x'],
            difficult_sample['coarse_y']
        )

        # 根据匹配质量打分
        score = info['num_inliers']

        if score > best_score:
            best_score = score
            best_result = (refined_x, refined_y, info)
            print(f"✓ {feature_type}: {score} 内点 (当前最佳)")
        else:
            print(f"  {feature_type}: {score} 内点")

    return best_result


# =============================================================================
# 主函数
# =============================================================================

if __name__ == "__main__":
    print("增强版精细化模块使用示例")
    print("="*70)

    # 运行示例 (需要实际数据)
    # example_superpoint()
    # example_enhanced_sift()
    # example_integration_in_cascade()
    # example_ablation_study()
    # example_visualization()
    # example_difficult_cases()

    print("\n提示: 请根据实际需求选择合适的示例函数")
    print("详细文档请参考: README_ENHANCED.md")
