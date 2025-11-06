"""
测试refiner_enhanced.py的修改
"""
import sys
import os
import cv2
import numpy as np

# 添加路径
DRL_ROOT = os.path.dirname(__file__)
sys.path.insert(0, DRL_ROOT)

from CascadeLocalization.config import CascadeConfig
from CascadeLocalization.refiner_enhanced import EnhancedRefiner

def test_basic_functionality():
    """测试基本功能"""
    print("=" * 60)
    print("测试 EnhancedRefiner 修改后的功能")
    print("=" * 60)

    # 创建配置
    config = CascadeConfig.get_preset('superpoint')
    config.VERBOSE = True

    # 初始化refiner
    print("\n1. 初始化 EnhancedRefiner...")
    refiner = EnhancedRefiner(config)
    print("   ✓ 初始化成功")

    # 创建测试图像
    print("\n2. 创建测试图像...")
    uav_img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    sat_img = np.random.randint(0, 255, (384, 384, 3), dtype=np.uint8)
    print(f"   UAV image shape: {uav_img.shape}")
    print(f"   Satellite image shape: {sat_img.shape}")

    # 测试裁剪功能
    print("\n3. 测试裁剪功能 (crop_satellite_region)...")
    coarse_x, coarse_y = 192, 192  # 中心位置
    uav_h, uav_w = uav_img.shape[:2]
    cropped, offset = refiner.crop_satellite_region(
        sat_img, coarse_x, coarse_y, uav_size=(uav_h, uav_w)
    )
    print(f"   裁剪后图像 shape: {cropped.shape}")
    print(f"   期望 shape: {uav_img.shape}")
    assert cropped.shape[:2] == uav_img.shape[:2], "裁剪尺寸不匹配!"
    print("   ✓ 裁剪功能正常，尺寸匹配UAV图像")

    # 测试图像增强
    print("\n4. 测试图像增强功能 (preprocess_image)...")
    enhanced = refiner.preprocess_image(uav_img)
    print(f"   增强后图像 shape: {enhanced.shape}")
    assert enhanced.shape == uav_img.shape, "增强后尺寸改变!"
    print("   ✓ 图像增强功能正常")

    # 测试单尺度特征提取
    print("\n5. 测试单尺度特征提取...")
    kpts, descs = refiner.extract_features_single_scale(uav_img)
    print(f"   提取到 {len(kpts)} 个特征点")
    if len(kpts) > 0:
        print(f"   关键点 shape: {kpts.shape}")
        print(f"   描述符 shape: {descs.shape}")
        print("   ✓ 单尺度特征提取正常")
    else:
        print("   ⚠ 未提取到特征点（随机图像可能没有显著特征）")

    # 测试多尺度特征提取
    print("\n6. 测试多尺度金字塔特征提取...")
    # 创建更有特征的测试图像
    test_img = np.zeros((128, 128), dtype=np.uint8)
    # 添加一些角点和边缘
    cv2.rectangle(test_img, (20, 20), (100, 100), 255, 2)
    cv2.circle(test_img, (64, 64), 30, 255, 2)

    kpts_ms, descs_ms = refiner.extract_features_multiscale(test_img, scales=None)
    print(f"   多尺度提取到 {len(kpts_ms)} 个特征点")
    if len(kpts_ms) > 0:
        print(f"   关键点 shape: {kpts_ms.shape}")
        print(f"   描述符 shape: {descs_ms.shape}")
        print("   ✓ 多尺度特征提取正常")

    # 测试完整的refine流程
    print("\n7. 测试完整的 refine 流程...")
    try:
        refined_x, refined_y, info = refiner.refine(
            uav_img, sat_img, coarse_x, coarse_y
        )
        print(f"   粗定位: ({coarse_x}, {coarse_y})")
        print(f"   精细化: ({refined_x}, {refined_y})")
        print(f"   UAV特征: {info['num_uav_features']}")
        print(f"   卫星特征: {info['num_sat_features']}")
        print(f"   匹配点数: {info['num_matches']}")
        print(f"   成功: {info['success']}")
        print("   ✓ refine 流程执行成功")
    except Exception as e:
        print(f"   ✗ refine 流程出错: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)

if __name__ == "__main__":
    test_basic_functionality()
