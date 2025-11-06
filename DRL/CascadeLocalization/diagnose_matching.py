"""
匹配诊断工具
用于可视化和分析无人机图像与卫星图像的特征匹配情况
"""

import sys
import os
import cv2
import numpy as np
import argparse
from pathlib import Path
from PIL import Image

# 添加DRL模块路径
DRL_ROOT = os.path.dirname(os.path.dirname(__file__))
if DRL_ROOT not in sys.path:
    sys.path.insert(0, DRL_ROOT)

from config import CascadeConfig
from refiner import LightGlueRefiner


def visualize_matching_quality(refiner, uav_img, sat_img, coarse_x, coarse_y, output_path):
    """
    可视化匹配质量

    Args:
        refiner: LightGlueRefiner实例
        uav_img: UAV图像
        sat_img: 卫星图像
        coarse_x, coarse_y: 粗定位坐标
        output_path: 输出路径
    """
    # 裁剪卫星图像
    crop_satellite, (crop_offset_x, crop_offset_y) = refiner.crop_satellite_region(
        sat_img, coarse_x, coarse_y, refiner.config.CROP_SIZE
    )

    # 图像尺寸匹配
    uav_h, uav_w = uav_img.shape[:2]
    crop_h, crop_w = crop_satellite.shape[:2]

    if refiner.config.MATCH_IMAGE_SIZE and ((crop_h != uav_h) or (crop_w != uav_w)):
        crop_satellite_resized = cv2.resize(crop_satellite, (uav_w, uav_h))
    else:
        crop_satellite_resized = crop_satellite

    # 预处理
    if refiner.config.USE_CLAHE:
        uav_processed = refiner.preprocess_image(uav_img)
        sat_processed = refiner.preprocess_image(crop_satellite_resized)
    else:
        uav_processed = uav_img
        sat_processed = crop_satellite_resized

    # 提取特征
    kpts_uav, desc_uav = refiner.extract_features(uav_processed)
    kpts_sat, desc_sat = refiner.extract_features(sat_processed)

    # 匹配特征
    if refiner.use_lightglue:
        matches = refiner.match_features_lightglue(kpts_uav, desc_uav, kpts_sat, desc_sat)
    else:
        matches = refiner.match_features_opencv(desc_uav, desc_sat)

    # 创建可视化
    fig_width = 1600
    fig_height = 800
    vis_img = np.ones((fig_height, fig_width, 3), dtype=np.uint8) * 255

    # 左侧：原始图像对比
    uav_vis = cv2.resize(uav_img, (300, 300))
    sat_vis = cv2.resize(crop_satellite_resized, (300, 300))
    vis_img[50:350, 50:350] = uav_vis
    vis_img[50:350, 400:700] = sat_vis

    # 中间：预处理后的图像
    if refiner.config.USE_CLAHE:
        if len(uav_processed.shape) == 2:
            uav_proc_vis = cv2.cvtColor(cv2.resize(uav_processed, (300, 300)), cv2.COLOR_GRAY2BGR)
            sat_proc_vis = cv2.cvtColor(cv2.resize(sat_processed, (300, 300)), cv2.COLOR_GRAY2BGR)
        else:
            uav_proc_vis = cv2.resize(uav_processed, (300, 300))
            sat_proc_vis = cv2.resize(sat_processed, (300, 300))
        vis_img[450:750, 50:350] = uav_proc_vis
        vis_img[450:750, 400:700] = sat_proc_vis

    # 右侧：匹配可视化
    match_vis = draw_matches_side_by_side(
        uav_processed, sat_processed, kpts_uav, kpts_sat, matches
    )
    match_vis_resized = cv2.resize(match_vis, (800, 400))
    vis_img[200:600, 750:1550] = match_vis_resized

    # 添加文本信息
    info_texts = [
        f"UAV Image Size: {uav_img.shape[:2]}",
        f"Satellite Crop Size: {crop_satellite.shape[:2]} -> {crop_satellite_resized.shape[:2]}",
        f"UAV Features: {len(kpts_uav)}",
        f"Satellite Features: {len(kpts_sat)}",
        f"Matches: {len(matches)}",
        f"Match Rate: {len(matches) / min(len(kpts_uav), len(kpts_sat)) * 100:.1f}%" if min(len(kpts_uav), len(kpts_sat)) > 0 else "N/A",
        f"CLAHE Enabled: {refiner.config.USE_CLAHE}",
        f"Image Size Match: {refiner.config.MATCH_IMAGE_SIZE}",
    ]

    y_offset = 30
    for i, text in enumerate(info_texts):
        cv2.putText(vis_img, text, (50, y_offset + i * 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # 保存
    cv2.imwrite(output_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
    print(f"Diagnostic visualization saved to: {output_path}")

    return len(matches), len(kpts_uav), len(kpts_sat)


def draw_matches_side_by_side(img1, img2, kpts1, kpts2, matches):
    """绘制匹配点（并排显示）"""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 转换为BGR
    if len(img1.shape) == 2:
        img1_bgr = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    else:
        img1_bgr = cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)

    if len(img2.shape) == 2:
        img2_bgr = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    else:
        img2_bgr = cv2.cvtColor(img2, cv2.COLOR_RGB2BGR)

    # 并排拼接
    vis = np.hstack([img1_bgr, img2_bgr])

    # 绘制匹配
    for match in matches:
        pt1 = tuple(kpts1[match[0]].astype(int))
        pt2 = tuple((kpts2[match[1]] + np.array([w1, 0])).astype(int))

        cv2.circle(vis, pt1, 3, (0, 255, 0), -1)
        cv2.circle(vis, pt2, 3, (0, 255, 0), -1)
        cv2.line(vis, pt1, pt2, (0, 255, 0), 1)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def diagnose_sample(uav_path, sat_path, coarse_x, coarse_y, config, output_dir):
    """
    诊断单个样本

    Args:
        uav_path: UAV图像路径
        sat_path: 卫星图像路径
        coarse_x, coarse_y: 粗定位坐标
        config: 配置对象
        output_dir: 输出目录
    """
    # 加载图像
    uav_img = np.array(Image.open(uav_path))
    sat_img = np.array(Image.open(sat_path))

    # Resize到模型输入尺寸（假设为128x128和384x384）
    uav_img_resized = cv2.resize(uav_img, (128, 128))
    sat_img_resized = cv2.resize(sat_img, (384, 384))

    # 创建refiner
    refiner = LightGlueRefiner(config)

    # 生成诊断可视化
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "diagnostic_visualization.jpg")

    num_matches, num_uav_kpts, num_sat_kpts = visualize_matching_quality(
        refiner, uav_img_resized, sat_img_resized, coarse_x, coarse_y, output_path
    )

    # 打印报告
    print("\n" + "=" * 60)
    print("MATCHING DIAGNOSTIC REPORT")
    print("=" * 60)
    print(f"UAV Image: {uav_path}")
    print(f"Satellite Image: {sat_path}")
    print(f"Coarse Location: ({coarse_x}, {coarse_y})")
    print("-" * 60)
    print(f"Configuration:")
    print(f"  CROP_SIZE: {config.CROP_SIZE}")
    print(f"  SIFT_NUM_FEATURES: {config.SIFT_NUM_FEATURES}")
    print(f"  MATCH_CONFIDENCE_THRESHOLD: {config.MATCH_CONFIDENCE_THRESHOLD}")
    print(f"  MIN_MATCH_COUNT: {config.MIN_MATCH_COUNT}")
    print(f"  MATCH_IMAGE_SIZE: {config.MATCH_IMAGE_SIZE}")
    print(f"  USE_CLAHE: {config.USE_CLAHE}")
    print("-" * 60)
    print(f"Feature Extraction:")
    print(f"  UAV Keypoints: {num_uav_kpts}")
    print(f"  Satellite Keypoints: {num_sat_kpts}")
    print(f"  Total Matches: {num_matches}")
    if min(num_uav_kpts, num_sat_kpts) > 0:
        match_rate = num_matches / min(num_uav_kpts, num_sat_kpts) * 100
        print(f"  Match Rate: {match_rate:.2f}%")
    print("-" * 60)
    print(f"Status: {'✓ PASS' if num_matches >= config.MIN_MATCH_COUNT else '✗ FAIL'}")
    if num_matches < config.MIN_MATCH_COUNT:
        print(f"  Insufficient matches ({num_matches} < {config.MIN_MATCH_COUNT})")
        print("\nSuggestions:")
        print("  1. Try --preset aggressive")
        print("  2. Increase CROP_SIZE")
        print("  3. Lower MIN_MATCH_COUNT")
        print("  4. Enable CLAHE preprocessing")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Diagnose UAV-Satellite Image Matching')
    parser.add_argument('--uav', type=str, required=True, help='UAV image path')
    parser.add_argument('--satellite', type=str, required=True, help='Satellite image path')
    parser.add_argument('--coarse_x', type=int, required=True, help='Coarse localization X coordinate')
    parser.add_argument('--coarse_y', type=int, required=True, help='Coarse localization Y coordinate')
    parser.add_argument('--preset', type=str, default='balanced',
                       choices=['fast', 'balanced', 'accurate', 'aggressive'],
                       help='Configuration preset')
    parser.add_argument('--output_dir', type=str, default='output/diagnostic',
                       help='Output directory for diagnostic results')

    args = parser.parse_args()

    # 加载配置
    config = CascadeConfig.get_preset(args.preset)

    # 诊断样本
    diagnose_sample(
        args.uav,
        args.satellite,
        args.coarse_x,
        args.coarse_y,
        config,
        args.output_dir
    )


if __name__ == '__main__':
    main()
