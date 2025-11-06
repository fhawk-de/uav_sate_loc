"""
级联定位系统主测试程序
Cascade Localization System Main Test Script

功能：
1. 加载DRL模型进行粗定位
2. 使用LightGlue精细化定位
3. 评估精度提升（RDS, SDM, MA@K）
4. 保存结果和可视化
"""

import sys
import os
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from mmcv import Config
from PIL import Image
from torch.utils.data import Sampler

# 添加DRL模块路径
DRL_ROOT = os.path.dirname(os.path.dirname(__file__))
if DRL_ROOT not in sys.path:
    sys.path.insert(0, DRL_ROOT)

from models.taskflow import make_model
from datasets.SiamUAV import SiamUAV_test
from tool.evaltools import Distance

# 导入级联定位模块
from config import CascadeConfig
from refiner import LightGlueRefiner
from refiner_homography import HomographyRefiner


def create_hanning_mask(center_R):
    """创建Hanning滤波器"""
    hann_window = np.outer(
        np.hanning(center_R + 2),
        np.hanning(center_R + 2)
    )
    hann_window /= hann_window.sum()
    return hann_window[1:-1, 1:-1]


def evaluate_RDS(opt, pred_XY, label_XY):
    """计算RDS分数"""
    pred_X, pred_Y = pred_XY
    label_X, label_Y = label_XY
    x_rate = (pred_X - label_X) / opt.data_config["Satellitehw"][0]
    y_rate = (pred_Y - label_Y) / opt.data_config["Satellitehw"][1]
    distance = np.sqrt((np.square(x_rate) + np.square(y_rate)) / 2)
    result = np.exp(-1 * opt.k * distance)
    return result


def evaluate_meter_distance(UAV_GPS, Satellite_INFO, S_X, S_Y, opt):
    """计算米级距离"""
    # UAV GPS
    UAV_GPS_E = float(UAV_GPS["E"])
    UAV_GPS_N = float(UAV_GPS["N"])

    # 卫星图GPS信息
    tl_E = float(Satellite_INFO["tl_E"])
    tl_N = float(Satellite_INFO["tl_N"])
    br_E = float(Satellite_INFO["br_E"])
    br_N = float(Satellite_INFO["br_N"])

    # 预测GPS
    pred_N = tl_N - S_X * ((tl_N - br_N) / opt.data_config["Satellitehw"][0])
    pred_E = tl_E + S_Y * ((br_E - tl_E) / opt.data_config["Satellitehw"][1])

    # 计算距离
    distance = Distance(UAV_GPS_N, UAV_GPS_E, pred_N, pred_E)

    return distance, pred_E, pred_N


def compute_offset(gt_pos, pred_pos):
    """计算预测位置与真值的偏移量（像素）"""
    offset = np.sqrt((gt_pos[0] - pred_pos[0])**2 + (gt_pos[1] - pred_pos[1])**2)
    return float(offset)


def compute_offset_statistics(offsets, thresholds=[1, 5, 10, 20]):
    """计算偏移量统计"""
    if not offsets:
        return {}

    offsets = np.array(offsets)
    stats = {
        "mean": float(np.mean(offsets)),
        "median": float(np.median(offsets)),
        "min": float(np.min(offsets)),
        "max": float(np.max(offsets)),
    }

    for threshold in thresholds:
        ratio = np.sum(offsets <= threshold) / len(offsets) * 100
        stats[f"acc_{threshold}px"] = float(ratio)

    return stats


class CustomSampler(Sampler):
    """自定义采样器（支持多进程）"""
    def __init__(self, data, seed=666):
        self.data = data
        self.data_len = len(data)
        self.seed = seed

    def __iter__(self):
        indices = list(range(self.data_len))
        np.random.seed(self.seed)
        np.random.shuffle(indices)
        return iter(indices)

    def __len__(self):
        return len(self.data)


def test_collate_fn(batch):
    """数据加载器collate函数（全局定义以支持多进程）"""
    uav, satellite, X, Y, UAV_image_path, Satellite_image_path, UAV_GPS, Satellite_INFO = zip(*batch)
    return (torch.stack(uav, dim=0), torch.stack(satellite, dim=0),
           X, Y, UAV_image_path, Satellite_image_path, UAV_GPS, Satellite_INFO)


class CascadeLocalizer:
    """级联定位器"""

    def __init__(self, config: CascadeConfig):
        """
        初始化级联定位器

        Args:
            config: 配置对象
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载DRL配置
        cfg_path = os.path.join(DRL_ROOT, config.DRL_CONFIG)
        self.opt = Config.fromfile(cfg_path)

        # 更新测试配置
        self.opt.data_config["test_dir"] = config.TEST_DATA_DIR
        self.opt.data_config["test_mode"] = config.TEST_MODE
        self.opt.test_config = {
            "num_worker": 8,
            "filterR": config.HANNING_FILTER_R,
            "checkpoint": os.path.join(DRL_ROOT, config.DRL_CHECKPOINT)
        }
        self.opt.k = config.RDS_K

        # 加载DRL模型
        print("=" * 60)
        print("Loading DRL Model...")
        print("=" * 60)
        self.model = self._load_drl_model()

        # 初始化精细化模块
        print("\n" + "=" * 60)
        if config.REFINE_METHOD == "homography":
            print("Initializing Homography-based Refiner (Solution A)...")
            print("=" * 60)
            self.refiner = HomographyRefiner(config)
        else:  # offset method
            print("Initializing Offset-based LightGlue Refiner...")
            print("=" * 60)
            self.refiner = LightGlueRefiner(config)

        # 创建输出目录
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        if config.SAVE_VISUALIZATION:
            os.makedirs(config.VIS_OUTPUT_DIR, exist_ok=True)

    def _load_drl_model(self):
        """加载DRL模型"""
        model = make_model(self.opt)
        checkpoint_path = self.opt.test_config["checkpoint"]

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"DRL checkpoint not found: {checkpoint_path}\n"
                f"Please update DRL_CHECKPOINT in config.py"
            )

        state_dict = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()

        print(f"Loaded DRL checkpoint: {checkpoint_path}")
        return model

    def _create_dataloader(self):
        """创建测试数据加载器（仿照demo_visualization方式）"""
        dataset_test = SiamUAV_test(self.opt)

        # 使用CustomSampler替代shuffle
        sampler = CustomSampler(dataset_test, seed=666)

        dataloader = torch.utils.data.DataLoader(
            dataset_test,
            sampler=sampler,  # 使用sampler而不是shuffle
            num_workers=self.opt.data_config.get("num_worker", self.opt.test_config.get("num_worker", 8)),
            pin_memory=True,
            collate_fn=test_collate_fn
        )

        print(f"Created dataloader with {len(dataset_test)} samples")
        return dataloader

    def test(self, save_nums=None):
        """执行级联定位测试"""
        print("\n" + "=" * 60)
        print("Starting Cascade Localization Test...")
        print("=" * 60)
        print(self.config)
        if save_nums is not None:
            print(f"Processing limited to {save_nums} images")
        print()

        # 创建数据加载器
        dataloader = self._create_dataloader()

        # 统计指标
        stats = {
            "coarse": {
                "rds_score": 0.0,
                "ma_dict": defaultdict(int),
                "total_distance": 0.0,
                "offsets": []  # 偏移量列表
            },
            "refined": {
                "rds_score": 0.0,
                "ma_dict": defaultdict(int),
                "total_distance": 0.0,
                "offsets": []  # 偏移量列表
            },
            "total_samples": 0,
            "refined_count": 0,
            "match_count": [],
            "uav_features_count": [],
            "sat_features_count": []
        }

        # 详细结果列表
        detailed_results = []

        # 开始测试
        start_time = time.time()
        cur_nums_count = 0

        for batch_idx, (uav, satellite, X, Y, UAV_image_path,
                       Satellite_image_path, UAV_GPS, Satellite_INFO) in enumerate(tqdm(dataloader)):

            batch_size = len(UAV_image_path)
            stats["total_samples"] += batch_size

            # DRL粗定位
            z = uav.to(self.device)
            x = satellite.to(self.device)

            with torch.no_grad():
                response, _ = self.model(z, x)
                if self.opt.model["loss"]["cls_loss"].get("use_softmax", False):
                    response = torch.softmax(response, dim=1)[:, 1:]
                else:
                    response = torch.sigmoid(response)

            maps = response.squeeze().cpu().numpy()
            if len(maps.shape) == 2:  # 单样本
                maps = maps[np.newaxis, :]

            # 处理每个样本
            for ind in range(batch_size):
                map = maps[ind]
                label_X, label_Y = X[ind], Y[ind]

                # Hanning滤波
                if self.config.HANNING_FILTER_R > 1:
                    kernel = create_hanning_mask(self.config.HANNING_FILTER_R)
                    map = cv2.filter2D(map, -1, kernel)

                # DRL粗定位坐标
                satellite_map = cv2.resize(map, self.opt.data_config["Satellitehw"])
                id = np.argmax(satellite_map)
                coarse_X = int(id // self.opt.data_config["Satellitehw"][0])
                coarse_Y = int(id % self.opt.data_config["Satellitehw"][1])

                # 读取原始图像用于精细化
                uav_img_path = UAV_image_path[ind]
                sat_img_path = Satellite_image_path[ind]

                uav_img = np.array(Image.open(uav_img_path))
                sat_img = np.array(Image.open(sat_img_path))

                # Resize到模型输入尺寸
                uav_img_resized = cv2.resize(uav_img, tuple(self.opt.data_config["UAVhw"][::-1]))
                sat_img_resized = cv2.resize(sat_img, tuple(self.opt.data_config["Satellitehw"][::-1]))

                # LightGlue精细化
                refined_X, refined_Y, refine_info = self.refiner.refine(
                    uav_img_resized, sat_img_resized, coarse_X, coarse_Y
                )

                if refine_info["success"]:
                    stats["refined_count"] += 1

                stats["match_count"].append(refine_info["num_matches"])
                stats["uav_features_count"].append(refine_info["num_uav_features"])
                stats["sat_features_count"].append(refine_info["num_sat_features"])

                # 评估粗定位
                coarse_rds = evaluate_RDS(
                    self.opt, (coarse_X, coarse_Y), (label_X, label_Y)
                )
                coarse_dist, coarse_pred_E, coarse_pred_N = evaluate_meter_distance(
                    UAV_GPS[ind], Satellite_INFO[ind], coarse_X, coarse_Y, self.opt
                )

                # 计算DRL粗定位的像素偏移量
                coarse_offset = compute_offset((label_X, label_Y), (coarse_X, coarse_Y))
                stats["coarse"]["offsets"].append(coarse_offset)

                stats["coarse"]["rds_score"] += coarse_rds
                stats["coarse"]["total_distance"] += coarse_dist
                for k in self.config.MA_K_LIST:
                    if coarse_dist <= k:
                        stats["coarse"]["ma_dict"][k] += 1

                # 评估精细化定位
                refined_rds = evaluate_RDS(
                    self.opt, (refined_X, refined_Y), (label_X, label_Y)
                )
                refined_dist, refined_pred_E, refined_pred_N = evaluate_meter_distance(
                    UAV_GPS[ind], Satellite_INFO[ind], refined_X, refined_Y, self.opt
                )

                # 计算级联精细化的像素偏移量
                refined_offset = compute_offset((label_X, label_Y), (refined_X, refined_Y))
                stats["refined"]["offsets"].append(refined_offset)

                stats["refined"]["rds_score"] += refined_rds
                stats["refined"]["total_distance"] += refined_dist
                for k in self.config.MA_K_LIST:
                    if refined_dist <= k:
                        stats["refined"]["ma_dict"][k] += 1

                # 记录详细结果
                result_item = {
                    "uav_path": uav_img_path,
                    "sat_path": sat_img_path,
                    "label": [int(label_X), int(label_Y)],
                    "coarse": {
                        "pixel": [int(coarse_X), int(coarse_Y)],
                        "gps": [float(coarse_pred_E), float(coarse_pred_N)],
                        "distance_m": float(coarse_dist),
                        "rds": float(coarse_rds),
                        "offset_px": float(coarse_offset)
                    },
                    "refined": {
                        "pixel": [int(refined_X), int(refined_Y)],
                        "gps": [float(refined_pred_E), float(refined_pred_N)],
                        "distance_m": float(refined_dist),
                        "rds": float(refined_rds),
                        "num_uav_features": int(refine_info["num_uav_features"]),
                        "num_sat_features": int(refine_info["num_sat_features"]),
                        "num_matches": int(refine_info["num_matches"]),
                        "success": bool(refine_info["success"]),
                        "offset_px": float(refined_offset)
                    },
                    "improvement_m": float(coarse_dist - refined_dist)
                }
                detailed_results.append(result_item)

                # 可视化（仅保存前50个样本）
                if self.config.SAVE_VISUALIZATION and len(detailed_results) <= 50:
                    vis_img = self.refiner.visualize_matches(
                        uav_img_resized, sat_img_resized,
                        coarse_X, coarse_Y, refined_X, refined_Y, refine_info
                    )
                    vis_path = os.path.join(
                        self.config.VIS_OUTPUT_DIR,
                        f"sample_{len(detailed_results):04d}.jpg"
                    )
                    cv2.imwrite(vis_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

            # 检查是否达到save_nums限制
            cur_nums_count += batch_size
            if save_nums is not None and cur_nums_count >= save_nums:
                print(f"\nReached save_nums limit: {cur_nums_count}/{save_nums}")
                break

        # 计算最终统计
        time_elapsed = time.time() - start_time
        total_samples = stats["total_samples"]

        # 检查是否有样本
        if total_samples == 0:
            print("⚠️  警告：没有找到测试样本！")
            print("   请检查测试数据集路径和模式：")
            print(f"   TEST_DATA_DIR: {self.config.TEST_DATA_DIR}")
            print(f"   TEST_MODE: {self.config.TEST_MODE}")
            return None

        # 计算偏移量统计
        coarse_offset_stats = compute_offset_statistics(stats["coarse"]["offsets"], [1, 5, 10, 20])
        refined_offset_stats = compute_offset_statistics(stats["refined"]["offsets"], [1, 5, 10, 20])

        # 计算平均值
        results = {
            "config": {
                "crop_size": self.config.CROP_SIZE,
                "feature_type": self.config.FEATURE_TYPE,
                "min_match_count": self.config.MIN_MATCH_COUNT,
                "match_confidence": self.config.MATCH_CONFIDENCE_THRESHOLD
            },
            "total_samples": total_samples,
            "refined_count": stats["refined_count"],
            "refined_ratio": stats["refined_count"] / total_samples if total_samples > 0 else 0,
            "avg_matches": np.mean(stats["match_count"]) if stats["match_count"] else 0,
            "avg_uav_features": np.mean(stats["uav_features_count"]) if stats["uav_features_count"] else 0,
            "avg_sat_features": np.mean(stats["sat_features_count"]) if stats["sat_features_count"] else 0,
            "time_elapsed": time_elapsed,
            "coarse": {
                "rds": stats["coarse"]["rds_score"] / total_samples if total_samples > 0 else 0,
                "avg_distance_m": stats["coarse"]["total_distance"] / total_samples if total_samples > 0 else 0,
                "ma": {k: stats["coarse"]["ma_dict"][k] / total_samples if total_samples > 0 else 0
                      for k in self.config.MA_K_LIST},
                "offset_stats": coarse_offset_stats
            },
            "refined": {
                "rds": stats["refined"]["rds_score"] / total_samples if total_samples > 0 else 0,
                "avg_distance_m": stats["refined"]["total_distance"] / total_samples if total_samples > 0 else 0,
                "ma": {k: stats["refined"]["ma_dict"][k] / total_samples if total_samples > 0 else 0
                      for k in self.config.MA_K_LIST},
                "offset_stats": refined_offset_stats
            }
        }

        # 计算改进
        results["improvement"] = {
            "rds_gain": results["refined"]["rds"] - results["coarse"]["rds"],
            "distance_reduction_m": results["coarse"]["avg_distance_m"] - results["refined"]["avg_distance_m"],
            "ma_gain": {k: results["refined"]["ma"][k] - results["coarse"]["ma"][k]
                       for k in self.config.MA_K_LIST}
        }

        # 打印结果
        self._print_results(results)

        # 保存结果
        self._save_results(results, detailed_results)

        return results

    def _print_results(self, results):
        """打印测试结果"""
        print("\n" + "=" * 60)
        print("CASCADE LOCALIZATION RESULTS")
        print("=" * 60)
        print(f"Total Samples: {results['total_samples']}")
        print(f"Refined Samples: {results['refined_count']} ({results['refined_ratio']:.2%})")
        print(f"Average UAV Features: {results['avg_uav_features']:.1f}")
        print(f"Average Satellite Features: {results['avg_sat_features']:.1f}")
        print(f"Average Matches: {results['avg_matches']:.1f}")
        print(f"Time Elapsed: {results['time_elapsed']:.2f}s")
        print()

        print("-" * 60)
        print("RDS Score:")
        print(f"  Coarse (DRL):   {results['coarse']['rds']:.4f}")
        print(f"  Refined (DRL+LightGlue): {results['refined']['rds']:.4f}")
        print(f"  Improvement:    {results['improvement']['rds_gain']:+.4f}")
        print()

        print("-" * 60)
        print("Average Distance (meters):")
        print(f"  Coarse (DRL):   {results['coarse']['avg_distance_m']:.2f}m")
        print(f"  Refined (DRL+LightGlue): {results['refined']['avg_distance_m']:.2f}m")
        print(f"  Reduction:      {results['improvement']['distance_reduction_m']:.2f}m")
        print()

        print("-" * 60)
        print("MA@K (Meter Accuracy):")
        print("  K(m) | Coarse  | Refined | Gain")
        print("  -----|---------|---------|-------")
        for k in self.config.MA_K_LIST:
            coarse_ma = results['coarse']['ma'][k]
            refined_ma = results['refined']['ma'][k]
            gain = results['improvement']['ma_gain'][k]
            print(f"  {k:4d} | {coarse_ma:6.2%} | {refined_ma:7.2%} | {gain:+.2%}")
        print()

        # 打印像素偏移量统计
        print("-" * 60)
        print("Pixel Offset Statistics (pixels):")
        print("  Coarse (DRL):")
        coarse_offset = results['coarse']['offset_stats']
        print(f"    Mean: {coarse_offset.get('mean', 0):.2f}px")
        print(f"    Median: {coarse_offset.get('median', 0):.2f}px")
        print(f"    Min: {coarse_offset.get('min', 0):.2f}px, Max: {coarse_offset.get('max', 0):.2f}px")
        print(f"    Accuracy: 1px={coarse_offset.get('acc_1px', 0):.2f}%, 5px={coarse_offset.get('acc_5px', 0):.2f}%, " +
              f"10px={coarse_offset.get('acc_10px', 0):.2f}%, 20px={coarse_offset.get('acc_20px', 0):.2f}%")
        print("  Refined (DRL+LightGlue):")
        refined_offset = results['refined']['offset_stats']
        print(f"    Mean: {refined_offset.get('mean', 0):.2f}px")
        print(f"    Median: {refined_offset.get('median', 0):.2f}px")
        print(f"    Min: {refined_offset.get('min', 0):.2f}px, Max: {refined_offset.get('max', 0):.2f}px")
        print(f"    Accuracy: 1px={refined_offset.get('acc_1px', 0):.2f}%, 5px={refined_offset.get('acc_5px', 0):.2f}%, " +
              f"10px={refined_offset.get('acc_10px', 0):.2f}%, 20px={refined_offset.get('acc_20px', 0):.2f}%")
        print("=" * 60)

    def _save_results(self, results, detailed_results):
        """保存结果到txt文件"""
        txt_path = os.path.join(self.config.OUTPUT_DIR, "cascade_results.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            # 写入标题
            f.write("级联定位系统测试结果\n")
            f.write("=" * 100 + "\n\n")

            # 第一部分：每张图片的详细信息
            f.write("每张图片的详细结果\n")
            f.write("-" * 120 + "\n")
            f.write(f"{'场景ID':<30} {'UAV特征':<12} {'卫星特征':<12} {'匹配点':<10} {'DRL误差(米)':<15} {'级联误差(米)':<18} {'改进(米)':<15}\n")
            f.write("-" * 120 + "\n")

            for item in detailed_results:
                # 从路径中提取场景ID（例如：PlaceName_Height_Index）
                scene_id = item['uav_path'].split('/')[-3] if '/' in item['uav_path'] else 'unknown'
                uav_features = item['refined']['num_uav_features']
                sat_features = item['refined']['num_sat_features']
                matches = item['refined']['num_matches']
                drl_error = item['coarse']['distance_m']
                cascade_error = item['refined']['distance_m']
                improvement = item['improvement_m']

                f.write(f"{scene_id:<30} {uav_features:<12} {sat_features:<12} {matches:<10} {drl_error:<15.2f} {cascade_error:<18.2f} {improvement:<15.2f}\n")

            # 第二部分：总体统计信息
            f.write("\n" + "=" * 100 + "\n")
            f.write("总体统计信息\n")
            f.write("=" * 100 + "\n\n")

            # 基本信息
            f.write(f"总样本数: {results['total_samples']}\n")
            f.write(f"精细化样本数: {results['refined_count']} ({results['refined_ratio']:.2%})\n")
            f.write(f"平均无人机特征点数: {results['avg_uav_features']:.1f}\n")
            f.write(f"平均卫星特征点数: {results['avg_sat_features']:.1f}\n")
            f.write(f"平均匹配点数: {results['avg_matches']:.1f}\n")
            f.write(f"总耗时: {results['time_elapsed']:.2f}秒\n\n")

            # RDS Score
            f.write("-" * 100 + "\n")
            f.write("RDS分数:\n")
            f.write(f"  粗定位(DRL):              {results['coarse']['rds']:.4f}\n")
            f.write(f"  精细化(DRL+LightGlue):    {results['refined']['rds']:.4f}\n")
            f.write(f"  提升:                     {results['improvement']['rds_gain']:+.4f}\n\n")

            # 平均距离
            f.write("-" * 100 + "\n")
            f.write("平均定位误差(米):\n")
            f.write(f"  粗定位(DRL):              {results['coarse']['avg_distance_m']:.2f}米\n")
            f.write(f"  精细化(DRL+LightGlue):    {results['refined']['avg_distance_m']:.2f}米\n")
            f.write(f"  减少:                     {results['improvement']['distance_reduction_m']:.2f}米\n\n")

            # MA@K
            f.write("-" * 100 + "\n")
            f.write("MA@K (米级精度):\n")
            f.write(f"  {'阈值(米)':<8} {'粗定位':<12} {'精细化':<12} {'提升':<10}\n")
            for k in self.config.MA_K_LIST:
                coarse_ma = results['coarse']['ma'][k]
                refined_ma = results['refined']['ma'][k]
                gain = results['improvement']['ma_gain'][k]
                f.write(f"  {k:<8} {coarse_ma:<12.4f} {refined_ma:<12.4f} {gain:+.4f}\n")

            # 像素偏移量统计
            f.write("\n" + "-" * 100 + "\n")
            f.write("像素偏移量统计:\n")
            f.write("  粗定位(DRL):\n")
            coarse_offset = results['coarse']['offset_stats']
            f.write(f"    平均值:   {coarse_offset.get('mean', 0):.2f}像素\n")
            f.write(f"    中位数:   {coarse_offset.get('median', 0):.2f}像素\n")
            f.write(f"    最小值:   {coarse_offset.get('min', 0):.2f}像素\n")
            f.write(f"    最大值:   {coarse_offset.get('max', 0):.2f}像素\n")
            f.write(f"    准确率: 1像素={coarse_offset.get('acc_1px', 0):.2f}%, "
                   f"5像素={coarse_offset.get('acc_5px', 0):.2f}%, "
                   f"10像素={coarse_offset.get('acc_10px', 0):.2f}%, "
                   f"20像素={coarse_offset.get('acc_20px', 0):.2f}%\n")
            f.write("\n  精细化(DRL+LightGlue):\n")
            refined_offset = results['refined']['offset_stats']
            f.write(f"    平均值:   {refined_offset.get('mean', 0):.2f}像素\n")
            f.write(f"    中位数:   {refined_offset.get('median', 0):.2f}像素\n")
            f.write(f"    最小值:   {refined_offset.get('min', 0):.2f}像素\n")
            f.write(f"    最大值:   {refined_offset.get('max', 0):.2f}像素\n")
            f.write(f"    准确率: 1像素={refined_offset.get('acc_1px', 0):.2f}%, "
                   f"5像素={refined_offset.get('acc_5px', 0):.2f}%, "
                   f"10像素={refined_offset.get('acc_10px', 0):.2f}%, "
                   f"20像素={refined_offset.get('acc_20px', 0):.2f}%\n")

            f.write("\n" + "=" * 100 + "\n")

        print(f"\n结果已保存至: {txt_path}")


def main():
    parser = argparse.ArgumentParser(description='Cascade Localization Test')
    parser.add_argument('--config', default='/Users/demea13/Desktop/工作/跨视角定位/DRL/my_config/config/MixCvT13_FPN128_outstride1nearest_CE_Balance_cr31.py',
                        type=str, help='DRL config file path')
    parser.add_argument('--checkpoint', default="/Users/demea13/Desktop/工作/跨视角定位/DRL/my_config/pretrain/net_best.pth",
                        type=str, help='DRL checkpoint path')
    parser.add_argument('--crop_size', type=int, default=None,
                       help='Crop window size (overrides config.py)')
    parser.add_argument('--preset', type=str, default='balanced',
                       choices=['fast', 'balanced', 'accurate', 'aggressive', 'disk', 'enhanced', 'superpoint'],
                       help='Configuration preset (default: balanced, use aggressive for difficult matching)')
    parser.add_argument('--refine_method', type=str, default='homography',
                       choices=['homography', 'offset'],
                       help='Refinement method: homography (Solution A, recommended) or offset (median offset)')
    parser.add_argument('--save_nums', default=10, type=int,
                       help='Number of images to process (None for all)')

    args = parser.parse_args()

    # 加载DRL配置文件（从--config参数）
    cfg = Config.fromfile(args.config)

    # 加载级联配置
    config = CascadeConfig.get_preset(args.preset)

    # 从DRL配置中提取数据集路径和模式
    if "data_config" in cfg:
        if "test_dir" in cfg.data_config:
            test_dir = cfg.data_config["test_dir"]
            # 将相对路径转换为绝对路径（相对于配置文件所在目录）
            if not os.path.isabs(test_dir):
                config_dir = os.path.dirname(os.path.abspath(args.config))
                test_dir = os.path.abspath(os.path.join(config_dir, test_dir))
            config.TEST_DATA_DIR = test_dir
        if "test_mode" in cfg.data_config:
            config.TEST_MODE = cfg.data_config.get("test_mode", "merge_test_700-1800_cr0.95_stride100")

    # 覆盖配置（命令行参数优先级最高）
    if args.config:
        config.DRL_CONFIG = args.config
    if args.checkpoint:
        config.DRL_CHECKPOINT = args.checkpoint
    if args.crop_size:
        config.CROP_SIZE = args.crop_size
    if args.refine_method:
        config.REFINE_METHOD = args.refine_method

    # 创建定位器并测试
    localizer = CascadeLocalizer(config)
    localizer.test(save_nums=args.save_nums)


if __name__ == '__main__':
    main()
