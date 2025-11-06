"""
增强版LightGlue精细化模块 - 多特征提取器 + 多尺度 + 自适应匹配
Enhanced LightGlue Refinement Module - Multi-extractors + Multi-scale + Adaptive Matching

改进点:
1. 支持多种深度学习特征提取器 (SuperPoint, DISK, ALIKED, SIFT)
2. 多尺度特征提取,增加特征点数量
3. 自适应匹配策略:级联匹配,先宽松后严格
4. 更大的裁剪窗口选项
5. 更激进的图像预处理
"""

import sys
import os
import cv2
import numpy as np
import torch
from typing import Tuple, Optional, Dict, List
from pathlib import Path

# 添加LightGlue路径
LIGHTGLUE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "LightGlue"
)
if LIGHTGLUE_PATH not in sys.path:
    sys.path.insert(0, LIGHTGLUE_PATH)

try:
    from lightglue import LightGlue, SIFT, SuperPoint, DISK, ALIKED
    from lightglue.utils import load_image, rbd
    LIGHTGLUE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: LightGlue not fully available: {e}")
    LIGHTGLUE_AVAILABLE = False


class EnhancedRefiner:
    """
    增强版精细化定位器

    核心改进:
    1. 支持多种特征提取器 (SuperPoint > DISK > ALIKED > SIFT)
    2. 多尺度特征提取策略
    3. 自适应级联匹配
    """

    def __init__(self, config):
        """
        初始化增强版精细化模块

        Args:
            config: CascadeConfig配置对象
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 初始化CLAHE (更激进的参数)
        if config.USE_CLAHE:
            self.clahe = cv2.createCLAHE(
                clipLimit=config.CLAHE_CLIP_LIMIT,
                tileGridSize=config.CLAHE_GRID_SIZE
            )

        # 初始化特征提取器和匹配器
        self.extractor = None
        self.matcher = None
        self._init_feature_extractor()

        print(f"[EnhancedRefiner] Initialized on {self.device}")
        print(f"[EnhancedRefiner] Feature type: {config.FEATURE_TYPE}")
        print(f"[EnhancedRefiner] Crop size: {config.CROP_SIZE}")

    def _init_feature_extractor(self):
        """初始化特征提取器和匹配器"""
        feature_type = self.config.FEATURE_TYPE.lower()
        self.use_opencv = False

        if not LIGHTGLUE_AVAILABLE:
            print("[EnhancedRefiner] LightGlue not available, using SIFT + OpenCV")
            self._init_sift_opencv()
            return

        try:
            if feature_type == "superpoint":
                self.extractor = SuperPoint(max_num_keypoints=4096).eval().to(self.device)
                self.matcher = LightGlue(features='superpoint').eval().to(self.device)
                print("[EnhancedRefiner] Using SuperPoint + LightGlue")

            elif feature_type == "disk":
                self.extractor = DISK(max_num_keypoints=4096).eval().to(self.device)
                self.matcher = LightGlue(features='disk').eval().to(self.device)
                print("[EnhancedRefiner] Using DISK + LightGlue")

            elif feature_type == "aliked":
                self.extractor = ALIKED(max_num_keypoints=4096).eval().to(self.device)
                self.matcher = LightGlue(features='aliked').eval().to(self.device)
                print("[EnhancedRefiner] Using ALIKED + LightGlue")

            elif feature_type == "sift":
                # SIFT需要使用OpenCV而不是LightGlue的SIFT实现，因为LightGlue要求scales和oris
                # 但出于性能考虑，默认改用SuperPoint
                print("[EnhancedRefiner] SIFT with LightGlue requires scales/oris, falling back to SuperPoint")
                self.extractor = SuperPoint(max_num_keypoints=4096).eval().to(self.device)
                self.matcher = LightGlue(features='superpoint').eval().to(self.device)
                print("[EnhancedRefiner] Using SuperPoint + LightGlue")
                return

            else:
                print(f"[EnhancedRefiner] Unknown feature type: {feature_type}, falling back to SIFT+OpenCV")
                self._init_sift_opencv()

        except Exception as e:
            print(f"[EnhancedRefiner] Failed to initialize {feature_type}: {e}")
            print("[EnhancedRefiner] Falling back to SIFT + OpenCV")
            self._init_sift_opencv()

    def _init_sift_opencv(self):
        """初始化SIFT + OpenCV BFMatcher作为备用"""
        self.extractor = cv2.SIFT_create(nfeatures=self.config.SIFT_NUM_FEATURES)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.use_opencv = True

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        增强版图像预处理 - 多种增强技术组合

        增强技术包括:
        1. CLAHE (对比度受限自适应直方图均衡化)
        2. 双边滤波 (保边去噪)
        3. 锐化 (增强细节)
        4. 伽马校正 (可选)

        Args:
            image: 输入图像 [H, W, C] 或 [H, W]

        Returns:
            processed_image: 预处理后的图像
        """
        if not self.config.USE_CLAHE:
            return image

        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            is_color = True
        else:
            gray = image
            is_color = False

        # 1. 应用CLAHE (对比度增强)
        enhanced = self.clahe.apply(gray)

        # 2. 双边滤波 (保边去噪，保留边缘同时减少噪声)
        enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=50, sigmaSpace=50)

        # 3. 锐化 (增强边缘和细节)
        # 使用Unsharp Mask方法
        gaussian_blur = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
        enhanced = cv2.addWeighted(enhanced, 1.5, gaussian_blur, -0.5, 0)

        # 4. 归一化到[0, 255]范围
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

        # 如果原图是彩色,转换回彩色
        if is_color:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

        return enhanced

    def crop_satellite_region(
        self,
        satellite_img: np.ndarray,
        coarse_x: int,
        coarse_y: int,
        uav_size: Tuple[int, int]
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        裁剪卫星图像局部区域 - 裁剪与UAV图像相同尺寸的区域

        Args:
            satellite_img: 卫星图像 [H, W, C]
            coarse_x: 粗定位X坐标（行索引）
            coarse_y: 粗定位Y坐标（列索引）
            uav_size: UAV图像尺寸 (height, width)

        Returns:
            cropped_img: 裁剪后的图像（与UAV相同尺寸）
            offset: (offset_x, offset_y) 裁剪区域左上角坐标
        """
        h, w = satellite_img.shape[:2]
        uav_h, uav_w = uav_size

        half_h = uav_h // 2
        half_w = uav_w // 2

        # 计算裁剪区域（确保不越界）
        x1 = max(0, coarse_x - half_h)
        y1 = max(0, coarse_y - half_w)
        x2 = min(h, coarse_x + half_h)
        y2 = min(w, coarse_y + half_w)

        # 直接裁剪
        cropped_img = satellite_img[x1:x2, y1:y2]

        # 如果裁剪区域尺寸不足，进行padding
        if cropped_img.shape[0] < uav_h or cropped_img.shape[1] < uav_w:
            # 计算需要的padding
            pad_h = max(0, uav_h - cropped_img.shape[0])
            pad_w = max(0, uav_w - cropped_img.shape[1])

            # 对称padding
            pad_h_top = pad_h // 2
            pad_h_bottom = pad_h - pad_h_top
            pad_w_left = pad_w // 2
            pad_w_right = pad_w - pad_w_left

            if len(cropped_img.shape) == 3:
                cropped_img = cv2.copyMakeBorder(
                    cropped_img,
                    pad_h_top, pad_h_bottom,
                    pad_w_left, pad_w_right,
                    cv2.BORDER_REFLECT
                )
            else:
                cropped_img = cv2.copyMakeBorder(
                    cropped_img,
                    pad_h_top, pad_h_bottom,
                    pad_w_left, pad_w_right,
                    cv2.BORDER_REFLECT
                )

        # 确保最终尺寸精确匹配UAV图像
        if cropped_img.shape[0] != uav_h or cropped_img.shape[1] != uav_w:
            cropped_img = cv2.resize(cropped_img, (uav_w, uav_h))

        return cropped_img, (x1, y1)

    def extract_features_multiscale(
        self,
        image: np.ndarray,
        scales: List[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        多尺度金字塔特征提取

        构建图像金字塔并在每层提取特征，然后合并到原始尺度。
        使用更密集的尺度采样以捕获不同尺度的特征。

        Args:
            image: 输入图像 [H, W, C] 或 [H, W]
            scales: 尺度列表，默认使用金字塔尺度 [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5]

        Returns:
            keypoints: 关键点坐标 [N, 2]
            descriptors: 描述符 [N, D]
        """
        # 默认使用更密集的金字塔尺度
        if scales is None:
            scales = [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5]

        all_kpts = []
        all_descs = []
        all_scales = []  # 记录每个特征点的尺度

        h, w = image.shape[:2]

        if self.config.VERBOSE:
            print(f"[EnhancedRefiner] Multi-scale pyramid extraction with {len(scales)} scales: {scales}")

        for scale in scales:
            # 缩放图像构建金字塔
            if scale != 1.0:
                scaled_h, scaled_w = int(h * scale), int(w * scale)
                if scaled_h < 20 or scaled_w < 20:
                    # 跳过太小的尺度
                    continue
                scaled_img = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
            else:
                scaled_img = image

            # 在当前尺度提取特征
            kpts, descs = self.extract_features_single_scale(scaled_img)

            if len(kpts) > 0:
                # 将关键点坐标缩放回原始尺寸
                kpts_rescaled = kpts / scale
                all_kpts.append(kpts_rescaled)
                all_descs.append(descs)
                # 记录尺度信息（用于后续筛选）
                all_scales.extend([scale] * len(kpts))

        if len(all_kpts) == 0:
            return np.array([]), np.array([])

        # 合并所有尺度的特征
        keypoints = np.vstack(all_kpts)
        descriptors = np.vstack(all_descs)
        scale_info = np.array(all_scales)

        # NMS: 去除重复的关键点（使用更大的半径以避免过度聚集）
        keypoints, descriptors = self._nms_keypoints(keypoints, descriptors, radius=3.0)

        if self.config.VERBOSE:
            print(f"[EnhancedRefiner] Extracted {len(keypoints)} features after NMS from {sum(len(k) for k in all_kpts)} total")

        return keypoints, descriptors

    def _nms_keypoints(
        self,
        keypoints: np.ndarray,
        descriptors: np.ndarray,
        radius: float = 5.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        对关键点进行非极大值抑制,去除重复点

        Args:
            keypoints: [N, 2]
            descriptors: [N, D]
            radius: NMS半径

        Returns:
            filtered_keypoints: [M, 2]
            filtered_descriptors: [M, D]
        """
        if len(keypoints) == 0:
            return keypoints, descriptors

        # 简单的基于距离的NMS
        keep_mask = np.ones(len(keypoints), dtype=bool)

        for i in range(len(keypoints)):
            if not keep_mask[i]:
                continue

            # 计算与其他点的距离
            dists = np.linalg.norm(keypoints[i+1:] - keypoints[i], axis=1)

            # 抑制距离小于radius的点
            suppress_indices = np.where(dists < radius)[0] + i + 1
            keep_mask[suppress_indices] = False

        return keypoints[keep_mask], descriptors[keep_mask]

    def extract_features_single_scale(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        单尺度特征提取

        Args:
            image: 输入图像 [H, W, C] 或 [H, W]

        Returns:
            keypoints: 关键点坐标 [N, 2]
            descriptors: 描述符 [N, D]
        """
        # OpenCV SIFT
        if self.use_opencv:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image

            kps, descs = self.extractor.detectAndCompute(gray, None)

            if descs is None or len(kps) == 0:
                return np.array([]), np.array([])

            keypoints = np.array([kp.pt for kp in kps], dtype=np.float32)
            return keypoints, descs

        # LightGlue特征提取器
        else:
            # 转换为torch tensor
            if len(image.shape) == 2:
                image_gray = image
            else:
                image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

            # 归一化到[0, 1]
            image_tensor = torch.from_numpy(image_gray).float().to(self.device) / 255.0
            image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

            # 提取特征
            with torch.no_grad():
                feats = self.extractor({'image': image_tensor})

            # 提取关键点和描述符
            keypoints = feats['keypoints'][0].cpu().numpy()  # [N, 2]
            descriptors = feats['descriptors'][0].cpu().numpy()  # [N, D]

            return keypoints, descriptors

    def match_features_adaptive(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        自适应级联匹配策略 - 优化版本

        改进策略:
        1. 优先保证匹配质量而不是数量
        2. 高质量匹配 (threshold=0.15) 需要最少10个匹配
        3. 中等质量匹配 (threshold=0.25) 需要最少8个匹配
        4. 低质量匹配 (threshold=0.35) 需要最少5个匹配

        Args:
            kpts0: UAV关键点 [N0, 2]
            desc0: UAV描述符 [N0, D]
            kpts1: 卫星关键点 [N1, 2]
            desc1: 卫星描述符 [N1, D]

        Returns:
            matches: 匹配索引对 [M, 2]
            threshold_used: 实际使用的阈值
        """
        # 优化的级联阈值策略 - 优先质量
        thresholds = [0.15, 0.25, 0.35]
        min_matches_required = [10, 8, 5]  # 每个阈值对应的最小匹配数要求

        for threshold, min_matches in zip(thresholds, min_matches_required):
            matches = self._match_with_threshold(kpts0, desc0, kpts1, desc1, threshold)

            if len(matches) >= min_matches:
                if self.config.VERBOSE:
                    print(f"[EnhancedRefiner] Adaptive matching succeeded with threshold={threshold:.2f}, matches={len(matches)}")
                return matches, threshold

        # 如果所有阈值都失败,返回最宽松阈值的结果（但会在后续RANSAC中过滤）
        matches = self._match_with_threshold(kpts0, desc0, kpts1, desc1, thresholds[-1])
        if self.config.VERBOSE:
            print(f"[EnhancedRefiner] Using fallback threshold={thresholds[-1]:.2f}, matches={len(matches)}")
        return matches, thresholds[-1]

    def _match_with_threshold(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        """
        使用指定阈值进行特征匹配

        Args:
            kpts0: UAV关键点 [N0, 2]
            desc0: UAV描述符 [N0, D]
            kpts1: 卫星关键点 [N1, 2]
            desc1: 卫星描述符 [N1, D]
            threshold: 匹配阈值

        Returns:
            matches: 匹配索引对 [M, 2]
        """
        # OpenCV BFMatcher
        if self.use_opencv:
            return self._match_opencv(desc0, desc1)

        # LightGlue匹配
        else:
            return self._match_lightglue(kpts0, desc0, kpts1, desc1, threshold)

    def _match_lightglue(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        """使用LightGlue进行匹配"""
        try:
            # 转换为torch tensor
            kpts0_t = torch.from_numpy(kpts0).float().to(self.device).unsqueeze(0)
            desc0_t = torch.from_numpy(desc0).float().to(self.device).unsqueeze(0)
            kpts1_t = torch.from_numpy(kpts1).float().to(self.device).unsqueeze(0)
            desc1_t = torch.from_numpy(desc1).float().to(self.device).unsqueeze(0)

            # 构建输入字典
            feats0 = {'keypoints': kpts0_t, 'descriptors': desc0_t}
            feats1 = {'keypoints': kpts1_t, 'descriptors': desc1_t}

            # 执行匹配
            with torch.no_grad():
                matches_dict = self.matcher({'image0': feats0, 'image1': feats1})

            # 提取匹配
            matches01 = matches_dict['matches0'][0].cpu().numpy()  # [N0]

            # 构建匹配对 (只保留有效匹配)
            valid = matches01 > -1
            matches = np.stack([np.where(valid)[0], matches01[valid]], axis=1)

            return matches

        except Exception as e:
            print(f"[EnhancedRefiner] LightGlue matching failed: {e}")
            return self._match_opencv(desc0, desc1)

    def _match_opencv(
        self,
        desc0: np.ndarray,
        desc1: np.ndarray
    ) -> np.ndarray:
        """使用OpenCV BFMatcher进行匹配"""
        matches = self.bf_matcher.knnMatch(desc0, desc1, k=2)

        # Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append([m.queryIdx, m.trainIdx])

        if len(good_matches) == 0:
            return np.array([])

        return np.array(good_matches, dtype=np.int32)

    def compute_homography(
        self,
        kpts_uav: np.ndarray,
        kpts_sat: np.ndarray,
        matches: np.ndarray
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        计算单应性矩阵 - 已弃用，改用偏移量方法

        Args:
            kpts_uav: UAV关键点 [N0, 2]
            kpts_sat: 卫星关键点 [N1, 2]
            matches: 匹配索引对 [M, 2]

        Returns:
            H: 单应性矩阵 [3, 3]
            inlier_mask: 内点掩码 [M]
        """
        if len(matches) < 4:
            return None, np.array([])

        # 提取匹配点对
        src_pts = kpts_uav[matches[:, 0]]
        dst_pts = kpts_sat[matches[:, 1]]

        # RANSAC估计单应性矩阵
        H, inlier_mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            ransacReprojThreshold=self.config.RANSAC_REPROJ_THRESHOLD
        )

        if H is None:
            return None, np.array([])

        return H, inlier_mask.ravel()

    def compute_offset_from_matches(
        self,
        kpts_uav: np.ndarray,
        kpts_sat: np.ndarray,
        matches: np.ndarray
    ) -> Tuple[float, float, int]:
        """
        使用匹配点对计算中位数偏移量（替代H矩阵方法）

        这是一个更鲁棒的方法，不依赖精确的几何模型。
        只计算匹配点对在卫星坐标系中的平均/中位偏移。

        Args:
            kpts_uav: UAV关键点 [N0, 2]
            kpts_sat: 卫星关键点 [N1, 2]
            matches: 匹配索引对 [M, 2]

        Returns:
            offset_x: 行方向中位数偏移
            offset_y: 列方向中位数偏移
            inlier_count: 内点数
        """
        if len(matches) < 3:
            return 0.0, 0.0, 0

        # 提取匹配点对
        src_pts = kpts_uav[matches[:, 0]]  # [M, 2] (x, y)
        dst_pts = kpts_sat[matches[:, 1]]  # [M, 2] (x, y)

        # 计算偏移量（卫星坐标 - UAV坐标）
        offsets = dst_pts - src_pts  # [M, 2]

        # 使用中位数而不是平均值，对异常值鲁棒
        offset_y = np.median(offsets[:, 0])  # x方向（列）
        offset_x = np.median(offsets[:, 1])  # y方向（行）

        # 计算内点数（偏移量接近中位数的点）
        distances = np.linalg.norm(
            offsets - np.array([offset_y, offset_x]),
            axis=1
        )
        threshold = np.percentile(distances, 75)  # 75%分位数作为阈值
        inlier_mask = distances < threshold
        inlier_count = np.sum(inlier_mask)

        return float(offset_x), float(offset_y), int(inlier_count)

    def refine(
        self,
        uav_img: np.ndarray,
        satellite_img: np.ndarray,
        coarse_x: int,
        coarse_y: int
    ) -> Tuple[int, int, Dict]:
        """
        增强版精细化定位主函数

        Args:
            uav_img: UAV图像 [H, W, C]
            satellite_img: 卫星图像 [H, W, C]
            coarse_x: DRL粗定位X坐标
            coarse_y: DRL粗定位Y坐标

        Returns:
            refined_x: 精细化后的X坐标
            refined_y: 精细化后的Y坐标
            info: 中间结果字典
        """
        info = {
            "num_matches": 0,
            "num_inliers": 0,
            "num_uav_features": 0,
            "num_sat_features": 0,
            "homography": None,
            "threshold_used": 0.0,
            "success": False,
            "method": "enhanced_homography"
        }

        # 1. 获取UAV图像尺寸并裁剪卫星图像到相同尺寸
        uav_h, uav_w = uav_img.shape[:2]
        crop_satellite, (crop_offset_x, crop_offset_y) = self.crop_satellite_region(
            satellite_img, coarse_x, coarse_y, uav_size=(uav_h, uav_w)
        )

        # 2. 由于裁剪已经保证了相同尺寸，不再需要resize
        # 尺度因子为1（无缩放）
        scale_x = scale_y = 1.0

        # 3. 图像预处理增强
        if self.config.USE_CLAHE:
            uav_img_processed = self.preprocess_image(uav_img)
            crop_satellite_processed = self.preprocess_image(crop_satellite)
        else:
            uav_img_processed = uav_img
            crop_satellite_processed = crop_satellite

        # 4. 多尺度金字塔特征提取
        use_multiscale = getattr(self.config, 'USE_MULTISCALE', True)

        if use_multiscale:
            # 使用更密集的金字塔尺度
            kpts_uav, desc_uav = self.extract_features_multiscale(
                uav_img_processed,
                scales=None  # 使用默认的7层金字塔
            )
            kpts_sat, desc_sat = self.extract_features_multiscale(
                crop_satellite_processed,
                scales=None  # 使用默认的7层金字塔
            )
        else:
            kpts_uav, desc_uav = self.extract_features_single_scale(uav_img_processed)
            kpts_sat, desc_sat = self.extract_features_single_scale(crop_satellite_processed)

        info["num_uav_features"] = len(kpts_uav)
        info["num_sat_features"] = len(kpts_sat)

        if self.config.VERBOSE:
            print(f"[EnhancedRefiner] UAV features: {len(kpts_uav)}, Satellite features: {len(kpts_sat)}")

        if len(kpts_uav) == 0 or len(kpts_sat) == 0:
            if self.config.VERBOSE:
                print("[EnhancedRefiner] Feature extraction failed")
            return coarse_x, coarse_y, info

        # 5. 自适应级联匹配 (方案C)
        matches, threshold_used = self.match_features_adaptive(
            kpts_uav, desc_uav, kpts_sat, desc_sat
        )

        info["num_matches"] = len(matches)
        info["threshold_used"] = threshold_used

        # 6. 检查匹配点数量 - 更严格的要求以确保质量
        if len(matches) < self.config.MIN_MATCH_COUNT:
            if self.config.VERBOSE:
                print(f"[EnhancedRefiner] Insufficient matches ({len(matches)} < {self.config.MIN_MATCH_COUNT})")
            return coarse_x, coarse_y, info

        # 7. 使用中位数偏移方法替代H矩阵（更鲁棒）
        offset_x, offset_y, inlier_count = self.compute_offset_from_matches(
            kpts_uav, kpts_sat, matches
        )

        # 要求至少60%的点是内点
        if inlier_count < len(matches) * 0.6:
            if self.config.VERBOSE:
                print(f"[EnhancedRefiner] Insufficient inliers ({inlier_count} < {len(matches)*0.6:.1f})")
            return coarse_x, coarse_y, info

        info["num_inliers"] = int(inlier_count)
        info["homography"] = None  # 不再使用H矩阵
        info["success"] = True

        # 8. 缩放偏移量回原始卫星图尺寸（如果进行了尺寸匹配）
        if self.config.MATCH_IMAGE_SIZE:
            # 偏移量是在缩放后的图像中计算的，需要缩放回原始尺寸
            offset_y = offset_y * scale_y  # 列方向
            offset_x = offset_x * scale_x  # 行方向

        # 9. 应用偏移量得到精细化坐标
        refined_x = int(coarse_x + offset_x)
        refined_y = int(coarse_y + offset_y)

        # 10. 验证精细化坐标的合理性
        # 如果精细化偏移过大（超过裁剪窗口大小），则拒绝
        max_offset = self.config.CROP_SIZE * 0.8
        if abs(offset_x) > max_offset or abs(offset_y) > max_offset:
            if self.config.VERBOSE:
                print(f"[EnhancedRefiner] Offset too large: ({offset_x:.1f}, {offset_y:.1f}) > {max_offset:.1f}")
            return coarse_x, coarse_y, info

        # 11. 确保坐标在有效范围内
        refined_x = np.clip(refined_x, 0, satellite_img.shape[0] - 1)
        refined_y = np.clip(refined_y, 0, satellite_img.shape[1] - 1)

        if self.config.VERBOSE:
            print(f"[EnhancedRefiner] Success! Matches: {len(matches)}, "
                  f"Inliers: {info['num_inliers']}/{len(matches)}, "
                  f"Refined: ({refined_x}, {refined_y})")

        return refined_x, refined_y, info

    def visualize_matches(
        self,
        uav_img: np.ndarray,
        satellite_img: np.ndarray,
        coarse_x: int,
        coarse_y: int,
        refined_x: int,
        refined_y: int,
        info: Dict
    ) -> np.ndarray:
        """
        可视化匹配结果

        Args:
            uav_img: UAV图像
            satellite_img: 卫星图像
            coarse_x, coarse_y: 粗定位坐标
            refined_x, refined_y: 精细化坐标
            info: 精细化信息

        Returns:
            vis_img: 可视化图像
        """
        # 裁剪卫星图像（与UAV相同尺寸）
        uav_h, uav_w = uav_img.shape[:2]
        crop_satellite, _ = self.crop_satellite_region(
            satellite_img, coarse_x, coarse_y, uav_size=(uav_h, uav_w)
        )

        # 重新提取特征和匹配
        kpts_uav, desc_uav = self.extract_features_single_scale(uav_img)
        kpts_sat, desc_sat = self.extract_features_single_scale(crop_satellite)

        if len(kpts_uav) == 0 or len(kpts_sat) == 0:
            return np.hstack([uav_img, crop_satellite])

        matches, _ = self.match_features_adaptive(kpts_uav, desc_uav, kpts_sat, desc_sat)

        if len(matches) == 0:
            return np.hstack([uav_img, crop_satellite])

        # 计算单应性矩阵
        H, inlier_mask = self.compute_homography(kpts_uav, kpts_sat, matches)

        # 只绘制内点
        if H is not None and len(inlier_mask) > 0:
            inlier_matches = matches[inlier_mask.astype(bool)]
            cv_matches = [cv2.DMatch(m[0], m[1], 0) for m in inlier_matches]
        else:
            cv_matches = [cv2.DMatch(m[0], m[1], 0) for m in matches]

        cv_kpts_uav = [cv2.KeyPoint(kp[0], kp[1], 1) for kp in kpts_uav]
        cv_kpts_sat = [cv2.KeyPoint(kp[0], kp[1], 1) for kp in kpts_sat]

        # 绘制匹配
        vis_img = cv2.drawMatches(
            uav_img, cv_kpts_uav,
            crop_satellite, cv_kpts_sat,
            cv_matches, None,
            matchColor=(0, 255, 0),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        # 添加文本信息
        text = (f"UAV: {info['num_uav_features']} | SAT: {info['num_sat_features']} | "
                f"Matches: {info['num_matches']} | Inliers: {info['num_inliers']} | "
                f"Method: Enhanced ({self.config.FEATURE_TYPE})")
        cv2.putText(vis_img, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return vis_img
