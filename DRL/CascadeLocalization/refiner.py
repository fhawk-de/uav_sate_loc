"""
LightGlue精细化模块
Refinement module using LightGlue for fine localization
"""

import sys
import os
import cv2
import numpy as np
import torch
from typing import Tuple, Optional, Dict

# 添加LightGlue路径
LIGHTGLUE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "LightGlue"
)
if LIGHTGLUE_PATH not in sys.path:
    sys.path.insert(0, LIGHTGLUE_PATH)

try:
    from lightglue import LightGlue, SIFT
    from lightglue.utils import load_image, rbd
    LIGHTGLUE_AVAILABLE = True
except ImportError:
    print("Warning: LightGlue not found. Using fallback OpenCV matching.")
    LIGHTGLUE_AVAILABLE = False


class LightGlueRefiner:
    """
    LightGlue精细化定位器

    功能：
    1. 根据DRL粗定位结果裁剪卫星图像局部区域
    2. 使用SIFT提取UAV和卫星图像的关键点
    3. 使用LightGlue匹配关键点
    4. 计算偏移量，修正粗定位坐标
    """

    def __init__(self, config):
        """
        初始化精细化模块

        Args:
            config: CascadeConfig配置对象
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 初始化SIFT特征提取器
        self.sift = cv2.SIFT_create(nfeatures=config.SIFT_NUM_FEATURES)

        # 初始化CLAHE（对比度限制自适应直方图均衡化）
        if config.USE_CLAHE:
            self.clahe = cv2.createCLAHE(
                clipLimit=config.CLAHE_CLIP_LIMIT,
                tileGridSize=config.CLAHE_GRID_SIZE
            )

        # 初始化LightGlue匹配器（如果可用）
        if LIGHTGLUE_AVAILABLE:
            try:
                # 注意：LightGlue直接从kornia导入
                from kornia.feature import LightGlueMatcher
                self.matcher = LightGlueMatcher(
                    config.FEATURE_TYPE,
                    params={
                        "filter_threshold": config.MATCH_CONFIDENCE_THRESHOLD,
                    }
                ).to(self.device).eval()
                self.use_lightglue = True
                print(f"[Refiner] Using LightGlue matcher on {self.device}")
            except Exception as e:
                print(f"[Refiner] Failed to load LightGlue: {e}")
                print("[Refiner] Falling back to OpenCV BFMatcher")
                self.use_lightglue = False
                self._init_opencv_matcher()
        else:
            self.use_lightglue = False
            self._init_opencv_matcher()

    def _init_opencv_matcher(self):
        """初始化OpenCV的BFMatcher作为备用"""
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        图像预处理：CLAHE直方图均衡化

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
        else:
            gray = image

        # 应用CLAHE
        enhanced = self.clahe.apply(gray)

        # 如果原图是彩色，转换回彩色
        if len(image.shape) == 3:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

        return enhanced

    def crop_satellite_region(
        self,
        satellite_img: np.ndarray,
        coarse_x: int,
        coarse_y: int,
        crop_size: int
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        裁剪卫星图像局部区域

        Args:
            satellite_img: 卫星图像 [H, W, C]
            coarse_x: 粗定位X坐标（行索引）
            coarse_y: 粗定位Y坐标（列索引）
            crop_size: 裁剪尺寸（正方形边长）

        Returns:
            cropped_img: 裁剪后的图像
            offset: (offset_x, offset_y) 裁剪区域左上角在原图中的坐标
        """
        h, w = satellite_img.shape[:2]
        half_size = crop_size // 2

        # 计算裁剪区域（确保不越界）
        x1 = max(0, coarse_x - half_size)
        y1 = max(0, coarse_y - half_size)
        x2 = min(h, coarse_x + half_size)
        y2 = min(w, coarse_y + half_size)

        # 裁剪
        cropped_img = satellite_img[x1:x2, y1:y2]

        # 如果裁剪后尺寸不足，进行padding
        if cropped_img.shape[0] < crop_size or cropped_img.shape[1] < crop_size:
            pad_h = max(0, crop_size - cropped_img.shape[0])
            pad_w = max(0, crop_size - cropped_img.shape[1])
            cropped_img = cv2.copyMakeBorder(
                cropped_img,
                pad_h // 2, pad_h - pad_h // 2,
                pad_w // 2, pad_w - pad_w // 2,
                cv2.BORDER_CONSTANT,
                value=[0, 0, 0]
            )

        return cropped_img, (x1, y1)

    def extract_features(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取SIFT特征

        Args:
            image: 输入图像 [H, W, C] 或 [H, W]

        Returns:
            keypoints: 关键点坐标 [N, 2]
            descriptors: 描述符 [N, 128]
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # 提取SIFT特征
        kps, descs = self.sift.detectAndCompute(gray, None)

        if descs is None or len(kps) == 0:
            return np.array([]), np.array([])

        # 提取关键点坐标
        keypoints = np.array([kp.pt for kp in kps], dtype=np.float32)

        return keypoints, descs

    def match_features_lightglue(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray
    ) -> np.ndarray:
        """
        使用LightGlue匹配特征（kornia版本）

        Args:
            kpts0: UAV关键点 [N0, 2]
            desc0: UAV描述符 [N0, 128]
            kpts1: 卫星关键点 [N1, 2]
            desc1: 卫星描述符 [N1, 128]

        Returns:
            matches: 匹配索引对 [M, 2]，每行为(idx0, idx1)
        """
        try:
            from kornia.feature import laf_from_center_scale_ori

            # 转换为torch tensor
            kpts0_t = torch.from_numpy(kpts0).float().to(self.device).unsqueeze(0)  # [1, N0, 2]
            desc0_t = torch.from_numpy(desc0).float().to(self.device).unsqueeze(0)  # [1, N0, 128]
            kpts1_t = torch.from_numpy(kpts1).float().to(self.device).unsqueeze(0)  # [1, N1, 2]
            desc1_t = torch.from_numpy(desc1).float().to(self.device).unsqueeze(0)  # [1, N1, 128]

            # 构造LAF (Local Affine Frames)
            # kornia需要LAF格式，我们只使用中心点
            scale = torch.ones(kpts0_t.shape[0], kpts0_t.shape[1], 1, 1).to(self.device)
            ori = torch.zeros(kpts0_t.shape[0], kpts0_t.shape[1], 1).to(self.device)
            laf0 = laf_from_center_scale_ori(kpts0_t, scale, ori)

            scale = torch.ones(kpts1_t.shape[0], kpts1_t.shape[1], 1, 1).to(self.device)
            ori = torch.zeros(kpts1_t.shape[0], kpts1_t.shape[1], 1).to(self.device)
            laf1 = laf_from_center_scale_ori(kpts1_t, scale, ori)

            # 执行匹配
            with torch.no_grad():
                dists, matches_idx = self.matcher(desc0_t, desc1_t, laf0, laf1)

            # 转换为numpy格式
            matches_idx = matches_idx[0].cpu().numpy()  # [M, 2]

            # 过滤掉无效匹配（-1）
            valid_mask = (matches_idx[:, 0] >= 0) & (matches_idx[:, 1] >= 0)
            matches = matches_idx[valid_mask]

            return matches

        except Exception as e:
            print(f"[Refiner] LightGlue matching failed: {e}")
            print("[Refiner] Falling back to OpenCV matcher")
            return self.match_features_opencv(desc0, desc1)

    def match_features_opencv(
        self,
        desc0: np.ndarray,
        desc1: np.ndarray
    ) -> np.ndarray:
        """
        使用OpenCV BFMatcher匹配特征（备用方案）

        Args:
            desc0: UAV描述符 [N0, 128]
            desc1: 卫星描述符 [N1, 128]

        Returns:
            matches: 匹配索引对 [M, 2]
        """
        # 使用KNN匹配，k=2
        matches = self.matcher.knnMatch(desc0, desc1, k=2)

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

    def compute_offset(
        self,
        kpts0: np.ndarray,
        kpts1: np.ndarray,
        matches: np.ndarray
    ) -> Tuple[float, float]:
        """
        计算匹配点的平均偏移量（方案C的简化方法）

        Args:
            kpts0: UAV关键点 [N0, 2]
            kpts1: 卫星关键点 [N1, 2]
            matches: 匹配索引对 [M, 2]

        Returns:
            offset_x: X方向偏移（行）
            offset_y: Y方向偏移（列）
        """
        if len(matches) == 0:
            return 0.0, 0.0

        # 提取匹配点对
        pts0 = kpts0[matches[:, 0]]  # [M, 2]
        pts1 = kpts1[matches[:, 1]]  # [M, 2]

        # 计算偏移向量（卫星坐标 - UAV坐标）
        offsets = pts1 - pts0  # [M, 2]

        # 使用中位数作为鲁棒估计（抗外点）
        if self.config.USE_RANSAC and len(matches) >= 4:
            # 使用RANSAC过滤外点
            _, inlier_mask = cv2.findHomography(
                pts0, pts1,
                cv2.RANSAC,
                self.config.RANSAC_REPROJ_THRESHOLD
            )
            if inlier_mask is not None:
                inlier_mask = inlier_mask.ravel() == 1
                if np.sum(inlier_mask) > 0:
                    offsets = offsets[inlier_mask]

        # 计算中位数偏移
        offset_y = np.median(offsets[:, 0])  # 注意：cv2关键点是(x,y)格式
        offset_x = np.median(offsets[:, 1])

        return offset_x, offset_y

    def refine(
        self,
        uav_img: np.ndarray,
        satellite_img: np.ndarray,
        coarse_x: int,
        coarse_y: int
    ) -> Tuple[int, int, Dict]:
        """
        精细化定位主函数

        Args:
            uav_img: UAV图像 [H, W, C]
            satellite_img: 卫星图像 [H, W, C]
            coarse_x: DRL粗定位X坐标（行索引）
            coarse_y: DRL粗定位Y坐标（列索引）

        Returns:
            refined_x: 精细化后的X坐标
            refined_y: 精细化后的Y坐标
            info: 包含中间结果的字典
                - "num_matches": 匹配点数量
                - "offset_x": X偏移量
                - "offset_y": Y偏移量
                - "success": 是否成功精细化
        """
        info = {
            "num_matches": 0,
            "num_uav_features": 0,
            "num_sat_features": 0,
            "offset_x": 0.0,
            "offset_y": 0.0,
            "success": False
        }

        # 1. 裁剪卫星图像
        crop_satellite, (crop_offset_x, crop_offset_y) = self.crop_satellite_region(
            satellite_img, coarse_x, coarse_y, self.config.CROP_SIZE
        )

        # 2. 图像尺寸匹配：调整卫星裁剪窗口到与UAV相同尺寸
        uav_h, uav_w = uav_img.shape[:2]
        crop_h, crop_w = crop_satellite.shape[:2]

        if self.config.MATCH_IMAGE_SIZE:
            # 将卫星裁剪窗口resize到与UAV图像相同尺寸
            if (crop_h != uav_h) or (crop_w != uav_w):
                crop_satellite_resized = cv2.resize(crop_satellite, (uav_w, uav_h))
                # 记录缩放比例，用于后续坐标转换
                scale_x = crop_h / uav_h
                scale_y = crop_w / uav_w
            else:
                crop_satellite_resized = crop_satellite
                scale_x = scale_y = 1.0
        else:
            crop_satellite_resized = crop_satellite
            scale_x = scale_y = 1.0

        # 3. 图像预处理（CLAHE）
        if self.config.USE_CLAHE:
            uav_img_processed = self.preprocess_image(uav_img)
            crop_satellite_processed = self.preprocess_image(crop_satellite_resized)
        else:
            uav_img_processed = uav_img
            crop_satellite_processed = crop_satellite_resized

        # 4. 提取特征
        kpts_uav, desc_uav = self.extract_features(uav_img_processed)
        kpts_sat, desc_sat = self.extract_features(crop_satellite_processed)

        info["num_uav_features"] = len(kpts_uav)
        info["num_sat_features"] = len(kpts_sat)

        if len(kpts_uav) == 0 or len(kpts_sat) == 0:
            if self.config.VERBOSE:
                print("[Refiner] Feature extraction failed, using coarse localization")
            return coarse_x, coarse_y, info

        # 5. 匹配特征
        if self.use_lightglue:
            matches = self.match_features_lightglue(
                kpts_uav, desc_uav, kpts_sat, desc_sat
            )
        else:
            matches = self.match_features_opencv(desc_uav, desc_sat)

        info["num_matches"] = len(matches)

        # 6. 检查匹配点数量
        if len(matches) < self.config.MIN_MATCH_COUNT:
            if self.config.VERBOSE:
                print(f"[Refiner] Insufficient matches ({len(matches)} < {self.config.MIN_MATCH_COUNT}), "
                      f"using coarse localization")
            return coarse_x, coarse_y, info

        # 7. 计算偏移量（在resize后的图像坐标系中）
        offset_x, offset_y = self.compute_offset(kpts_uav, kpts_sat, matches)

        # 8. 如果进行了图像resize，需要将offset缩放回原始尺寸
        if self.config.MATCH_IMAGE_SIZE:
            offset_x = offset_x * scale_x
            offset_y = offset_y * scale_y

        info["offset_x"] = float(offset_x)
        info["offset_y"] = float(offset_y)
        info["success"] = True

        # 9. 计算精细化坐标
        # 注意：offset是在裁剪图像中计算的，需要转换回原图坐标
        # UAV图像中心对应卫星图中的位置
        uav_h, uav_w = uav_img.shape[:2]
        uav_center_in_crop_x = uav_h / 2 + offset_x
        uav_center_in_crop_y = uav_w / 2 + offset_y

        # 转换回原图坐标
        refined_x = int(crop_offset_x + uav_center_in_crop_x)
        refined_y = int(crop_offset_y + uav_center_in_crop_y)

        # 确保坐标在有效范围内
        refined_x = np.clip(refined_x, 0, satellite_img.shape[0] - 1)
        refined_y = np.clip(refined_y, 0, satellite_img.shape[1] - 1)

        if self.config.VERBOSE:
            print(f"[Refiner] Matched {len(matches)} features, "
                  f"offset=({offset_x:.2f}, {offset_y:.2f}), "
                  f"refined=({refined_x}, {refined_y})")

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
        # 裁剪卫星图像
        crop_satellite, (crop_offset_x, crop_offset_y) = self.crop_satellite_region(
            satellite_img, coarse_x, coarse_y, self.config.CROP_SIZE
        )

        # 重新提取特征和匹配（用于可视化）
        kpts_uav, desc_uav = self.extract_features(uav_img)
        kpts_sat, desc_sat = self.extract_features(crop_satellite)

        if len(kpts_uav) == 0 or len(kpts_sat) == 0:
            return np.hstack([uav_img, crop_satellite])

        if self.use_lightglue:
            matches = self.match_features_lightglue(
                kpts_uav, desc_uav, kpts_sat, desc_sat
            )
        else:
            matches = self.match_features_opencv(desc_uav, desc_sat)

        # 转换为cv2.DMatch格式用于绘制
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
        text = f"Matches: {len(matches)} | Offset: ({info['offset_x']:.1f}, {info['offset_y']:.1f})"
        cv2.putText(vis_img, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return vis_img
