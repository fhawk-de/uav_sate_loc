"""
检测LightGlue功能是否正常
"""
import sys
import os

# 添加LightGlue路径（在上一级目录）
LIGHTGLUE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "LightGlue"
)
print(f"LightGlue 路径: {LIGHTGLUE_PATH}")
print(f"路径是否存在: {os.path.exists(LIGHTGLUE_PATH)}")
print()

if LIGHTGLUE_PATH not in sys.path:
    sys.path.insert(0, LIGHTGLUE_PATH)

print("=" * 60)
print("检测 LightGlue 功能状态")
print("=" * 60)

# 1. 检查LightGlue模块是否可导入
print("\n1. 检查 LightGlue 模块导入...")
try:
    from lightglue import LightGlue, SuperPoint, DISK, SIFT, ALIKED
    from lightglue.utils import load_image, rbd
    print("   ✓ LightGlue 模块导入成功")
    LIGHTGLUE_AVAILABLE = True
except ImportError as e:
    print(f"   ✗ LightGlue 模块导入失败: {e}")
    LIGHTGLUE_AVAILABLE = False

if not LIGHTGLUE_AVAILABLE:
    print("\n" + "=" * 60)
    print("LightGlue 不可用，需要安装或检查路径")
    print("=" * 60)
    sys.exit(1)

# 2. 检查torch
print("\n2. 检查 PyTorch...")
try:
    import torch
    print(f"   ✓ PyTorch 版本: {torch.__version__}")
    print(f"   CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA 版本: {torch.version.cuda}")
        print(f"   GPU 设备: {torch.cuda.get_device_name(0)}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   使用设备: {device}")
except Exception as e:
    print(f"   ✗ PyTorch 检查失败: {e}")
    sys.exit(1)

# 3. 测试SuperPoint特征提取器
print("\n3. 测试 SuperPoint 特征提取器...")
try:
    import numpy as np
    import cv2

    # 创建测试图像（带有明显特征）
    test_img = np.zeros((256, 256), dtype=np.uint8)
    cv2.rectangle(test_img, (50, 50), (200, 200), 255, 2)
    cv2.circle(test_img, (128, 128), 50, 255, 2)
    cv2.line(test_img, (50, 128), (200, 128), 255, 2)
    cv2.line(test_img, (128, 50), (128, 200), 255, 2)

    # 初始化SuperPoint
    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    print("   ✓ SuperPoint 初始化成功")

    # 转换图像为tensor
    image_tensor = torch.from_numpy(test_img).float().to(device) / 255.0
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    # 提取特征
    with torch.no_grad():
        feats = extractor({'image': image_tensor})

    keypoints = feats['keypoints'][0].cpu().numpy()
    descriptors = feats['descriptors'][0].cpu().numpy()

    print(f"   ✓ 提取到 {len(keypoints)} 个关键点")
    print(f"   关键点 shape: {keypoints.shape}")
    print(f"   描述符 shape: {descriptors.shape}")

except Exception as e:
    print(f"   ✗ SuperPoint 测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. 测试LightGlue匹配器
print("\n4. 测试 LightGlue 匹配器...")
try:
    # 初始化匹配器
    matcher = LightGlue(features='superpoint').eval().to(device)
    print("   ✓ LightGlue 匹配器初始化成功")

    # 创建两张相似的测试图像
    img0 = test_img.copy()
    img1 = cv2.rotate(test_img, cv2.ROTATE_90_CLOCKWISE)

    # 提取特征
    img0_tensor = torch.from_numpy(img0).float().to(device) / 255.0
    img0_tensor = img0_tensor.unsqueeze(0).unsqueeze(0)
    img1_tensor = torch.from_numpy(img1).float().to(device) / 255.0
    img1_tensor = img1_tensor.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        feats0 = extractor({'image': img0_tensor})
        feats1 = extractor({'image': img1_tensor})

    # 执行匹配
    with torch.no_grad():
        matches_dict = matcher({'image0': feats0, 'image1': feats1})

    matches01 = matches_dict['matches0'][0].cpu().numpy()
    valid = matches01 > -1
    num_matches = np.sum(valid)

    print(f"   ✓ 匹配成功，找到 {num_matches} 个匹配对")

except Exception as e:
    print(f"   ✗ LightGlue 匹配测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 5. 测试DISK特征提取器
print("\n5. 测试 DISK 特征提取器...")
try:
    disk_extractor = DISK(max_num_keypoints=2048).eval().to(device)
    print("   ✓ DISK 初始化成功")

    with torch.no_grad():
        feats = disk_extractor({'image': image_tensor})

    keypoints = feats['keypoints'][0].cpu().numpy()
    descriptors = feats['descriptors'][0].cpu().numpy()

    print(f"   ✓ DISK 提取到 {len(keypoints)} 个关键点")

except Exception as e:
    print(f"   ⚠ DISK 测试失败（可选）: {e}")

# 6. 测试ALIKED特征提取器
print("\n6. 测试 ALIKED 特征提取器...")
try:
    aliked_extractor = ALIKED(max_num_keypoints=2048).eval().to(device)
    print("   ✓ ALIKED 初始化成功")

    with torch.no_grad():
        feats = aliked_extractor({'image': image_tensor})

    keypoints = feats['keypoints'][0].cpu().numpy()
    descriptors = feats['descriptors'][0].cpu().numpy()

    print(f"   ✓ ALIKED 提取到 {len(keypoints)} 个关键点")

except Exception as e:
    print(f"   ⚠ ALIKED 测试失败（可选）: {e}")

print("\n" + "=" * 60)
print("LightGlue 功能检测完成 - 所有核心功能正常!")
print("=" * 60)
print("\n推荐使用:")
print("  - SuperPoint + LightGlue (速度快，效果好)")
print("  - DISK + LightGlue (备选)")
print("  - ALIKED + LightGlue (备选)")
