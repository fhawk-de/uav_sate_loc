"""
精细化方法对比测试脚本
Compare Homography-based vs Offset-based Refinement Methods

功能：
1. 同时测试两种精细化方法
2. 生成性能对比报告
3. 可视化对比结果
"""

import sys
import os
import argparse
import json
import subprocess
from pathlib import Path

DRL_ROOT = os.path.dirname(os.path.dirname(__file__))
if DRL_ROOT not in sys.path:
    sys.path.insert(0, DRL_ROOT)


def run_test(refine_method, preset, save_nums, config_path, checkpoint_path):
    """
    运行单个测试

    Args:
        refine_method: 精细化方法 ("homography" or "offset")
        preset: 预设配置
        save_nums: 测试图像数量
        config_path: DRL配置文件路径
        checkpoint_path: DRL检查点路径

    Returns:
        result_path: 结果文件路径
    """
    print("\n" + "=" * 80)
    print(f"Running test with method: {refine_method}, preset: {preset}")
    print("=" * 80)

    # 创建输出目录
    output_dir = f"output/comparison/{refine_method}_{preset}"
    os.makedirs(output_dir, exist_ok=True)

    # 运行cascade_test.py
    cmd = [
        "python", "cascade_test.py",
        "--config", config_path,
        "--checkpoint", checkpoint_path,
        "--preset", preset,
        "--refine_method", refine_method,
        "--save_nums", str(save_nums)
    ]

    print(f"Command: {' '.join(cmd)}")

    # 修改OUTPUT_DIR环境变量
    env = os.environ.copy()

    try:
        result = subprocess.run(
            cmd,
            cwd=os.path.join(DRL_ROOT, "CascadeLocalization"),
            env=env,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print(f"Error running test: {result.stderr}")
            return None

        print(result.stdout)

        # 查找结果文件
        result_file = "output/cascade_localization/cascade_results.txt"
        if os.path.exists(os.path.join(DRL_ROOT, "CascadeLocalization", result_file)):
            # 复制到比较目录
            import shutil
            src = os.path.join(DRL_ROOT, "CascadeLocalization", result_file)
            dst = os.path.join(DRL_ROOT, "CascadeLocalization", output_dir, "results.txt")
            shutil.copy(src, dst)
            return dst

    except Exception as e:
        print(f"Exception running test: {e}")
        return None

    return None


def parse_results(result_path):
    """
    解析结果文件

    Args:
        result_path: 结果文件路径

    Returns:
        metrics: 性能指标字典
    """
    if not os.path.exists(result_path):
        return None

    metrics = {
        "total_samples": 0,
        "refined_count": 0,
        "avg_matches": 0,
        "coarse_rds": 0,
        "refined_rds": 0,
        "coarse_distance": 0,
        "refined_distance": 0,
    }

    with open(result_path, 'r', encoding='utf-8') as f:
        content = f.read()

        # 简单的文本解析（可以改进为更鲁棒的方式）
        import re

        # 提取总样本数
        match = re.search(r'总样本数:\s*(\d+)', content)
        if match:
            metrics["total_samples"] = int(match.group(1))

        # 提取精细化样本数
        match = re.search(r'精细化样本数:\s*(\d+)', content)
        if match:
            metrics["refined_count"] = int(match.group(1))

        # 提取平均匹配点数
        match = re.search(r'平均匹配点数:\s*([\d.]+)', content)
        if match:
            metrics["avg_matches"] = float(match.group(1))

        # 提取RDS分数
        match = re.search(r'粗定位\(DRL\):\s*([\d.]+)', content)
        if match:
            metrics["coarse_rds"] = float(match.group(1))

        match = re.search(r'精细化\(DRL\+LightGlue\):\s*([\d.]+)', content)
        if match:
            metrics["refined_rds"] = float(match.group(1))

        # 提取平均距离
        match = re.search(r'粗定位\(DRL\):\s*([\d.]+)米', content)
        if match:
            metrics["coarse_distance"] = float(match.group(1))

        match = re.search(r'精细化\(DRL\+LightGlue\):\s*([\d.]+)米', content)
        if match:
            metrics["refined_distance"] = float(match.group(1))

    return metrics


def generate_comparison_report(results, output_path):
    """
    生成对比报告

    Args:
        results: 结果字典 {method_name: metrics}
        output_path: 输出文件路径
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("精细化方法对比报告\n")
        f.write("Refinement Methods Comparison Report\n")
        f.write("=" * 100 + "\n\n")

        # 方法说明
        f.write("测试方法:\n")
        f.write("  1. Homography方法 (方案A): 基于单应性矩阵的精确几何变换\n")
        f.write("  2. Offset方法: 基于匹配点偏移量中位数的简单方法\n\n")

        f.write("-" * 100 + "\n")
        f.write("性能对比:\n")
        f.write("-" * 100 + "\n\n")

        # 创建对比表格
        f.write(f"{'指标':<25} {'Homography':<20} {'Offset':<20} {'差异':<15}\n")
        f.write("-" * 100 + "\n")

        if "homography" in results and "offset" in results:
            h_metrics = results["homography"]
            o_metrics = results["offset"]

            # 总样本数
            f.write(f"{'总样本数':<25} {h_metrics['total_samples']:<20} "
                   f"{o_metrics['total_samples']:<20} {'-':<15}\n")

            # 精细化成功率
            h_success_rate = h_metrics['refined_count'] / h_metrics['total_samples'] * 100 if h_metrics['total_samples'] > 0 else 0
            o_success_rate = o_metrics['refined_count'] / o_metrics['total_samples'] * 100 if o_metrics['total_samples'] > 0 else 0
            diff = h_success_rate - o_success_rate
            f.write(f"{'精细化成功率(%)':<25} {h_success_rate:<20.2f} "
                   f"{o_success_rate:<20.2f} {diff:+.2f}\n")

            # 平均匹配点数
            diff = h_metrics['avg_matches'] - o_metrics['avg_matches']
            f.write(f"{'平均匹配点数':<25} {h_metrics['avg_matches']:<20.1f} "
                   f"{o_metrics['avg_matches']:<20.1f} {diff:+.1f}\n")

            # RDS分数提升
            h_rds_gain = h_metrics['refined_rds'] - h_metrics['coarse_rds']
            o_rds_gain = o_metrics['refined_rds'] - o_metrics['coarse_rds']
            diff = h_rds_gain - o_rds_gain
            f.write(f"{'RDS分数提升':<25} {h_rds_gain:<20.4f} "
                   f"{o_rds_gain:<20.4f} {diff:+.4f}\n")

            # 距离误差减少
            h_dist_reduction = h_metrics['coarse_distance'] - h_metrics['refined_distance']
            o_dist_reduction = o_metrics['coarse_distance'] - o_metrics['refined_distance']
            diff = h_dist_reduction - o_dist_reduction
            f.write(f"{'距离误差减少(米)':<25} {h_dist_reduction:<20.2f} "
                   f"{o_dist_reduction:<20.2f} {diff:+.2f}\n")

            # 精细化后的绝对误差
            diff = h_metrics['refined_distance'] - o_metrics['refined_distance']
            f.write(f"{'精细化后距离误差(米)':<25} {h_metrics['refined_distance']:<20.2f} "
                   f"{o_metrics['refined_distance']:<20.2f} {diff:+.2f}\n")

            f.write("\n" + "=" * 100 + "\n")
            f.write("结论:\n")
            f.write("=" * 100 + "\n\n")

            if h_dist_reduction > o_dist_reduction:
                f.write("✓ Homography方法表现更好\n")
                f.write(f"  - 距离误差减少多 {h_dist_reduction - o_dist_reduction:.2f} 米\n")
                f.write(f"  - RDS分数提升多 {h_rds_gain - o_rds_gain:.4f}\n")
            else:
                f.write("✓ Offset方法表现更好\n")
                f.write(f"  - 距离误差减少多 {o_dist_reduction - h_dist_reduction:.2f} 米\n")
                f.write(f"  - RDS分数提升多 {o_rds_gain - h_rds_gain:.4f}\n")

            f.write("\n推荐:\n")
            if h_metrics['refined_distance'] < o_metrics['refined_distance']:
                f.write("  推荐使用 Homography 方法（精度更高）\n")
            else:
                f.write("  推荐使用 Offset 方法（精度更高）\n")

        f.write("\n" + "=" * 100 + "\n")

    print(f"\n对比报告已保存至: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare Refinement Methods')
    parser.add_argument('--config',
                       default='/Users/demea13/Desktop/工作/跨视角定位/DRL/my_config/config/MixCvT13_FPN128_outstride1nearest_CE_Balance_cr31.py',
                       type=str, help='DRL config file path')
    parser.add_argument('--checkpoint',
                       default="/Users/demea13/Desktop/工作/跨视角定位/DRL/my_config/pretrain/net_best.pth",
                       type=str, help='DRL checkpoint path')
    parser.add_argument('--preset', type=str, default='balanced',
                       choices=['fast', 'balanced', 'accurate', 'aggressive'],
                       help='Configuration preset')
    parser.add_argument('--save_nums', default=10, type=int,
                       help='Number of images to process')

    args = parser.parse_args()

    print("=" * 80)
    print("精细化方法对比测试")
    print("Refinement Methods Comparison")
    print("=" * 80)
    print(f"Preset: {args.preset}")
    print(f"Test samples: {args.save_nums}")
    print("=" * 80)

    results = {}

    # 测试Homography方法
    print("\n[1/2] 测试 Homography 方法...")
    h_result_path = run_test("homography", args.preset, args.save_nums,
                             args.config, args.checkpoint)
    if h_result_path:
        results["homography"] = parse_results(h_result_path)
        print(f"✓ Homography方法测试完成")
    else:
        print(f"✗ Homography方法测试失败")

    # 测试Offset方法
    print("\n[2/2] 测试 Offset 方法...")
    o_result_path = run_test("offset", args.preset, args.save_nums,
                             args.config, args.checkpoint)
    if o_result_path:
        results["offset"] = parse_results(o_result_path)
        print(f"✓ Offset方法测试完成")
    else:
        print(f"✗ Offset方法测试失败")

    # 生成对比报告
    if len(results) == 2:
        comparison_dir = "output/comparison"
        os.makedirs(comparison_dir, exist_ok=True)
        report_path = os.path.join(comparison_dir, f"comparison_report_{args.preset}.txt")
        generate_comparison_report(results, report_path)

        print("\n" + "=" * 80)
        print("测试完成！")
        print("=" * 80)
        print(f"对比报告: {report_path}")
        print("=" * 80)
    else:
        print("\n测试未完全成功，无法生成对比报告")


if __name__ == '__main__':
    main()
