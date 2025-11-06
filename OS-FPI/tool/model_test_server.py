"""
-*- coding: utf-8 -*-

@作者(Author) : Chen Jiahao
@时间(Time) : 2023/3/15 10:08
@File : model_test_server.py
"""
# -*- coding: utf-8 -*-

from __future__ import print_function, division

import json
import time
import os
from torch.nn.functional import sigmoid
import yaml
import warnings
from models.model import make_model
from tqdm import tqdm
import numpy as np
import torch
import argparse
import cv2
from datasets.SiamUAV import SiamUAV_test
from tool.JWD_M import Distance

warnings.filterwarnings("ignore")

map_all = [700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800]
save_metre_rnage = [3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
save_metre_original = (np.array([0] * (len(save_metre_rnage) + 1) * len(map_all)).reshape(len(map_all),
                                                                                len(save_metre_rnage) + 1)).tolist()
save_metre_xy = (np.array([0] * (len(save_metre_rnage) + 1) * len(map_all)).reshape(len(map_all),
                                                                                len(save_metre_rnage) + 1)).tolist()
d_m_all=0
save_metre_original_all = save_metre_original[0].copy()
save_metre_xy_all = save_metre_xy[0].copy()
def get_opt():
    parser = argparse.ArgumentParser(description='Training')
    parser.add_argument('--test_data_dir', default='/Users/demea13/Desktop/工作/跨视角定位/datasets/map2019',
                        type=str, help='training dir path')
    parser.add_argument('--num_worker', default=2, type=int, help='')
    parser.add_argument('--checkpoint', default="net_040.pth", type=str, help='')
    parser.add_argument('--k', default=10, type=int, help='')
    parser.add_argument('--cuda', default=-1, type=int, help='cuda device id, use -1 for CPU')
    opt = parser.parse_args()
    config_path = 'opts.yaml'
    with open(config_path, 'r') as stream:
        config = yaml.load(stream, Loader=yaml.FullLoader)
    opt.UAVhw = config["UAVhw"]
    opt.Satellitehw = config["Satellitehw"]
    opt.share = config["share"]
    opt.backbone = config["backbone"]
    opt.padding = config["padding"]
    opt.centerR = config["centerR"]
    opt.neck = config["neck"]
    return opt


def create_hanning_mask(center_R):
    hann_window = np.outer(  # np.outer 如果a，b是高维数组，函数会自动将其flatten成1维 ，用来求外积
        np.hanning(center_R + 2),
        np.hanning(center_R + 2))
    hann_window /= hann_window.sum()
    return hann_window[1:-1, 1:-1]


def create_model(opt):
    # 检测CUDA是否可用，如果不可用或opt.cuda < 0则使用CPU
    if torch.cuda.is_available() and opt.cuda >= 0:
        device = torch.device(f'cuda:{opt.cuda}')
        torch.cuda.set_device(opt.cuda)
    else:
        device = torch.device('cpu')
        print(f"Using CPU device (CUDA not available or opt.cuda={opt.cuda})")
    
    model = make_model(opt)
    state_dict = torch.load(opt.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model, device


def create_dataset(opt):
    dataset_test = SiamUAV_test(opt.test_data_dir, opt, mode="merge_test_700-1800_cr0.95_stride100")
    dataloaders = torch.utils.data.DataLoader(dataset_test,
                                              batch_size=1,
                                              shuffle=False,
                                              num_workers=opt.num_worker,
                                              pin_memory=True)
    return dataloaders


def evaluate(opt, pred_XY, label_XY):
    pred_X, pred_Y = pred_XY
    label_X, label_Y = label_XY
    x_rate = (pred_X - label_X) / opt.Satellitehw[0]
    y_rate = (pred_Y - label_Y) / opt.Satellitehw[1]
    distance = np.sqrt((np.square(x_rate) + np.square(y_rate)) / 2)  # take the distance to the 0-1
    result = np.exp(-1 * opt.k * distance)
    return result


def evaluate_distance(X, Y, opt, sa_path,bias=False):
    global map_all
    global save_metre_original
    global save_metre_xy
    global save_metre_rnage
    global d_m_all
    #################获取预测的经纬度信息#############################
    get_gps_x = X / opt.Satellitehw[0]
    get_gps_y = Y / opt.Satellitehw[0]
    # 使用跨平台路径处理
    path = os.path.normpath(sa_path[0]).split(os.sep)
    
    # 查找GPS_info.json的位置：在包含"Satellite"的目录的父目录中
    # 规范化路径，统一使用os.path处理
    current_path = os.path.normpath(sa_path[0])
    
    # 向上查找，直到找到包含"Satellite"的目录，然后取其父目录
    parent_dir = os.path.dirname(current_path)
    while parent_dir and parent_dir != os.path.dirname(parent_dir):
        # 检查当前目录名是否包含"Satellite"
        dir_name = os.path.basename(parent_dir)
        if "Satellite" in dir_name:
            # 找到了Satellite目录，取其父目录作为GPS_info.json所在目录
            gps_info_path = os.path.join(os.path.dirname(parent_dir), "GPS_info.json")
            break
        parent_dir = os.path.dirname(parent_dir)
    else:
        # 如果没找到，使用原逻辑：文件所在目录的上两级目录
        gps_info_path = os.path.join(os.path.dirname(os.path.dirname(current_path)), "GPS_info.json")
    
    read_gps = json.load(open(gps_info_path, 'r', encoding="utf-8"))
    tl_E = read_gps["Satellite"][path[-1]]["tl_E"]
    tl_N = read_gps["Satellite"][path[-1]]["tl_N"]
    br_E = read_gps["Satellite"][path[-1]]["br_E"]
    br_N = read_gps["Satellite"][path[-1]]["br_N"]
    map_size = int(read_gps["Satellite"][path[-1]]["map_size"])
    UAV_GPS_E = read_gps["UAV"]["E"]
    UAV_GPS_N = read_gps["UAV"]["N"]
    PRE_GPS_E = tl_E + (br_E - tl_E) * get_gps_y  # 经度
    PRE_GPS_N = tl_N - (tl_N - br_N) * get_gps_x  # 纬度
    #################获取预测的经纬度信息#############################
    d_m = Distance(UAV_GPS_N, UAV_GPS_E, PRE_GPS_N, PRE_GPS_E)
    map_index = map_all.index(map_size)
    if bias==False:
        save_metre_original[map_index][21] = save_metre_original[map_index][21] + 1
        save_metre_original_all[21] = save_metre_original_all[21] + 1
        for i in range(len(save_metre_rnage)):
            if d_m <= save_metre_rnage[i]:
                save_metre_original_all[i] = save_metre_original_all[i] + 1
                save_metre_original[map_index][i] = save_metre_original[map_index][i] + 1
        json.dump(save_metre_original, open("out.json", "w"), indent=2)
        d_m_all = d_m_all + 1
        if d_m_all % 1000 == 0:
            print('3m:{}  5m:{}  10m:{}  20m:{}  30m:{}  40m:{}  50m:{}'.format(
                save_metre_original_all[0] / save_metre_original_all[21],
                save_metre_original_all[1] / save_metre_original_all[21],
                save_metre_original_all[2] / save_metre_original_all[21],
                save_metre_original_all[4] / save_metre_original_all[21],
                save_metre_original_all[6] / save_metre_original_all[21],
                save_metre_original_all[8] / save_metre_original_all[21],
                save_metre_original_all[10] / save_metre_original_all[21]))
            for i in range(len(map_all)):
                print('{}:3m:{}   5m:{}  10m:{}  20m:{}   30m:{}  40m:{}  50m:{}  '.format(map_all[i],
                                                                                           save_metre_original[i][0] / save_metre_original[i][
                                                                                               21],
                                                                                           save_metre_original[i][1] / save_metre_original[i][
                                                                                               21],
                                                                                           save_metre_original[i][2] / save_metre_original[i][
                                                                                               21],
                                                                                           save_metre_original[i][4] / save_metre_original[i][
                                                                                               21],
                                                                                           save_metre_original[i][6] / save_metre_original[i][
                                                                                               21],
                                                                                           save_metre_original[i][8] / save_metre_original[i][
                                                                                               21],
                                                                                           save_metre_original[i][10] /
                                                                                           save_metre_original[i][21]))
    else:
        save_metre_xy[map_index][21] = save_metre_xy[map_index][21] + 1
        save_metre_xy_all[21] = save_metre_xy_all[21] + 1
        for i in range(len(save_metre_rnage)):
            if d_m <= save_metre_rnage[i]:
                save_metre_xy_all[i] = save_metre_xy_all[i] + 1
                save_metre_xy[map_index][i] = save_metre_xy[map_index][i] + 1
        json.dump(save_metre_xy, open("out_xy.json", "w"), indent=2)
        if d_m_all % 1000 == 0:
            print('3m:{}  5m:{}  10m:{}  20m:{}  30m:{}  40m:{}  50m:{}'.format(
                save_metre_xy_all[0] / save_metre_xy_all[21],
                save_metre_xy_all[1] / save_metre_xy_all[21],
                save_metre_xy_all[2] / save_metre_xy_all[21],
                save_metre_xy_all[4] / save_metre_xy_all[21],
                save_metre_xy_all[6] / save_metre_xy_all[21],
                save_metre_xy_all[8] / save_metre_xy_all[21],
                save_metre_xy_all[10] / save_metre_xy_all[21]))
            for i in range(len(map_all)):
                print('{}:3m:{}   5m:{}  10m:{}  20m:{}   30m:{}  40m:{}  50m:{}  '.format(map_all[i],
                                                                                           save_metre_xy[i][0] / save_metre_xy[i][
                                                                                               21],
                                                                                           save_metre_xy[i][1] / save_metre_xy[i][
                                                                                               21],
                                                                                           save_metre_xy[i][2] / save_metre_xy[i][
                                                                                               21],
                                                                                           save_metre_xy[i][4] / save_metre_xy[i][
                                                                                               21],
                                                                                           save_metre_xy[i][6] / save_metre_xy[i][
                                                                                               21],
                                                                                           save_metre_xy[i][8] / save_metre_xy[i][
                                                                                               21],
                                                                                           save_metre_xy[i][10] /
                                                                                           save_metre_xy[i][21]))


    return 0


def test(model, dataloader, opt, device):
    total_score = 0.0  # original data test
    total_score_b = 0.0  # add xy model test
    flag_bias = 0
    start_time = time.time()



    for uav, satellite, X, Y, uav_path, sa_path in tqdm(dataloader):
        z = uav.to(device)
        x = satellite.to(device)
        response, loc_bias = model(z, x)
        response = torch.sigmoid(response)
        map = response[0].squeeze().cpu().detach().numpy()

        if opt.centerR != 1:
            kernel = create_hanning_mask(opt.centerR)
            map = cv2.filter2D(map, -1, kernel)

        label_XY = np.array([X.squeeze().detach().numpy(), Y.squeeze().detach().numpy()])

        satellite_map = cv2.resize(map, opt.Satellitehw)
        id = np.argmax(satellite_map)
        S_X = int(id // opt.Satellitehw[0])
        S_Y = int(id % opt.Satellitehw[1])

        pred_XY = np.array([S_X, S_Y])
        single_score = evaluate(opt, pred_XY=pred_XY, label_XY=label_XY)
        total_score += single_score
        #  ################################real_distance_caculate##################################  ##
        evaluate_distance(S_X, S_Y, opt, sa_path,bias=False)  #


        #  ################################real_distance_caculate##################################  ##
        if loc_bias is not None:
            flag_bias = 1
            loc = loc_bias.squeeze().cpu().detach().numpy()
            id_map = np.argmax(map)
            S_X_map = int(id_map // map.shape[-1])
            S_Y_map = int(id_map % map.shape[-1])

            pred_XY_map = np.array([S_X_map, S_Y_map])
            pred_XY_b = (pred_XY_map + loc[:, S_X_map, S_Y_map]) * opt.Satellitehw[0] / loc.shape[-1]  # add bias
            pred_XY_b = np.array(pred_XY_b)
            single_score_b = evaluate(opt, pred_XY=pred_XY_b, label_XY=label_XY)
            total_score_b += single_score_b
            evaluate_distance(pred_XY_b[0], pred_XY_b[1], opt, sa_path,bias=True)  #

    print('3m:{}  5m:{}  10m:{}  20m:{}  30m:{}  40m:{}  50m:{}'.format(
        save_metre_xy_all[0] / save_metre_xy_all[21],
        save_metre_xy_all[1] / save_metre_xy_all[21],
        save_metre_xy_all[2] / save_metre_xy_all[21],
        save_metre_xy_all[4] / save_metre_xy_all[21],
        save_metre_xy_all[6] / save_metre_xy_all[21],
        save_metre_xy_all[8] / save_metre_xy_all[21],
        save_metre_xy_all[10] / save_metre_xy_all[21]))
    print('3m:{}  5m:{}  10m:{}  20m:{}  30m:{}  40m:{}  50m:{}'.format(
        save_metre_original_all[0] / save_metre_original_all[21],
        save_metre_original_all[1] / save_metre_original_all[21],
        save_metre_original_all[2] / save_metre_original_all[21],
        save_metre_original_all[4] / save_metre_original_all[21],
        save_metre_original_all[6] / save_metre_original_all[21],
        save_metre_original_all[8] / save_metre_original_all[21],
        save_metre_original_all[10] / save_metre_original_all[21]))
    time_consume = time.time() - start_time
    print("time consume is {}".format(time_consume))

    score = total_score / len(dataloader)
    print("the final score is {}".format(score))
    if flag_bias:
        score_b = total_score_b / len(dataloader)
        print("the final score_bias is {}".format(score_b))

    # 保存详细的测试结果到txt文件
    with open(opt.checkpoint + ".txt", "w", encoding='utf-8') as F:
        # 写入基本信息
        F.write("=" * 80 + "\n")
        F.write("OS-FPI 测试结果报告\n")
        F.write("=" * 80 + "\n\n")
        
        F.write(f"Checkpoint: {opt.checkpoint}\n")
        F.write(f"Backbone: {opt.backbone}\n")
        F.write(f"Neck: {opt.neck}\n")
        F.write(f"测试样本总数: {len(dataloader)}\n")
        F.write(f"总运行时间: {time_consume:.2f} 秒 ({time_consume/60:.2f} 分钟)\n")
        F.write(f"平均每个样本耗时: {time_consume/len(dataloader):.4f} 秒\n\n")
        
        # 写入最终评估分数
        F.write("-" * 80 + "\n")
        F.write("最终评估分数\n")
        F.write("-" * 80 + "\n")
        F.write(f"原始定位方法 (Original): {score:.6f}\n")
        if flag_bias:
            F.write(f"XY偏移修正方法 (With XY Bias): {score_b:.6f}\n")
            F.write(f"精度提升: {score_b - score:.6f} ({((score_b - score) / score * 100):.2f}%)\n")
        F.write("\n")
        
        # 写入总体精度统计
        F.write("-" * 80 + "\n")
        F.write("总体精度统计 (所有地图尺寸)\n")
        F.write("-" * 80 + "\n")
        
        if save_metre_original_all[21] > 0:
            F.write("\n原始定位方法:\n")
            F.write(f"  总样本数: {save_metre_original_all[21]}\n")
            for i, threshold in enumerate(save_metre_rnage[:11]):  # 显示前11个阈值
                precision = save_metre_original_all[i] / save_metre_original_all[21] * 100
                F.write(f"  ≤{threshold:2d}m精度: {precision:6.2f}% ({save_metre_original_all[i]:5d}/{save_metre_original_all[21]})\n")
        
        if flag_bias and save_metre_xy_all[21] > 0:
            F.write("\nXY偏移修正方法:\n")
            F.write(f"  总样本数: {save_metre_xy_all[21]}\n")
            for i, threshold in enumerate(save_metre_rnage[:11]):  # 显示前11个阈值
                precision = save_metre_xy_all[i] / save_metre_xy_all[21] * 100
                improvement = precision - (save_metre_original_all[i] / save_metre_original_all[21] * 100) if save_metre_original_all[21] > 0 else 0
                F.write(f"  ≤{threshold:2d}m精度: {precision:6.2f}% ({save_metre_xy_all[i]:5d}/{save_metre_xy_all[21]}) ")
                F.write(f"[提升: {improvement:+.2f}%]\n")
        F.write("\n")
        
        # 写入不同地图尺寸的详细统计
        F.write("-" * 80 + "\n")
        F.write("不同地图尺寸的详细精度统计\n")
        F.write("-" * 80 + "\n\n")
        
        for map_idx, map_size in enumerate(map_all):
            F.write(f"地图尺寸: {map_size}m\n")
            if save_metre_original[map_idx][21] > 0:
                total_samples = save_metre_original[map_idx][21]
                F.write(f"  总样本数: {total_samples}\n")
                F.write(f"  原始定位方法精度:\n")
                for i, threshold in enumerate(save_metre_rnage[:7]):  # 显示前7个阈值
                    count = save_metre_original[map_idx][i]
                    precision = count / total_samples * 100 if total_samples > 0 else 0
                    F.write(f"    ≤{threshold:2d}m: {precision:6.2f}% ({count:5d}/{total_samples})\n")
                
                if flag_bias and save_metre_xy[map_idx][21] > 0:
                    F.write(f"  XY偏移修正方法精度:\n")
                    for i, threshold in enumerate(save_metre_rnage[:7]):  # 显示前7个阈值
                        count_xy = save_metre_xy[map_idx][i]
                        precision_xy = count_xy / save_metre_xy[map_idx][21] * 100 if save_metre_xy[map_idx][21] > 0 else 0
                        improvement = precision_xy - precision
                        F.write(f"    ≤{threshold:2d}m: {precision_xy:6.2f}% ({count_xy:5d}/{save_metre_xy[map_idx][21]}) ")
                        F.write(f"[提升: {improvement:+.2f}%]\n")
            F.write("\n")
        
        # 写入关键精度指标总结
        F.write("-" * 80 + "\n")
        F.write("关键精度指标总结\n")
        F.write("-" * 80 + "\n")
        
        if save_metre_original_all[21] > 0:
            F.write("\n原始定位方法:\n")
            key_thresholds = [0, 1, 2, 4, 6, 8, 10]  # 3m, 5m, 10m, 20m, 30m, 40m, 50m
            key_labels = ["3m", "5m", "10m", "20m", "30m", "40m", "50m"]
            for idx, label in zip(key_thresholds, key_labels):
                precision = save_metre_original_all[idx] / save_metre_original_all[21] * 100
                F.write(f"  {label:>4s}精度: {precision:6.2f}%  ")
            F.write("\n")
        
        if flag_bias and save_metre_xy_all[21] > 0:
            F.write("\nXY偏移修正方法:\n")
            for idx, label in zip(key_thresholds, key_labels):
                precision = save_metre_xy_all[idx] / save_metre_xy_all[21] * 100
                F.write(f"  {label:>4s}精度: {precision:6.2f}%  ")
            F.write("\n")
        
        F.write("\n" + "=" * 80 + "\n")
        F.write(f"报告生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        F.write("=" * 80 + "\n")


def main():
    opt = get_opt()
    model, device = create_model(opt)
    dataloader = create_dataset(opt)
    test(model, dataloader, opt, device)


if __name__ == '__main__':
    main()
