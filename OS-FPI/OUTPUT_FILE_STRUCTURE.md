# OS-FPI 测试输出文件结构说明

## 输出文件概览

`model_test_server.py` 脚本在测试过程中会生成以下输出文件：

1. **`out.json`** - 原始定位方法的评估结果
2. **`out_xy.json`** - 使用xy偏移修正后的评估结果
3. **`{checkpoint}.txt`** - 最终分数和运行时间统计

---

## 1. JSON评估结果文件结构

### 1.1 文件格式

两个JSON文件（`out.json` 和 `out_xy.json`）使用相同的结构，都是**二维数组**。

### 1.2 数据结构

```python
[
  [地图尺寸700的统计],   # 索引0
  [地图尺寸800的统计],   # 索引1
  [地图尺寸900的统计],   # 索引2
  ...
  [地图尺寸1800的统计]   # 索引11
]
```

### 1.3 维度说明

- **外层维度**: 12个元素，对应12种地图尺寸
  ```python
  map_all = [700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800]
  ```
  - 索引0 → 地图尺寸700m
  - 索引1 → 地图尺寸800m
  - ...
  - 索引11 → 地图尺寸1800m

- **内层维度**: 22个元素
  ```python
  save_metre_rnage = [3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
  ```
  - 索引0-20: 对应21个距离阈值（单位：米）
    - 索引0 → 3米以内
    - 索引1 → 5米以内
    - 索引2 → 10米以内
    - ...
    - 索引20 → 100米以内
  - 索引21: **总测试样本数**

### 1.4 数据含义

每个内层数组存储的是**累积计数**：

```json
[
  572,    // 索引0: 误差≤3m的样本数
  1066,   // 索引1: 误差≤5m的样本数（累积，包含≤3m）
  1739,   // 索引2: 误差≤10m的样本数（累积，包含≤5m）
  ...
  2195,   // 索引20: 误差≤100m的样本数（累积，包含≤95m）
  2331    // 索引21: 总测试样本数
]
```

**注意**: 由于是累积计数，后面的数字总是大于等于前面的数字。

### 1.5 实际示例

以 `out.json` 的第一个子数组为例：

```json
[572, 1066, 1739, 1898, 1959, 1984, 1997, 2009, 2026, 2040, 2064, 2083, 2104, 2120, 2128, 2141, 2162, 2166, 2177, 2187, 2195, 2331]
```

解读：
- **2331**: 该地图尺寸的总测试样本数
- **2195**: 误差≤100m的样本数
- **2187**: 误差≤95m的样本数
- **2177**: 误差≤90m的样本数
- ...
- **572**: 误差≤3m的样本数

### 1.6 精度计算

从这些数据可以计算不同精度指标：

```python
# 3米精度率
precision_3m = count[0] / total  # 572 / 2331 = 24.5%

# 5米精度率
precision_5m = count[1] / total  # 1066 / 2331 = 45.7%

# 10米精度率
precision_10m = count[2] / total  # 1739 / 2331 = 74.6%

# ... 以此类推
```

### 1.7 两个JSON文件的区别

- **`out.json`**: 
  - 使用原始分类热力图的峰值位置进行定位
  - 对应代码中 `bias=False` 的情况
  - 文件更新：每次有测试样本时都更新（第155行）

- **`out_xy.json`**: 
  - 使用定位分支的xy偏移进行精确修正
  - 对应代码中 `bias=True` 的情况
  - 文件更新：仅当模型输出 `loc_bias` 时更新（第189行）

---

## 2. 最终分数文件结构

### 2.1 文件名

```
{checkpoint_name}.txt
```

例如：如果 `opt.checkpoint = "net_040.pth"`，则生成文件 `net_040.pth.txt`

### 2.2 文件内容

```text
the final score is 0.7543643688007521
time consume is 9696.132102012634
```

### 2.3 内容说明

- **第一行**: `the final score is {score}`
  - `score`: 最终评估分数（0-1之间的浮点数）
  - 计算方法：所有测试样本的平均 `evaluate()` 结果
  - `evaluate()` 函数使用指数衰减公式：
    ```python
    distance = sqrt((x_rate² + y_rate²) / 2)
    score = exp(-k * distance)  # k=10
    ```

- **第二行**: `time consume is {time}`
  - `time`: 总测试时间（单位：秒）
  - 包括模型推理、后处理、评估等所有环节的时间

### 2.4 保存时机

在测试循环完成后一次性写入（第293-295行），每个checkpoint对应一个文件。

---

## 3. 文件更新机制

### 3.1 JSON文件更新

```python
# 每次评估一个样本后立即更新
for uav, satellite, X, Y, uav_path, sa_path in dataloader:
    # ... 模型推理 ...
    evaluate_distance(S_X, S_Y, opt, sa_path, bias=False)
    # ↑ 在函数内部更新 save_metre_original 并写入 out.json
    
    if loc_bias is not None:
        evaluate_distance(pred_XY_b[0], pred_XY_b[1], opt, sa_path, bias=True)
        # ↑ 在函数内部更新 save_metre_xy 并写入 out_xy.json
```

**特点**: 
- 实时更新，即使程序中断也能保留已测试的结果
- 每次写入都会覆盖整个文件

### 3.2 TXT文件更新

```python
# 测试循环结束后一次性写入
score = total_score / len(dataloader)
with open(opt.checkpoint + ".txt", "w") as F:
    F.write("the final score is {}\n".format(score))
    F.write("time consume is {}".format(time_consume))
```

**特点**: 
- 仅在测试完成后写入一次
- 如果程序中断，该文件可能不存在或内容不完整

---

## 4. 数据解析示例

### 4.1 读取JSON文件

```python
import json

# 读取原始定位结果
with open('out.json', 'r') as f:
    original_results = json.load(f)

# 读取xy修正结果
with open('out_xy.json', 'r') as f:
    xy_results = json.load(f)

# 地图尺寸列表
map_sizes = [700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800]
# 距离阈值列表
distance_thresholds = [3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]

# 解析特定地图尺寸的结果
map_index = 0  # 对应700m地图
map_size = map_sizes[map_index]

counts = original_results[map_index]
total = counts[21]  # 总样本数

# 计算各精度指标
for i, threshold in enumerate(distance_thresholds):
    count = counts[i]
    precision = count / total * 100
    print(f"地图{map_size}m: {threshold}m精度 = {precision:.2f}% ({count}/{total})")
```

### 4.2 计算总体精度

```python
# 计算所有地图尺寸的总体精度
total_samples = sum(result[21] for result in original_results)
total_3m = sum(result[0] for result in original_results)
total_5m = sum(result[1] for result in original_results)
total_10m = sum(result[2] for result in original_results)

overall_3m_precision = total_3m / total_samples * 100
overall_5m_precision = total_5m / total_samples * 100
overall_10m_precision = total_10m / total_samples * 100

print(f"总体3m精度: {overall_3m_precision:.2f}%")
print(f"总体5m精度: {overall_5m_precision:.2f}%")
print(f"总体10m精度: {overall_10m_precision:.2f}%")
```

---

## 5. 数据结构可视化

```
out.json / out_xy.json
│
├─ [0] → [572, 1066, ..., 2195, 2331]  ← 地图700m的统计
│         │    │             │     │
│         │    │             │     └─ 总样本数
│         │    │             └─ 误差≤100m
│         │    └─ 误差≤5m
│         └─ 误差≤3m
│
├─ [1] → [607, 1147, ..., 2178, 2331]  ← 地图800m的统计
│
├─ [2] → [639, 1207, ..., 2183, 2331]  ← 地图900m的统计
│
...
│
└─ [11] → [254, 578, ..., 2065, 2331]  ← 地图1800m的统计
```

---

## 6. 文件位置

所有输出文件保存在**运行脚本时的当前工作目录**：

- 如果从项目根目录运行：`/Users/demea13/Desktop/工作/跨视角定位/OS-FPI/`
- 如果从tool目录运行：`/Users/demea13/Desktop/工作/跨视角定位/OS-FPI/tool/`

**注意**: 文件使用相对路径保存，所以实际位置取决于脚本的启动目录。

---

## 7. 使用建议

1. **查看实时进度**: 
   - 可以通过查看 `out.json` 了解测试进度
   - 检查最后一个子数组的第21个元素（总数）可知道已测试的样本数

2. **分析精度**:
   - 对比 `out.json` 和 `out_xy.json` 可以看到xy偏移修正的效果
   - xy修正通常能提升精度，特别是在小误差范围内

3. **性能评估**:
   - 查看 `{checkpoint}.txt` 了解整体性能和运行时间
   - 对比不同checkpoint的分数文件可以评估模型改进

4. **数据备份**:
   - JSON文件会实时覆盖，建议定期备份
   - 如果测试中断，已测试的数据仍然保留在JSON文件中

