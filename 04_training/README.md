# 04_training - 模型训练模块

## 功能概述
使用优化后的超参数训练 GNN 模型，支持随机划分和均匀划分数据集，自动保存训练结果和可视化图表。

## 核心功能

### 1. 主训练脚本 (`gnn_for_TRAIN.py`)

#### 数据集划分
- **随机划分** (`split_dataset_of_random`)
  - 按比例随机分割训练集和测试集
  - 使用固定种子确保可复现

- **均匀划分** (`split_dataset_of_uniform`)
  - 按目标值范围分层抽样
  - 将数据分成 10 个区间，每个区间等量采样
  - 保证训练集覆盖完整数据分布

#### 训练流程
- **超参数加载** (`load_best_hyperparameters`)
  - 自动查找最新的超参数文件
  - 优先级：`best_hyperparameters.json` > `current_best_params.json` > `hyperparameter_history.json`

- **批量大小自适应** (`set_batch_size`)
  - GPU：根据显存自动调整（每 1GB 分配 32 batch size）
  - CPU：使用 8192 大批量提高效率

- **训练循环**
  - 支持学习率衰减（ReduceLROnPlateau）
  - 自动保存最佳模型和最终模型
  - 实时更新损失曲线和预测图

#### 结果保存
- **模型文件**
  - `best_model.pth`: 验证损失最低的模型
  - `final_model.pth`: 最后一轮的模型
  - `best_params.json` / `final_params.json`: 模型配置

- **可视化图表**
  - 损失曲线：`loss_subplot_{epoch}.png`
  - 预测对比：`predict_subplot_{epoch}.png`
  - 合并视图：`loss_merge.png`, `predict_merge.png`

### 2. GNN 模型 (`GNN_Model.py`)
与 `03_hpo` 共享，支持多种图卷积层和模型配置。

### 3. 工具函数 (`utils.py`)
与 `03_hpo` 共享，提供绘图和数据处理工具。

## 使用示例

```python
# 基本流程
from gnn_for_TRAIN import load_best_hyperparameters, split_dataset_of_random
from utils import load_data, check_device

# 1. 加载数据和超参数
device = check_device()
dataset = load_data("data/merged_train_filtered.pt", device)
best_params = load_best_hyperparameters("result/hpo")

# 2. 划分数据集
train_dataset, test_dataset = split_dataset_of_random(
    dataset, ratio=0.8, seed=42
)

# 3. 训练模型（详见脚本 main 部分）
# 自动进行归一化、模型初始化、训练循环
```

## 输出文件结构

```
result/training/{run_id}/
├── training_params.json        # 完整训练配置
├── model/                       # 【模型文件】
│   ├── best_model.pt           # 最佳模型权重
│   ├── final_model.pt          # 最终模型权重
│   ├── best_params.json        # 最佳模型配置
│   ├── final_params.json       # 最终模型配置
│   ├── model_{epoch}.pt        # 当前轮次模型（只保留最新一轮）
│   └── params_{epoch}.json     # 当前轮次参数（只保留最新一轮）
├── loss/                        # 【损失相关】⭐ 数据和图在一起
│   ├── loss.csv                # 损失曲线原始数据（方便后期作图）
│   ├── loss.png                # 损失曲线图
│   └── loss_merge.png          # 合并损失曲线
├── predict/                     # 【预测相关】⭐ 数据和图在一起
│   ├── results_{epoch}.csv     # 预测结果详细数据（每plot_update_epoch轮保存一次）
│   ├── predict.png             # 预测对比图
│   └── predict_merge.png       # 合并预测图
├── eps/                         # 【能量势能面图】
│   └── eps_{info}.png          # 各材料的EPS图
├── Ez/                          # 【E-Z关系图】
│   └── E_dz_{info}.png         # 各材料的E-Z关系图
└── barrierz/                    # 【势垒图】
    └── barrier_z_{info}.png    # 各材料的势垒图
```

### 数据文件说明

#### 文件组织原则
- **数据与图表同目录**：每个文件夹包含相关的数据文件和可视化图表
- **loss/** 专注于训练损失指标
- **predict/** 专注于预测结果和对比
- **eps/Ez/barrierz/** 专注于物理量分析

#### `loss/loss.csv` 格式
```csv
epoch,train_loss,test_loss
1,0.123456,0.234567
2,0.098765,0.198765
...
```
- 包含每轮训练和测试的损失值
- 方便后期用matplotlib/seaborn等工具重新绘图

#### `predict/results_{epoch}.csv` 格式
```csv
info,dx,dy,dz,predict,true
GaSb_AB,0.0,0.0,2.5,0.123,-0.456
C_AA,0.1,0.2,3.0,0.789,-0.234
...
```
- 包含每个样本的预测值和真实值
- 用于生成 EPS、E-Z、势垒等可视化图
- 每 `plot_update_epoch` 轮更新一次（旧文件自动删除）
- 保存在 predict 文件夹，与预测图表同目录

## 关键参数

| 参数 | 说明 | 来源 |
|------|------|------|
| `hidden_dim` | 隐藏层维度 | 超参数优化 |
| `graph_type` | 图卷积类型 | 超参数优化 |
| `learning_rate` | 学习率 | 超参数优化 |
| `dropout_rate` | Dropout 率 | 超参数优化 |
| `num_epochs` | 训练轮数 | 默认 100 |
| `train_ratio` | 训练集比例 | 默认 0.8 |
| `batch_size` | 批量大小 | 自动调整 |

## 训练配置

### 学习率调度
- 策略：ReduceLROnPlateau
- 监控指标：验证损失
- 衰减因子：0.1
- 耐心值：5 epochs
- 最小学习率：1e-6

### 早停机制
- 监控验证损失
- 自动保存最佳模型
- 支持从断点继续训练

### 数据归一化
- 训练前自动生成归一化参数
- 使用全训练集统计量
- 保存到 `normalize_param.txt`

## 注意事项

1. **超参数文件**: 必须先运行 `03_hpo` 生成超参数文件
2. **显存管理**: GPU 模式自动根据显存调整批量大小
3. **数据划分**: 推荐使用均匀划分以保证数据分布
4. **模型保存**: 同时保存最佳和最终模型，便于对比
5. **可视化**: 每 10 个 epoch 更新一次图表，减少 I/O 开销

## 主要改进

- 自动超参数加载，无需手动配置
- 智能批量大小调整，适应不同硬件
- 完善的模型保存策略
- 丰富的可视化输出
- 支持多种数据划分方式
