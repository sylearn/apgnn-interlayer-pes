# 03_hpo - 超参数优化模块

## 功能概述
使用 Optuna 进行 GNN 模型超参数优化，通过贝叶斯优化和交叉验证寻找最佳模型配置。

## 核心功能

### 1. 超参数优化 (`hyperparameter_optimization.py`)
- **搜索空间**
  - 网络结构：层数、维度、模式（递减/漏斗/渐减）
  - 图卷积类型：SAGE/GAT/GCN/TransformerConv 等
  - 训练参数：学习率、dropout、权重衰减

- **优化流程**
  - 使用 Optuna TPE 采样器进行贝叶斯优化
  - 每个配置通过 3 折交叉验证评估
  - 自动保存最佳参数和优化历史
  - 实时生成优化进度图表

- **主要函数**
  - `find_best_hyperparameters()`: 执行超参数搜索
  - `objective()`: 目标函数，评估单个配置
  - `save_best_hyperparameters()`: 保存优化结果

### 2. 交叉验证 (`cross_validation.py`)
- **K-折验证**
  - 默认 5 折，超参数搜索时使用 3 折加速
  - 每折独立训练和验证
  - 返回平均损失和标准差

- **支持的配置**
  - 可配置隐藏层、图类型、激活函数
  - 支持学习率衰减调度
  - 自动处理不同批量大小

### 3. GNN 模型 (`GNN_Model.py`)
- **支持的图卷积层**
  - 基础：GCN, SAGE, GraphConv
  - 注意力：GAT, GATv2, TransformerConv
  - 边特征：NNConv, EdgeConv, GINEConv, PNAConv

- **模型特性**
  - 可选跳跃连接
  - 多种激活函数（ReLU/LeakyReLU/ELU）
  - 全局池化（mean/max/add）

- **数据归一化**
  - `generate_normalize_param()`: 生成归一化参数
  - `normalize()`: 应用归一化到数据集

### 4. 工具函数 (`utils.py`)
- **设备管理**: 自动检测 CUDA/MPS/CPU
- **数据加载**: `load_data()` 加载 .pt 数据集
- **可视化**: 损失曲线、预测对比、势能面图表等

## 使用示例

```python
# 基本用法
from hyperparameter_optimization import find_best_hyperparameters
from utils import load_data, check_device

device = check_device()
dataset = load_data("data/merged_train_filtered.pt", device)

best_params, study, run_id = find_best_hyperparameters(
    dataset=dataset,
    device=device,
    n_trials=100,
    sample_size=10000
)
```

## 输出文件

### 结果保存
- `result/hpo/{run_id}/best_hyperparameters.json`: 最佳参数
- `result/hpo/hyperparameter_history.json`: 历史记录
- `result/hpo/{run_id}/optimization_history.png`: 优化进度图
- `result/hpo/{run_id}/param_importances.png`: 参数重要性图

### 运行配置
- `run_id`: 时间戳 + UUID 格式
- `n_trials`: 优化试验次数
- `sample_size`: 数据采样大小（加速搜索）

## 关键参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `n_trials` | 优化试验次数 | 100 |
| `sample_size` | 采样数据量 | 10000 |
| `n_splits` | 交叉验证折数 | 3 |
| `num_epochs` | 每折训练轮数 | 30 |
| `learning_rate` | 学习率 | 0.002 |
| `batch_size` | 批量大小 | 128 |

## 注意事项

1. **数据归一化**: 首次运行会生成 `normalize_param.txt`
2. **计算资源**: Mac 使用 CPU，其他平台优先 CUDA
3. **采样策略**: 大数据集自动采样以提高速度
4. **结果追踪**: 每 5 次试验自动保存当前最佳参数
