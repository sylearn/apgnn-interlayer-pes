# 迁移学习对比实验优化说明

## 📋 优化概述

对 `gnn_for_TL_predvsnopred.py` 进行了全面优化，改进了文件组织结构、数据保存和可视化功能。

## 🎯 主要改进

### 1. 文件路径修复
- ✅ 修复了 `'tl'` → `'transfer'` 的路径错误
- ✅ 所有结果现在正确保存到 `result/transfer/` 目录下

### 2. 文件结构优化

新的文件组织结构：

```
result/transfer/{run_id}/
├── data/                              # 【新增】原始数据文件夹
│   ├── experiment_config.json         # 实验配置参数
│   ├── results_pretrained.csv         # 预训练模型结果
│   ├── results_random.csv             # 随机初始化结果
│   ├── material_wise_comparison.csv   # 【新增】每个材料的详细对比
│   ├── comparison_statistics.csv      # 【新增】统计对比数据
│   ├── loss_history_{info}_*.csv      # 【新增】每个材料的训练历史
│   └── failed_materials.csv           # 【新增】失败材料记录
├── comparison/                        # 【新增】对比图专用文件夹
│   ├── performance_comparison_n*.png  # 分指标对比图
│   ├── performance_comparison_n*.pdf  # PDF版本
│   ├── performance_summary_comparison_n*.png  # 汇总对比图
│   └── performance_summary_comparison_n*.pdf  # PDF版本
├── loss/                              # 单个材料的训练图表
│   ├── loss_{info}_pretrained.png
│   ├── loss_{info}_random.png
│   ├── predict_{info}_pretrained.png
│   ├── predict_{info}_random.png
│   └── ...
├── model/                             # 【新增】模型保存文件夹（预留）
└── experiment_summary.json            # 【新增】实验总结

```

### 3. 数据保存优化

#### 3.1 实验配置保存
- 自动保存所有实验配置到 `data/experiment_config.json`
- 包含：运行ID、时间戳、训练模型ID、数据文件、种子、超参数等

#### 3.2 结果数据增强
原来的结果CSV只有：`info, num_epochs, loss, r2, mae, rmse`

现在增强为：
```python
{
    'info': 材料名称,
    'num_epochs': 实际训练轮数,
    'final_train_loss': 最终训练损失,
    'final_test_loss': 最终测试损失,
    'r2_train': 训练集R²,
    'r2_test': 测试集R²,
    'mae_train': 训练集MAE,
    'mae_test': 测试集MAE,
    'rmse_train': 训练集RMSE,
    'rmse_test': 测试集RMSE,
    'best_test_loss': 最佳测试损失,
    'fine_tune_size': 微调数据大小,
    'test_size': 测试集大小,
    'learning_rate': 使用的学习率
}
```

#### 3.3 新增数据文件

**a) 训练历史数据**
- 文件名：`loss_history_{info}_pretrained.csv` / `loss_history_{info}_random.csv`
- 内容：每个epoch的训练和测试损失
- 用途：方便后期重新绘制训练曲线

**b) 材料对比数据**
- 文件名：`material_wise_comparison.csv`
- 内容：合并预训练和随机初始化的结果，计算每个材料的改善百分比
- 列：包含所有指标的对比和改善百分比

**c) 统计对比数据**
- 文件名：`comparison_statistics.csv`
- 内容：所有材料的平均值、标准差和改善百分比
- 用途：直接用于论文表格

**d) 失败材料记录**
- 文件名：`failed_materials.csv`
- 内容：数据量不足导致无法处理的材料

### 4. 可视化优化

#### 4.1 对比图改进
- ✅ 图表标题添加样本数量和微调大小信息
- ✅ 汇总图添加训练模型ID信息
- ✅ 自动保存PNG和PDF两种格式
- ✅ 文件名包含材料数量（`_n{count}`）便于追踪
- ✅ 调整触发条件：从 `count>=3` 改为 `count>=2`

#### 4.2 图表标签优化
- 原来：`'loss', 'r2', 'mae', 'rmse'`
- 现在：`'Test Loss', 'R² (Test)', 'MAE (Test)', 'RMSE (Test)'`
- 更加清晰地表明这些是测试集指标

### 5. 学习率逻辑修复

**原来**（被注释）：
```python
# learning_rate_pretrained = learning_rate*2
```

**现在**：
```python
if use_pretrained_model:
    learning_rate_pretrained = learning_rate * 0.1  # 预训练模型使用1/10学习率
else:
    learning_rate_pretrained = learning_rate  # 随机初始化使用原始学习率
```

**理由**：预训练模型需要较小学习率以保留预训练知识

### 6. 程序结束增强

#### 6.1 实验摘要
自动生成 `experiment_summary.json`：
```json
{
    "total_materials": 总材料数,
    "successful_materials": 成功处理数,
    "failed_materials": 失败数,
    "completed_time": "完成时间"
}
```

#### 6.2 终端输出优化
```
✅ 实验完成！
📂 结果保存位置: result/transfer/{run_id}
📊 成功处理: X/Y 个材料
⏰ 完成时间: 2025-01-05 12:34:56
```

## 📊 数据文件说明

### 核心数据文件

| 文件名 | 说明 | 用途 |
|--------|------|------|
| `experiment_config.json` | 完整实验配置 | 追溯实验设置 |
| `results_pretrained.csv` | 预训练模型结果 | 性能分析 |
| `results_random.csv` | 随机初始化结果 | 性能分析 |
| `material_wise_comparison.csv` | 逐材料对比 | 论文表格、详细分析 |
| `comparison_statistics.csv` | 统计摘要 | 论文表格、总体评估 |
| `loss_history_*.csv` | 训练历史 | 重新绘图、收敛分析 |

### 图表文件

| 文件名 | 说明 | 格式 |
|--------|------|------|
| `performance_comparison_n*.png/pdf` | 4个子图分指标对比 | PNG+PDF |
| `performance_summary_comparison_n*.png/pdf` | 单图汇总对比 | PNG+PDF |
| `loss_{info}_*.png` | 单材料训练曲线 | PNG |
| `predict_{info}_*.png` | 单材料预测散点图 | PNG |

## 🔧 使用建议

### 1. 后期修改图表
由于保存了所有原始数据，你可以：
```python
# 读取对比统计数据
stats = pd.read_csv('data/comparison_statistics.csv')

# 读取材料对比数据
material_comp = pd.read_csv('data/material_wise_comparison.csv')

# 读取训练历史
loss_history = pd.read_csv('data/loss_history_CdAs_AA_0_pretrained.csv')

# 使用这些数据重新绘制或分析
```

### 2. 论文表格
直接使用以下文件：
- `comparison_statistics.csv`：总体性能对比表
- `material_wise_comparison.csv`：详细材料对比表

### 3. 查看实验配置
```python
import json
with open('data/experiment_config.json') as f:
    config = json.load(f)
print(config['params'])  # 查看所有超参数
```

## 🎨 对比图改进示例

### 改进前：
- 标题：`Performance Comparison: Pretrained vs Random Initialization`

### 改进后：
- 标题：`Performance Comparison: Pretrained vs Random Initialization`
  - `(n=5 materials, fine-tune size=100)`
- 包含关键信息，便于识别不同实验

## ⚠️ 注意事项

1. **内存管理**：每次绘图后使用 `plt.close()` 释放内存
2. **文件命名**：对比图包含材料数量标记 `_n{count}`
3. **路径一致性**：所有路径统一使用 `transfer` 而非 `tl`
4. **数据备份**：重要实验建议备份整个 `{run_id}` 文件夹

## 🚀 下一步建议

1. **可选增强**：
   - 添加材料级别的对比图（单个材料的pretrained vs random）
   - 添加收敛速度对比（达到相同精度所需epoch数）
   - 添加训练时间统计

2. **分析脚本**：
   - 创建独立的分析脚本读取 `data/` 文件夹生成更多分析图表
   - 统计显著性检验（t-test等）

3. **自动化报告**：
   - 根据实验数据自动生成LaTeX表格
   - 自动生成实验报告PDF

## 📝 更新日志

**Version 2.0** (2025-01-05)
- ✅ 修复路径错误（tl → transfer）
- ✅ 新增 `data/` 和 `comparison/` 文件夹
- ✅ 增强结果数据字段
- ✅ 保存所有训练历史数据
- ✅ 保存对比统计数据
- ✅ 优化可视化
- ✅ 修复学习率逻辑
- ✅ 添加实验摘要
- ✅ 改进终端输出

**Version 1.0** (原始版本)
- 基本迁移学习对比功能

