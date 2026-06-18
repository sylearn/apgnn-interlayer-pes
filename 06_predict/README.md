# 06_predict - 预测模块

## 功能概述
使用训练好的 GNN 模型对新数据进行预测，生成完整的势能面（PES）、能量-距离（E-Z）曲线和势垒分析图表。

## 核心功能

### 1. 主预测脚本 (`gnn_for_PRE.py`)

#### 模型加载
- **自动模型查找**
  - 支持从训练模块或迁移学习模块加载模型
  - 优先级：`best_model.pth` > `final_model.pth`
  - 自动加载对应的超参数配置

- **参数兼容性检查**
  - 验证模型特征维度与数据集一致
  - 自动应用归一化参数

#### 预测流程
1. **数据加载**: 加载待预测数据集（.pt 格式）
2. **归一化**: 使用训练时的归一化参数
3. **批量预测**: 高效批处理预测
4. **结果保存**: 输出 CSV 格式预测结果

#### 可视化输出

##### 基础可视化
- **预测对比图** (`plot_predict_subplot`)
  - 训练集和测试集对比
  - 自动选择可视化方式：
    - < 100 点：精美散点图
    - ≥ 100 点：hexbin 密度图
  - 统计指标：R²、MAE、RMSE、最大误差

- **损失曲线** (`plot_loss_subplot`)
  - 训练损失和测试损失
  - 显示改进百分比
  - 自动跳过前几轮（避免初始抖动）

##### 高级可视化（势能面分析）

- **EPS 图** (`plot_eps_subplot`)
  - 二维势能面热图
  - GNN 预测 vs DFT 真实值对比
  - 自动计算势垒高度
  - 支持单层或多层绘制

- **E-Z 曲线** (`plot_Ez_subplot`)
  - 能量-层间距关系曲线
  - Morse 势函数拟合
  - 平衡距离和结合能分析
  - 拟合质量评估（R²）

- **势垒-距离图** (`plot_barrierz_subplot`)
  - 势垒高度随层间距变化
  - 点线图展示趋势
  - 统计指标：R²、MAE

### 2. GNN 模型和工具函数
与 `03_hpo`、`04_training`、`05_transfer` 共享。

## 使用示例

```python
# 基本预测流程
from gnn_for_PRE import load_model, predict
from utils import load_data, check_device

# 1. 加载模型
model_path = "model/GNN/train/{model_name}/{run_id}"
model, params = load_model(model_path)

# 2. 加载待预测数据
device = check_device()
dataset = load_data("data/target_material.pt", device)

# 3. 预测
predictions = predict(model, dataset, device)

# 4. 保存结果
save_predictions(predictions, "results.csv")

# 5. 生成可视化（可选）
# EPS 图、E-Z 曲线、势垒分析等
```

## 输出文件结构

```
results/predict/{material_name}/{run_id}/
├── predictions.csv             # 预测结果 CSV
├── predict_merge.png          # 合并预测对比图
└── statistics.json            # 统计指标

img/GNN/predict/{model_name}/{run_id}/eps/
├── eps_{material}_{dz}.png    # 势能面图（多层）

img/GNN/predict/{model_name}/{run_id}/Ez/
├── Ez_{material}.png          # 能量-距离曲线

img/GNN/predict/{model_name}/{run_id}/barrierz/
├── barrierz_{material}.png    # 势垒-距离图
```

## 预测结果格式

### CSV 输出列
| 列名 | 说明 | 单位 |
|------|------|------|
| `info` | 材料标识符 | - |
| `dx` | x 方向位移 | Å |
| `dy` | y 方向位移 | Å |
| `dz` | 层间距 | Å |
| `predict` | GNN 预测能量 | meV/Å² |
| `true` | DFT 真实能量（如有）| meV/Å² |

### 统计指标
- **R² Score**: 决定系数（0-1，越接近 1 越好）
- **MAE**: 平均绝对误差（meV/Å²）
- **RMSE**: 均方根误差（meV/Å²）
- **Max Error**: 最大误差（meV/Å²）

## 势能面分析

### EPS 图（能量势能面）
- **功能**: 可视化二维势能面
- **输入**: 固定 `dz` 下的 `(dx, dy)` 网格数据
- **输出**:
  - 左图：GNN 预测势能面
  - 右图：DFT 真实势能面
  - 势垒高度（最大值 - 最小值）

- **关键参数**
  - `all_dz=True`: 遍历所有层间距
  - `all_dz=False`: 仅绘制指定 `dz`

### E-Z 曲线（能量-距离）
- **功能**: 分析层间相互作用势
- **输入**: 固定 `(dx=0, dy=0)` 下的 `dz` 序列
- **输出**:
  - GNN 和 DFT 数据点
  - Morse 势函数拟合曲线
  - 平衡距离和结合能

- **Morse 势函数**
  ```
  V(z) = D * [exp(-2α(z-z₀)) - 2exp(-α(z-z₀))]
  ```
  - `D`: 势阱深度
  - `α`: 势阱宽度参数
  - `z₀`: 平衡距离

### 势垒-距离图
- **功能**: 分析滑移势垒随层间距变化
- **输入**: 每个 `dz` 下的势能面数据
- **输出**:
  - 势垒高度 vs 层间距曲线
  - 趋势分析

## 关键参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `batch_size` | 预测批量大小 | 1024-8192 |
| `scatter_threshold` | 散点图阈值 | 100 |
| `do_eps` | 是否生成 EPS 图 | True |
| `do_Ez` | 是否生成 E-Z 图 | True |
| `do_barrierz` | 是否生成势垒图 | True |
| `fit_type` | 拟合函数类型 | 'morse' |

## 可视化样式

### Nature 期刊级别设置
- **字体**: DejaVu Sans / PingFang SC（Mac）
- **DPI**: 300
- **配色**: 专业学术配色方案
- **线宽**: 优化的线宽和标记大小
- **边框**: 仅保留左侧和底部

### 自适应可视化
- **小数据集（< 100 点）**
  - 大散点，白色边框
  - 清晰的数据点展示

- **大数据集（≥ 100 点）**
  - hexbin 密度图
  - 对数标度颜色条
  - 避免过度重叠

## 注意事项

1. **数据格式**: 确保输入数据与训练数据特征维度一致
2. **归一化**: 必须使用训练时的归一化参数
3. **内存管理**: 大数据集建议使用较大批量以提高效率
4. **可视化选择**: 根据数据量自动选择最佳展示方式
5. **势能面质量**: EPS 图需要足够密集的网格数据（建议每个 dz ≥ 10×10 网格）

## 应用场景

1. **材料筛选**: 快速预测大量候选材料的势能面
2. **性质预测**: 预测滑移势垒、层间结合能等
3. **DFT 计算引导**: 识别关键构型进行精确 DFT 计算
4. **数据验证**: 对比 GNN 预测和 DFT 计算的一致性
5. **可视化展示**: 生成发表级别的图表

## 最佳实践

### 预测前检查
- 模型文件完整性
- 数据格式正确性
- 归一化参数存在

### 结果验证
- 检查预测合理性（能量范围、趋势）
- 对比已知材料的 DFT 结果
- 分析异常值

### 性能优化
- 使用 GPU 加速预测
- 调整批量大小平衡速度和内存
- 并行处理多个材料
