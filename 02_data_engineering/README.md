# 说明

## 数据处理流程

```mermaid
flowchart TD
    A[提取VASP网格采样数据] -->|data_grid_0.5_2_5_0.1.csv| B[分割CSV数据]
    A1[提取零点能数据]  -->|zero_energy_results.csv| B
    B -->|train/test_chunk_*.csv| C[生成PT图数据]
    C -->|train/test_chunk_*.pt| D[合并PT图数据]
    D -->|merged_train/test.pt| E[过滤无效数据]
    E -->|merged_train/test_filtered.pt| J[训练数据]

    F[提取预测集预训练数据]  -->|data_sample_*.csv| G[提取预测集预训练数据] 
    G -->|pred_train_data_*.pt| K[预训练数据]
    H[生成预测集数据<br/>无能量] -->|pred_data_*.csv| I[转换为图数据]
    I -->|pred_data/*.pt| L[预测数据]
```

## 提取VASP数据
- 数据源目录：`/share/home/wanjg2/wsy/pes/grid_0.5_2_5_0.1`
- 脚本：`data_engineering/01_extract_energy/get_vasp_energy.py`
- 生成文件：`data/data_grid_0.5_2_5_0.1.csv`
- 功能：提取的VASP数据，这是`网格采样`的数据，用作训练集和验证迁移学习的准确性

## 提取零点能数据
- 生成文件：`data/zero_energy_results.csv`
- 脚本：`data_engineering/01_extract_energy/get_zero_energy.py`
- 功能：提取的VASP计算的零点能数据.

> 注意⚠️：
> 生成的csv文件在零点结果目录的同级目录下，具体见脚本实际保存位置，后期调整放入data目录下，以便完成图数据生成。

## 分割csv中的数据
- 生成文件:`data/train_chunk_*.csv` 和 `data/test_chunk_*.csv`（在远程服务器上）
- 脚本：`data_engineering/02_split_and_merge/split_data.py`
- 功能：由于上一个文件(`data_grid_0.5_2_5_0.1.csv`) 文件数据量过大，为了防止生成图数据时中断，需要对其进行先行分割。

首先按材料名称将数据划分为训练集（80%）和测试集（20%），然后对训练集和测试集分别进行分块。

## 生成pt图数据
- 生成文件：`data/train_chunk_*.pt` 和 `data/test_chunk_*.pt`（在远程服务器上）`
- 脚本：`data_engineering/02_split_and_merge/sub_graph.py`
- 功能：将分割的csv数据进行生成pt文件。

## 合并pt图数据
- 生成文件：`data/merged_train.pt` and `data/merged_test.pt`
- 脚本：`data_engineering/02_split_and_merge/merge_graph.py`
- 功能：将上一部的图数据进行合并，生成合并后的pt文件。

## 过滤无效数据
- 生成文件：`data/merged_train_filtered.pt` and `data/merged_test_filtered.pt`
- 脚本：`data_engineering/03_filter_graph/filter_graph.py`
- 功能：剔除一些不符合条件的数据，具体见脚本内部条件，例如：能量阈值和dz范围。

```python
        energy_threshold=500,  # 能量阈值设为500meV/Å²
        dz_range=(2.0, 5.0),   # dz范围为2.0~5.0
```

## 提取预测集的预训练数据
- 生成文件： `data/data_sample_0.5_2_5_0.1_100.csv`
- 脚本：`data_engineering/04_pred_data/gen_pred_data.py`
- 数据源目录：`/share/home/wanjg2/wsy/pes/sample_0.5_2_5_0.1_100`
- 功能：基于1200多种材料，每种堆叠方式进行采样，采样数目为100。

## 将预训练数据转为图数据
- 生成文件：`data/pred_train_data_sample_0.5_2_5_0.1_100.pt`
- 脚本：`data_engineering/04_pred_data/gen_pred_graph.py`
- 功能：将预训练数据(csv)转为图数据(pt)

## 预测集数据（无能量）
- 生成文件：`data/pred_data_20250521_113316.csv`
- 上面预测集的输入集合,所有网格点。

## 将预测集数据转为图数据
- 生成文件：`data/pred_data/*`
- 脚本：`gen_pred_graph.py`
- 功能：生成每个材料的图数据，用来作为特征输入，预测输出。