import pandas as pd
import numpy as np
import os
from typing import List

def save_chunks(df: pd.DataFrame, n_chunks: int, prefix: str, output_dir: str) -> List[str]:
    output_files = []
    chunk_size = len(df) // n_chunks
    remaining_rows = len(df) % n_chunks
    
    start_idx = 0
    for i in range(n_chunks):
        current_chunk_size = chunk_size + (1 if i < remaining_rows else 0)
        end_idx = start_idx + current_chunk_size
        
        chunk_df = df.iloc[start_idx:end_idx]
        output_file = os.path.join(output_dir, f"{prefix}_{i+1}.csv") # 示例：train_chunk_1.csv
        chunk_df.to_csv(output_file, index=False)
        print(f"已保存{prefix}第 {i+1} 块到: {output_file}, 行数: {len(chunk_df)}")
        
        output_files.append(output_file)
        start_idx = end_idx
    
    return output_files

def split_csv(file_path: str, n_splits: int, output_dir: str = 'data/splits') -> List[str]:
    """
    首先按材料名称将数据划分为训练集（80%）和测试集（20%），然后对训练集和测试集分别进行分块
    
    Args:
        file_path: CSV文件路径
        n_splits: 训练集要分成的块数（测试集将分成训练集块数的1/4）
        output_dir: 输出目录
        
    Returns:
        分割后的文件路径列表（包含训练集和测试集的所有分块文件路径）
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取CSV文件
    print(f"正在读取文件: {file_path}")
    df = pd.read_csv(file_path, low_memory=False)
    print(f"总数据量: {len(df)} 行")
    
    # 获取所有唯一的材料组合
    unique_groups = df[['material_name']].drop_duplicates()
    total_materials = len(unique_groups)
    print(f"总材料种类: {total_materials}")
    
    # 随机选择80%的组合作为训练集
    train_groups = unique_groups.sample(frac=0.8, random_state=42)
    test_groups = unique_groups.drop(train_groups.index)
    
    # 保存训练集和测试集的材料信息到txt文件
    train_materials_file = os.path.join(output_dir, "train_materials.txt")
    test_materials_file = os.path.join(output_dir, "test_materials.txt")
    
    # 将材料名称列表保存为txt，一行一个材料名称
    with open(train_materials_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train_groups['material_name'].tolist()))
    
    with open(test_materials_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(test_groups['material_name'].tolist()))
    
    # 根据选定的组合筛选数据
    train_df = df.merge(train_groups, on=['material_name'])
    test_df = df.merge(test_groups, on=['material_name'])
    
    # 打印详细的分割统计信息
    print("\n数据集划分统计:")
    print(f"训练集材料数: {len(train_groups)} ({len(train_groups)/total_materials*100:.1f}%)")
    print(f"测试集材料数: {len(test_groups)} ({len(test_groups)/total_materials*100:.1f}%)")
    print(f"训练集数据量: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"测试集数据量: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    # 保存数据分布统计信息
    with open(os.path.join(output_dir, "split_statistics.txt"), "w") as f:
        # 训练集统计
        f.write("训练集材料分布:\n")
        f.write("\n\n按材料名称统计:\n")
        f.write(train_df.groupby(['material_name']).size().to_string())
        
        # 测试集统计
        f.write("\n\n测试集材料分布:\n")
        f.write("\n\n按材料名称统计:\n")
        f.write(test_df.groupby(['material_name']).size().to_string())
    
    # 分别保存训练集和测试集
    print(f"\n开始保存训练集分块...")
    train_files = save_chunks(train_df, n_splits, "train_chunk", output_dir)
    
    print(f"\n开始保存测试集分块...")
    test_splits = max(1, n_splits // 4)
    test_files = save_chunks(test_df, test_splits, "test_chunk", output_dir)
    
    return train_files + test_files

if __name__ == "__main__":
    data_path = 'data/data_grid_0.5_2_5_0.1.csv'
    n_splits = 10
    output_dir = 'data'
    
    # 执行分割
    output_files = split_csv(data_path, n_splits, output_dir)
    print("\n分割完成！")
    print(f"训练文件已被分割成 {n_splits} 块")
    print(f"测试文件已被分割成 {max(1, n_splits // 4)} 块")
    print(f"所有文件保存在: {output_dir}") 