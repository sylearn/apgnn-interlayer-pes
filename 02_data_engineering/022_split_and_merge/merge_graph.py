import torch
import glob
import os
from tqdm import tqdm
from torch_geometric.data import Data
from torch.serialization import safe_globals

def merge_graph_data(data_dir: str, output_train: str = 'data/merged_train.pt', output_test: str = 'data/merged_test.pt'):
    """
    合并所有的训练集和测试集图数据
    
    Args:
        data_dir: 包含所有.pt文件的目录
        output_train: 合并后的训练集输出路径
        output_test: 合并后的测试集输出路径
    """
    # 获取所有训练集和测试集文件
    train_files = sorted(glob.glob(os.path.join(data_dir, 'train_chunk_*.pt')))
    test_files = sorted(glob.glob(os.path.join(data_dir, 'test_chunk_*.pt')))
    
    print(f"找到 {len(train_files)} 个训练集文件")
    print(f"找到 {len(test_files)} 个测试集文件")
    
    # 合并训练集
    merged_train_data = []
    total_train_graphs = 0
    
    print("开始合并训练集...")
    with safe_globals([Data]):
        for file in tqdm(train_files):
            try:
                data = torch.load(file, weights_only=False)
                merged_train_data.extend(data)
                total_train_graphs += len(data)
            except Exception as e:
                print(f"处理文件 {file} 时出错: {str(e)}")
    
    print(f"合并完成，共有 {total_train_graphs} 个训练图")
    
    # 保存合并后的训练集
    torch.save(merged_train_data, output_train)
    print(f"训练集已保存到: {output_train}")
    
    # 释放内存
    del merged_train_data
    
    # 合并测试集
    merged_test_data = []
    total_test_graphs = 0
    
    print("\n开始合并测试集...")
    with safe_globals([Data]):
        for file in tqdm(test_files):
            try:
                data = torch.load(file, weights_only=False)
                merged_test_data.extend(data)
                total_test_graphs += len(data)
            except Exception as e:
                print(f"处理文件 {file} 时出错: {str(e)}")
    
    print(f"合并完成，共有 {total_test_graphs} 个测试图")
    
    # 保存合并后的测试集
    torch.save(merged_test_data, output_test)
    print(f"测试集已保存到: {output_test}")
    
    print("\n合并统计:")
    print(f"总训练图数: {total_train_graphs}")
    print(f"总测试图数: {total_test_graphs}")
    print(f"总图数: {total_train_graphs + total_test_graphs}")

if __name__ == "__main__":
    data_dir = 'data/'
    output_train = 'data/merged_train.pt'
    output_test = 'data/merged_test.pt'
    
    merge_graph_data(data_dir, output_train, output_test)