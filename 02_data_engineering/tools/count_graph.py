import torch
import os
import pickle
from typing import Union, List, Any

# 处理 PyTorch Geometric 数据加载问题
try:
    from torch_geometric.data import Data
    # 添加 Data 类到安全全局对象列表
    torch.serialization.add_safe_globals([Data])
except ImportError:
    # 如果没有安装 torch_geometric，使用 weights_only=False
    pass


def count_graphs_in_pt_file(pt_file_path: str) -> int:
    """
    读取.pt文件并统计其中包含的图数据数量
    
    Args:
        pt_file_path (str): .pt文件的路径
        
    Returns:
        int: 图数据的数量
        
    Raises:
        FileNotFoundError: 如果文件不存在
        RuntimeError: 如果文件格式不支持或无法解析
    """
    
    if not os.path.exists(pt_file_path):
        raise FileNotFoundError(f"文件不存在: {pt_file_path}")
    
    if not pt_file_path.endswith('.pt'):
        raise ValueError("文件必须是.pt格式")
    
    try:
        # 加载.pt文件，优先使用安全模式
        try:
            data = torch.load(pt_file_path, map_location='cpu', weights_only=True)
        except (RuntimeError, pickle.UnpicklingError):
            # 如果安全模式失败，使用传统模式（仅在信任的文件时）
            print("警告: 使用非安全模式加载文件")
            data = torch.load(pt_file_path, map_location='cpu', weights_only=False)
        
        # 根据数据类型统计图数量
        graph_count = _count_graphs_from_data(data)
        
        print(f"文件 '{pt_file_path}' 包含 {graph_count} 个图数据")
        return graph_count
        
    except Exception as e:
        raise RuntimeError(f"无法读取文件 {pt_file_path}: {str(e)}")


def _count_graphs_from_data(data: Any) -> int:
    """
    从加载的数据中统计图的数量
    
    Args:
        data: 从.pt文件加载的数据
        
    Returns:
        int: 图的数量
    """
    
    # 如果是列表或元组
    if isinstance(data, (list, tuple)):
        return len(data)
    
    # 如果是字典，检查常见的图数据字段
    elif isinstance(data, dict):
        # 检查是否包含图数据的关键字段
        graph_fields = ['edge_index', 'x', 'node_features', 'adj_matrix']
        
        # 如果包含图的基本字段，认为是单个图
        if any(field in data for field in graph_fields):
            return 1
        
        # 如果字典的值是列表，可能包含多个图
        for key, value in data.items():
            if isinstance(value, (list, tuple)):
                return len(value)
        
        # 默认认为是一个图数据
        return 1
    
    # 如果是PyTorch Geometric的Data对象
    elif hasattr(data, 'edge_index') or hasattr(data, 'x'):
        return 1
    
    # 如果是PyTorch Geometric的数据集
    elif hasattr(data, '__len__'):
        try:
            return len(data)
        except:
            return 1
    
    # 如果是张量
    elif isinstance(data, torch.Tensor):
        # 如果是3D张量，第一个维度可能是batch大小
        if len(data.shape) >= 3:
            return data.shape[0]
        else:
            return 1
    
    # 默认情况下认为是一个图
    else:
        return 1


def analyze_pt_file_structure(pt_file_path: str) -> None:
    """
    分析.pt文件的结构并打印详细信息
    
    Args:
        pt_file_path (str): .pt文件的路径
    """
    
    if not os.path.exists(pt_file_path):
        print(f"文件不存在: {pt_file_path}")
        return
    
    try:
        # 加载.pt文件，优先使用安全模式
        try:
            data = torch.load(pt_file_path, map_location='cpu', weights_only=True)
        except (RuntimeError, pickle.UnpicklingError):
            # 如果安全模式失败，使用传统模式（仅在信任的文件时）
            print("警告: 使用非安全模式加载文件")
            data = torch.load(pt_file_path, map_location='cpu', weights_only=False)
        
        print(f"\n=== 文件分析: {pt_file_path} ===")
        print(f"数据类型: {type(data)}")
        
        if isinstance(data, (list, tuple)):
            print(f"容器长度: {len(data)}")
            if len(data) > 0:
                print(f"第一个元素类型: {type(data[0])}")
                
        elif isinstance(data, dict):
            print(f"字典键: {list(data.keys())}")
            for key, value in data.items():
                print(f"  {key}: {type(value)}")
                if hasattr(value, 'shape'):
                    print(f"    形状: {value.shape}")
                elif isinstance(value, (list, tuple)):
                    print(f"    长度: {len(value)}")
                    
        elif isinstance(data, torch.Tensor):
            print(f"张量形状: {data.shape}")
            print(f"张量数据类型: {data.dtype}")
            
        elif hasattr(data, '__len__'):
            print(f"数据集长度: {len(data)}")
            if hasattr(data, '__getitem__'):
                try:
                    sample = data[0]
                    print(f"样本类型: {type(sample)}")
                    if hasattr(sample, 'x'):
                        print(f"节点特征形状: {sample.x.shape}")
                    if hasattr(sample, 'edge_index'):
                        print(f"边索引形状: {sample.edge_index.shape}")
                except:
                    pass
        
        # 统计图数量
        graph_count = _count_graphs_from_data(data)
        print(f"\n估计的图数据数量: {graph_count}")
        
    except Exception as e:
        print(f"分析文件时出错: {str(e)}")


# 使用示例
if __name__ == "__main__":
    # 示例用法
    
    #pt_file_path = ["data/merged_train_filtered.pt", "data/merged_test_filtered.pt"]  # 替换为您的文件路径
    pt_file_path = ["data/merged_train.pt", "data/merged_test.pt"]  # 替换为您的文件路径
    for pt_file in pt_file_path:
        try:
            # 统计图数量
            count = count_graphs_in_pt_file(pt_file)
            print(f"图数据总数: {count}")
            
            # 详细分析文件结构
            #analyze_pt_file_structure(pt_file)
            
        except Exception as e:
            print(f"错误: {e}")
