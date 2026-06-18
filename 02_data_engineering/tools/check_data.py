import torch
import numpy as np
from utils import load_data, check_device
import matplotlib.pyplot as plt

def check_data_statistics(data_pt_path):
    print(f"检查数据文件: {data_pt_path}")
    device = check_device()
    dataset = load_data(data_pt_path, str(device))
    
    """
    # 用于存储需要删除的图的索引
    graphs_to_remove = set()
    
    # 检查每个图
    for i, data in enumerate(dataset):
        # 检查节点特征中的INF值
        if torch.isinf(data.x).any():   
            graphs_to_remove.add(i)
            continue
            
        # 检查边特征中的INF值
        if torch.isinf(data.edge_attr).any():
            graphs_to_remove.add(i)
            continue
            
        # 检查标签中的INF值
        if torch.isinf(data.y).any():
            graphs_to_remove.add(i)
            continue
    
    if graphs_to_remove:
        print(f"\n发现 {len(graphs_to_remove)} 个包含INF值的图")
        print("正在删除这些图...")
        # 创建新的数据集，排除包含INF值的图
        filtered_dataset = [data for i, data in enumerate(dataset) if i not in graphs_to_remove]
        # 保存过滤后的数据集
        filtered_path = data_pt_path.replace('.pt', '_filtered.pt-------------------')
        torch.save(filtered_dataset, filtered_path)
        print(f"已将过滤后的数据集保存到: {filtered_path}")
        print(f"原数据集大小: {len(dataset)}, 过滤后数据集大小: {len(filtered_dataset)}")
        dataset = filtered_dataset
    """
    # 收集所有数据进行统计分析
    all_x = []
    all_edge_attr = []
    all_y = []
    
    for data in dataset:
        # data.x: 节点特征
        # data.edge_attr: 边特征
        # data.y: 标签
        all_x.append(data.x.cpu().numpy()) 
        all_edge_attr.append(data.edge_attr.cpu().numpy())
        all_y.append(data.y.cpu().numpy())
    
    # 转换为numpy数组
    all_x = np.concatenate(all_x)
    all_edge_attr = np.concatenate(all_edge_attr)
    all_y = np.concatenate(all_y)
    
    # 检查基本统计信息
    def check_array(arr, name):
        print(f"\n{name} 统计信息:")
        print(f"形状: {arr.shape}")
        
        # 检查Inf值
        inf_mask = np.isinf(arr) # 检查是否存在inf值
        inf_count = np.sum(inf_mask) # 计算inf值的数量
        
        if inf_count > 0:
            print(f"发现 {inf_count} 个Inf值")
            # 找出哪些列包含Inf值
            for col in range(arr.shape[1]): # 遍历每一列
                col_inf_count = np.sum(np.isinf(arr[:, col])) # 计算第col列有多少个inf值
                if col_inf_count > 0: # 如果第col列有inf值
                    print(f"- 第{col+1}列有 {col_inf_count} 个Inf值 ({(col_inf_count/arr.shape[0]*100):.2f}%)") # 计算第col列有多少个inf值占总行数的百分比
                    
                    # 显示一些包含Inf的行的索引
                    inf_rows = np.where(np.isinf(arr[:, col]))[0] # 找出第col列有多少个inf值
                    print(f"  示例位置（前5个）: {inf_rows[:5]}")
                    
                    # 显示这些位置的具体值
                    inf_values = arr[inf_rows[:5], col] # 显示这些位置的具体值
                    print(f"  对应的值: {inf_values}")
        
        # 检查NaN值
        nan_count = np.sum(np.isnan(arr)) # 计算nan值的数量
        if nan_count > 0:
            print(f"发现 {nan_count} 个NaN值")
            # 找出哪些列包含NaN值
            for col in range(arr.shape[1]):
                col_nan_count = np.sum(np.isnan(arr[:, col])) # 计算第col列有多少个nan值
                if col_nan_count > 0:
                    print(f"- 第{col}列有 {col_nan_count} 个NaN值 ({(col_nan_count/arr.shape[0]*100):.2f}%)") # 计算第col列有多少个nan值占总行数的百分比    
        
        return inf_count > 0 or nan_count > 0
    
    has_problems = False
    has_problems |= check_array(all_y, "标签(Y)")
    has_problems |= check_array(all_x, "节点特征(X)")
    has_problems |= check_array(all_edge_attr, "边特征(Edge)")

    if has_problems:
        print("\n警告: 数据中仍存在问题，请检查上述详细信息!")
    else:
        print("\n数据检查通过，未发现明显问题。")
    
    return dataset

if __name__ == "__main__":
    data_pt_path = "data/data_train.pt"  # 根据实际路径修改
    filtered_dataset = check_data_statistics(data_pt_path) 