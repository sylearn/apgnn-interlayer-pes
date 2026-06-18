# Python standard library
import os
from re import T
import time
import json
from datetime import datetime
# Third-party libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from tqdm import tqdm
from scipy.interpolate import griddata

import os
import json                              
# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F

# PyTorch Geometric
from torch_geometric.loader import DataLoader
# Local imports
from utils import (
    plot_loss_subplot, plot_predict_subplot,
    plot_loss_predict_merge, plot_predict_merge,check_path,check_device,get_dim,load_data,
    plot_eps_subplot,plot_Ez_subplot,plot_barrierz_subplot
)
from GNN_Model import GNN,normalize,generate_normalize_param


def split_dataset_of_random(dataset: torch.utils.data.Dataset, ratio: float, seed: int = 42) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """随机划分数据集为训练集和测试集
    
    Args:
        dataset: 原始数据集
        ratio: 训练集占比
        seed: 随机种子，默认为42
        
    Returns:
        train_dataset: 训练数据集
        test_dataset: 测试数据集
    """
    print("✂️ 正在随机划分训练集和测试集...")
    train_size = int(len(dataset) * ratio)
    test_size = len(dataset) - train_size
    
    # 使用固定种子确保结果可复现
    generator = torch.Generator().manual_seed(seed)
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size], generator=generator
    )
    
    print(f"✅ 数据集划分完成! 训练集: {train_size}样本, 测试集: {test_size}样本")
    return train_dataset, test_dataset

def split_dataset_of_uniform(dataset: torch.utils.data.Dataset, ratio: float, seed: int = 42) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """
    均匀划分数据集为训练集和测试集
    所谓均匀划分，是指根据目标值的范围，将数据集分成若干个区间，然后每个区间内取样，使得每个区间的数据量相同
    Args:
        dataset: 原始数据集
        ratio: 训练集占比
        seed: 随机种子，默认为42
        
    Returns:
        train_dataset: 训练数据集
        test_dataset: 测试数据集
    """
    #总数据量
    total_size = len(dataset)
    #训练集取样
    train_size = int(total_size * ratio)
    print("正在按目标值范围划分训练集和测试集...（每个区间）")
    # 获取所有数据的目标值
    targets = torch.tensor([data.y.item() for data in dataset])
    # 计算目标值的范围并创建区间
    min_target = targets.min()
    max_target = targets.max()
    num_bins = 10  # 将数据分成区间
    bin_size = train_size // num_bins  # 每个区间取样数，//表示整除
    bins = torch.linspace(min_target, max_target, num_bins + 1)
    # 创建训练集和测试集的索引列表
    train_indices = []
    test_indices = []
    # 对每个区间进行采样
    for i in range(num_bins):
        # 获取当前区间内的数据索引
        mask = (targets >= bins[i]) & (targets < bins[i + 1])
        bin_indices = torch.where(mask)[0] # 获取索引
        if len(bin_indices) == 0:
            continue
        #检查区间内数据量是否大于每个区间取样数
        while len(bin_indices) < bin_size:
            print(f"区间{i}数据量不足，重复取样...")
            bin_indices = torch.cat([bin_indices,bin_indices]) # 重复取样,增加数据量
        # 随机打乱当前区间的索引
        perm = torch.randperm(len(bin_indices))
        bin_indices = bin_indices[perm]
        # 分配到训练集和测试集
        train_indices.extend(bin_indices[:bin_size].tolist())
        test_indices.extend(bin_indices[bin_size:].tolist())
        
    # 创建 Subset 对象
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    print(f"数据集划分完成! 训练集大小: {len(train_dataset)}, 测试集大小: {len(test_dataset)}")
    return train_dataset, test_dataset

#输出数据信息
def print_data_info_of_fit(train_dataset: torch.utils.data.Dataset, test_dataset: torch.utils.data.Dataset, feature_dim: int, edge_dim: int, hidden_dim: list[int], num_layers: int, graph_type: str, dropout_rate: float, learning_rate: float) -> None:
    """
    以美观科学的方式打印模型训练参数信息
    
    Args:
        train_dataset: 训练数据集
        test_dataset: 测试数据集
        feature_dim: 节点特征维度
        edge_dim: 边特征维度
        hidden_dim: 隐藏层维度
        num_layers: 网络层数
        graph_type: 图神经网络类型
        dropout_rate: Dropout率
        learning_rate: 学习率
    """
    # 创建表格样式的分隔线
    separator = "+" + "-" * 25 + "+" + "-" * 15 + "+"
    
    # 打印标题
    print("\n" + "=" * 43)
    print(f"{'GNN模型配置参数':^43}")
    print("=" * 43)
    
    # 打印数据集信息
    print(separator)
    print(f"| {'参数名称':<23} | {'参数值':<13} |")
    print(separator)
    print(f"| {'训练集大小':<23} | {len(train_dataset):<13} |")
    print(f"| {'测试集大小':<23} | {len(test_dataset):<13} |")
    
    # 打印模型结构信息
    print(separator)
    print(f"| {'特征维度':<23} | {feature_dim:<13} |")
    print(f"| {'边特征维度':<23} | {edge_dim:<13} |")
    print(f"| {'隐藏层维度':<23} | {str(hidden_dim):<13} |")
    print(f"| {'网络层数':<23} | {num_layers:<13} |")
    print(f"| {'图神经网络类型':<23} | {graph_type:<13} |")
    
    # 打印训练参数
    print(separator)
    print(f"| {'Dropout率':<23} | {dropout_rate:<13.4f} |")
    print(f"| {'学习率':<23} | {learning_rate:<13.6f} |")
    print(separator + "\n")

# 根据显存大小动态调整batch size
def set_batch_size(train_dataset: torch.utils.data.Dataset, test_dataset: torch.utils.data.Dataset) -> tuple[int, int]:
    """
    根据显存大小动态调整batch size
    Args:
        train_dataset: 训练数据集
        test_dataset: 测试数据集
    Returns:
        train_batch_size: 训练批次大小
        test_batch_size: 测试批次大小
    """
    # 根据显存大小动态调整batch size
    if torch.cuda.is_available():
        # 获取当前GPU显存总量(MB)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        # 根据显存大小动态调整batch size,每1GB显存分配32的batch size 
        batch_size = min(int(gpu_mem / 1024 * 32), 256)  
    else:
        # CPU模式下使用较大的batch size以提高计算效率
        batch_size = 8192
    train_batch_size = min(len(train_dataset), batch_size)  # GPU模式下扩大batch size
    test_batch_size = min(len(test_dataset), batch_size)    
    print(f"✅ 训练批次大小: {train_batch_size}")
    print(f"✅ 测试批次大小: {test_batch_size}")
    return train_batch_size,test_batch_size

# 数据加载器
def data_loader(dataset: torch.utils.data.Dataset, train_dataset: torch.utils.data.Dataset, test_dataset: torch.utils.data.Dataset, train_batch_size: int, test_batch_size: int, dataset_batch_size: int) -> tuple[DataLoader, DataLoader,DataLoader]:
    """
    数据加载器
    Args:
        dataset: 原始数据集
        train_dataset: 训练数据集
        test_dataset: 测试数据集
    """
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=False, drop_last=False)  
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False, drop_last=False)  
    dataset_loader = DataLoader(dataset, batch_size=dataset_batch_size, shuffle=False, drop_last=False)  
    print(f"✅ 训练数据加载器大小: {len(train_loader)}")
    print(f"✅ 测试数据加载器大小: {len(test_loader)}")
    print(f"✅ 数据集加载器大小: {len(dataset_loader)}")
    return train_loader,test_loader,dataset_loader



def load_best_hyperparameters(opt_dir: str = 'result/hpo') -> dict:
    """
    自动查找并加载最佳超参数，返回参数字典。
    优先级：best_hyperparameters.json > current_best_params.json > hyperparameter_history.json
    """
    best_params = None

    # 1. 查找 hyperparameter_optimization 下最新的目录
    if os.path.exists(opt_dir):
        subdirs = [d for d in os.listdir(opt_dir) if os.path.isdir(os.path.join(opt_dir, d))]
        if subdirs:
            latest_dir = max(subdirs, key=lambda x: os.path.getctime(os.path.join(opt_dir, x)))
            latest_path = os.path.join(opt_dir, latest_dir)

            # 2. 优先查找 best_hyperparameters.json
            best_params_file = os.path.join(latest_path, 'best_hyperparameters.json')
            if os.path.exists(best_params_file):
                try:
                    with open(best_params_file, 'r') as f:
                        best_params = json.load(f)
                except Exception as e:
                    print(f"❌ 读取 {best_params_file} 出错: {e}")

            # 3. 如果没有，则查找 current_best_params.json
            if best_params is None:
                current_params_file = os.path.join(latest_path, 'current_best_params.json')
                if os.path.exists(current_params_file):
                    try:
                        with open(current_params_file, 'r') as f:
                            current_params = json.load(f)
                            best_params = current_params.get('best_params', None)
                    except Exception as e:
                        print(f"❌ 读取 {current_params_file} 出错: {e}")

    # 4. 如果都没有，则查找 hyperparameter_history.json
    if best_params is None:
        history_file = os.path.join(opt_dir, 'hyperparameter_history.json')
        if os.path.exists(history_file):
            try:
                with open(history_file, 'r') as f:
                    history = json.load(f)
                    if history and len(history) > 0:
                        best_params = history[-1].get('params', None)
            except Exception as e:
                print(f"❌ 读取 {history_file} 出错: {e}")

    # 5. 如果以上都没有，则报错
    if best_params is None:
        raise FileNotFoundError("❌ 未找到任何可用的超参数文件！请确保已完成超参数优化。")

    return best_params

# 效果很好：GraphConv,SAGE,
# 能够进行边特征模型：GATv2Conv,GATConv,NNConv,TransformerConv,GMMConv,GAT

# 示例训练代码（可以放在 train.py 中）
if __name__ == "__main__":
    device = check_device()
    print(f"✅ 当前使用的计算设备: {device}")

    # 设置唯一运行ID，确保文件不会冲突
    import uuid
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    # 打印带有分隔线的训练运行ID
    print("\n" + "="*50)
    print(f"🚀 训练运行ID: {run_id}")
    print("="*50 + "\n")
    
    # 设置数据路径
    load_data_pt = 'data/merged_train.pt'
    
    # 设置默认超参数
    # 参考 training_params.json 配置
    default_params = {
        "ratio": 0.8,                                   # 训练集占比
        "hidden_dim_size": 2,                           # 隐藏层数量 (与hidden_dim长度一致)
        "hidden_dim": [128, 128],                       # 隐藏层大小（与best_hyperparameters.json一致）
        "hidden_dim_0": 128,                            # 第一层隐藏层大小
        "hidden_dim_1": 128,                            # 第二层隐藏层大小
        "graph_type": "SAGE",                           # 图神经网络类型
        "dropout_rate": 0.10660130311840195,            # Dropout率
        "learning_rate": 0.0011428785333126728,         # 学习率
        "batch_size": 64,                               # 批量大小
        "weight_decay": 0.006954945355784035,           # 权重衰减
        "activation": "ReLU",                           # 激活函数
        "num_heads": 1,                                 # 注意力头数（如需其它类型注意力网络可修改）
        "use_skip_connection": False,                   # 是否使用跳跃连接
        "aggregation": "mean",                          # 聚合函数
        "pooling": "add",                               # 池化方法
        "learning_rate_decay": 0.10071132749444714,     # 学习率衰减因子
        # 额外训练参数（非超参数优化部分）
        "num_epochs": 100,                              # 训练轮数
        "learning_rate_min": 1e-5,                      # 最小学习率
        "learning_update_epoch": 5,                     # 学习率更新频率
        "plot_update_epoch": 20,                        # 绘图更新频率
        "do_eps": False,                                # 是否生成EPS图
        "do_barrierz": False,                           # 是否生成势垒图
        "do_Ez": False                                  # 是否生成E-Z图
    }
    
    # 加载最佳超参数
    #best_params = load_best_hyperparameters()
    # 采用默认超参数
    best_params = default_params
    # 如果成功加载了超参数，则更新至默认参数
    if best_params:
        # 更新超参数（确保类型正确）
        for key, value in best_params.items():
            # 忽略以_开头的元数据字段（如_validation_loss）
            if not key.startswith('_'):
                default_params[key] = value
        
        # 特殊处理hidden_dim字段
        if 'hidden_dim_size' in best_params:
            hidden_dim = []
            for i in range(best_params['hidden_dim_size']):
                hidden_dim_key = f'hidden_dim_{i}'
                if hidden_dim_key in best_params:
                    hidden_dim.append(best_params[hidden_dim_key])
            default_params['hidden_dim'] = hidden_dim
        
        print("✅ 使用优化后的超参数进行训练")

    # 打印最终使用的参数
    print("\n" + "="*50)
    print("【训练参数】".center(50))
    print("-"*50)
    for key, value in default_params.items():
        print(f"{key}: {value}")
    print("="*50 + "\n")
    
    # 提取需要的参数
    ratio = default_params['ratio']
    hidden_dim = default_params['hidden_dim']
    num_layers = len(hidden_dim) + 2
    dropout_rate = default_params['dropout_rate']
    num_epochs = default_params['num_epochs']
    learning_rate = default_params['learning_rate']
    learning_rate_decay = default_params['learning_rate_decay']
    learning_rate_min = default_params['learning_rate_min']
    learning_update_epoch = default_params['learning_update_epoch']
    graph_type = default_params['graph_type']
    plot_update_epoch = default_params['plot_update_epoch']
    do_eps = default_params['do_eps']
    do_barrierz = default_params['do_barrierz']
    do_Ez = default_params['do_Ez']
    batch_size = default_params['batch_size']
    weight_decay = default_params['weight_decay']
    activation = default_params['activation']
    num_heads = default_params['num_heads']
    use_skip_connection = default_params['use_skip_connection']
    aggregation = default_params['aggregation']
    pooling = default_params['pooling']
    
    # 早停设置
    early_stopping_patience = 100 #容忍多少个epoch没有改善
    early_stopping_counter = 0 #早停计数器
    best_test_loss = float('inf') #最佳测试集损失
        
    # 加载数据集
    dataset = load_data(load_data_pt, device)
    train_dataset, test_dataset = split_dataset_of_random(dataset, ratio)
    feature_dim, edge_dim = get_dim(train_dataset)
    

    # 创建保存结果的文件夹，确保每个run_id有独立的文件夹
    # 基础目录为 result/training，底下是运行id目录，包含训练参数和各类结果
    base_save_dir = os.path.join('result', 'training', run_id)
    if not os.path.exists(base_save_dir):
        os.makedirs(base_save_dir)
    # 创建各类图片保存的子文件夹
    loss_dir = os.path.join(base_save_dir, 'loss')          # 损失相关：loss.csv, loss.png, loss_merge.png
    predict_dir = os.path.join(base_save_dir, 'predict')    # 预测相关：results.csv, predict.png, predict_merge.png
    eps_dir = os.path.join(base_save_dir, 'eps')            # EPS能量势能面图
    Ez_dir = os.path.join(base_save_dir, 'Ez')              # E-Z关系图
    barrierz_dir = os.path.join(base_save_dir, 'barrierz')  # 势垒图
    model_dir = os.path.join(base_save_dir, 'model')        # 模型文件
    # 创建子文件夹
    for dir_path in [loss_dir, predict_dir, eps_dir, Ez_dir, barrierz_dir, model_dir]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
    
    # 保存训练参数到JSON文件
    training_params = {
        "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        "run_id": run_id,
        "model_type": graph_type,
        "dataset_info": {
            "train_size": len(train_dataset),
            "test_size": len(test_dataset),
            "feature_dim": feature_dim,
            "edge_dim": edge_dim
        },
        "model_architecture": {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout_rate": dropout_rate,
            "activation": activation,
            "num_heads": num_heads,
            "use_skip_connection": use_skip_connection,
            "aggregation": aggregation,
            "pooling": pooling
        },
        "training_params": {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "learning_rate_decay": learning_rate_decay,
            "learning_rate_min": learning_rate_min,
            "learning_update_epoch": learning_update_epoch,
            "num_epochs": num_epochs,
            "early_stopping_patience": early_stopping_patience
        }
    }
    
    # 保存训练参数
    params_file = os.path.join(base_save_dir, 'training_params.json')
    with open(params_file, 'w') as f:
        json.dump(training_params, f, indent=4)
    print(f"✅ 训练参数已保存至: {params_file}")
    

    # 剔除极端数据（输出值<-400）
    original_len = len(dataset)
    dataset = [item for item in dataset if item.y > -400]
    removed_count = original_len - len(dataset)
    print(f"✅ 极端数据剔除：{removed_count}个")
    
    # 打印材料信息有多少个
    info_list = list(set([item.info for item in dataset]))
    #打印总数和每个材料的数量
    print(f"✅ 材料+堆叠总数: {len(info_list)}")
    #for info in info_list:
        # 修复：dataset是列表类型，没有info属性，需要用列表推导式计算每种材料的数量
    #    info_count = len([item for item in dataset if item.info == info])
    #    print(f"{info}: {info_count}")

    # 归一化
    param_file_path = os.path.join("normalize_param.txt")
    if not os.path.exists(param_file_path):
        print("❌ 【归一化参数文件】不存在，开始生成归一化参数文件")
        #加载完整的训练集
        full_train_dataset = load_data("data/merged_train.pt", device)
        generate_normalize_param(train_dataset=full_train_dataset, device=device, param_file=param_file_path)
    else:
        print("✅ 【归一化参数文件】存在，开始加载归一化参数文件")
    # 归一化数据集
    print("✅ 【归一化数据集】开始归一化数据集")
    normalize(train_dataset, test_dataset, device, param_file_path=param_file_path)
    
    # 打印训练信息
    print_data_info_of_fit(train_dataset, test_dataset, feature_dim, edge_dim, hidden_dim, num_layers, graph_type, dropout_rate, learning_rate)
    
    # 根据指定的batch_size或GPU显存调整batch_size
    if batch_size <= 0:
        train_batch_size, test_batch_size = set_batch_size(train_dataset, test_dataset)
    else:
        train_batch_size = min(len(train_dataset), batch_size)
        test_batch_size = min(len(test_dataset), batch_size)
        dataset_batch_size = min(len(dataset), batch_size)
        print(f"📦 训练批次大小: {train_batch_size}")
        print(f"📦 测试批次大小: {test_batch_size}")
        print(f"📦 数据集批次大小: {dataset_batch_size}")
    
    # 加载数据
    train_loader, test_loader, dataset_loader = data_loader(dataset, train_dataset, test_dataset, train_batch_size, test_batch_size,dataset_batch_size)

    # 初始化模型，使用所有优化后的参数
    model = GNN(
        input_dim=feature_dim, 
        edge_dim=edge_dim, 
        hidden_dim=hidden_dim, 
        output_dim=1, 
        num_layers=num_layers, 
        graph_type=graph_type,
        dropout_rate=dropout_rate,
        activation=activation,
        num_heads=num_heads,
        use_skip_connection=use_skip_connection,
        aggregation=aggregation,
        pooling=pooling
    ).to(device)
    
    # 损失函数
    criterion = nn.MSELoss().to(device)
    
    # 优化器 - 使用权重衰减参数
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay) # 创建优化器，使用Adam优化器，学习率learning_rate，权重衰减weight_decay(这是L2正则化的一种形式，用于防止过拟合)
    
    # 添加学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,  #在创建时接收了optimizer作为参数，这建立了它们之间的关联。
        mode='min',  #最小化损失
        factor=learning_rate_decay, # 学习率衰减因子
        patience=learning_update_epoch, #容忍多少个epoch没有改善，超过则降低学习率（默认0.1）
        min_lr=learning_rate_min #最小学习率
    )
    
    # 训练循环
    train_losses = []
    test_losses = []
    print("🚀 开始训练模型...")
    print("="*50)
    print(f"📊 训练集大小: {len(train_dataset)} | 测试集大小: {len(test_dataset)}")
    print(f"⚙️ 模型类型: {graph_type} | 隐藏层: {hidden_dim}")
    print(f"📈 学习率: {learning_rate} | 批次大小: {train_batch_size}")
    print("="*50)
    

    
    # 记时
    start_time = time.time()
    for epoch in range(num_epochs):
        #训练集上的损失
        model.train()
        total_loss = 0 #训练集损失
        train_output = [] #训练集输出
        train_target = [] #训练集目标
        for batch in train_loader:
            # 将batch数据移动到设备
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index,batch.edge_attr, batch.batch)
            loss = criterion(out.squeeze(), batch.y.squeeze())
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            total_loss += loss.item()  # 累加损失
            train_output.append(out.squeeze())
            train_target.append(batch.y.squeeze())
        avg_train_loss = total_loss / len(train_loader)  # 计算平均损失
        train_losses.append(avg_train_loss)
        
        #当最后一个批次只有一个样本时，squeeze()操作可能会导致维度完全消失
        if len(train_output) > 0 and train_output[-1].dim() == 0:
            train_output[-1] = train_output[-1].unsqueeze(0)
        if len(train_target) > 0 and train_target[-1].dim() == 0:
            train_target[-1] = train_target[-1].unsqueeze(0)
        train_output = torch.cat(train_output, dim=0).squeeze().detach().cpu().numpy()  # 修改: 添加 detach() 和 cpu()
        train_target = torch.cat(train_target, dim=0).squeeze().cpu().numpy()  # 修改: 添加 cpu()
        try:
            r2_train = r2_score(train_target, train_output)
        except:
            print(f"❌ 第 {epoch+1} 轮计算训练集R2分数时出错，设置为默认值")
            r2_train = -1  # 设置一个默认值
        #计算mae
        mae_train = np.mean(np.abs(train_output - train_target))
        #计算平均误差率 - 采用更稳健的方法
        # 方法1：使用RMSE（均方根误差）
        rmse_train = np.sqrt(np.mean((train_output - train_target) ** 2))
        # 方法2：使用归一化的平均绝对误差
        # 计算目标值的范围（最大值-最小值）
        train_range = np.max(train_target) - np.min(train_target)
        # 归一化MAE：将MAE除以数据范围，避免除以接近零的数值
        normalized_mae_train = mae_train / (train_range + 1e-10)
        # 转为百分比
        normalized_error_rate_train = normalized_mae_train * 100
        
        #----------------------------------
        # 验证集上的损失
        model.eval()
        total_test_loss = 0 #测试集损失
        test_output = [] #测试集输出
        test_target = [] #测试集目标
        test_batch_count = 0 #测试集批次数量
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index,batch.edge_attr, batch.batch)
                loss = criterion(out.squeeze(), batch.y.squeeze())
                total_test_loss += loss.item()
                test_output.append(out.cpu())
                test_target.append(batch.y.cpu())
                test_batch_count += 1

        # 安全计算平均测试损失
        avg_test_loss = total_test_loss / max(test_batch_count, 1)  # 避免除零错误
        test_losses.append(avg_test_loss)
        
        #当最后一个批次只有一个样本时，squeeze()操作可能会导致维度完全消失
        if len(test_output) > 0 and test_output[-1].dim() == 0:
            test_output[-1] = test_output[-1].unsqueeze(0)
        if len(test_target) > 0 and test_target[-1].dim() == 0:
            test_target[-1] = test_target[-1].unsqueeze(0)
        
        test_output = torch.cat(test_output, dim=0).squeeze().detach().cpu().numpy()  # 修改: 添加 detach() 和 cpu()
        test_target = torch.cat(test_target, dim=0).squeeze().cpu().numpy()  # 修改: 添加 cpu()
        
        #计算测试集误差率 - 使用更稳健的方法
        #计算mae
        mae_test = np.mean(np.abs(test_output - test_target))
        # 方法1：使用RMSE（均方根误差）
        rmse_test = np.sqrt(np.mean((test_output - test_target) ** 2))
        # 方法2：使用归一化的平均绝对误差
        # 计算目标值的范围
        test_range = np.max(test_target) - np.min(test_target)
        # 归一化MAE：将MAE除以数据范围
        normalized_mae_test = mae_test / (test_range + 1e-10)
        # 转为百分比
        normalized_error_rate_test = normalized_mae_test * 100
        
        #----------------------------------
        print("="*70)
        print(f"📊 轮次: {epoch+1}/{num_epochs}")
        print(f"📉 损失值 - 训练集: {avg_train_loss:.6f} | 测试集: {avg_test_loss:.6f}")
        print(f"🔍 RMSE  - 训练集: {rmse_train:.4f} | 测试集: {rmse_test:.4f}")
        print(f"📏 MAE   - 训练集: {mae_train:.4f} | 测试集: {mae_test:.4f}")
        print(f"📊 归一化误差率 - 训练集: {normalized_error_rate_train:.2f}% | 测试集: {normalized_error_rate_test:.2f}%")
        print("="*70)
        if epoch<=0:
            continue
        else:
            #----------------------------------
            #计算r2
            try:
                r2_test = r2_score(test_target, test_output)
            except:
                print(f"❌ 第 {epoch+1} 轮计算测试集R2分数时出错，设置为默认值")
                r2_test = -1  # 设置一个默认值
            #计算mae
            mae_test = np.mean(np.abs(test_output - test_target))
            
            #网络结构名称
            structure_name = ''
            for i,hidden in enumerate(hidden_dim):
                structure_name += str(hidden)
                if i != len(hidden_dim)-1:
                    structure_name += '_'
            #特征数
            #feature_name = 'fn_'+str(feature_dim)
            # 绘制损失曲线 - 保存到 loss 文件夹
            file_name = f'loss.png'
            plot_loss_subplot(train_losses, test_losses, graph_type, epoch, save_path=loss_dir, file_name=file_name)
            
            file_name = f'loss_merge.png'
            plot_loss_predict_merge(train_losses, test_losses, graph_type, epoch, save_path=loss_dir, file_name=file_name)

            # 绘制预测曲线 - 保存到 predict 文件夹
            file_name = f'predict.png'
            plot_predict_subplot(train_target, train_output, test_target, test_output, graph_type, epoch, r2_train, mae_train, r2_test, mae_test, save_path=predict_dir, file_name=file_name)
            
            file_name = f'predict_merge.png'
            plot_predict_merge(train_target, train_output, test_target, test_output, graph_type, r2_train, mae_train, r2_test, mae_test, save_path=predict_dir, file_name=file_name) 
            
            # 作图 预测结果
            if (epoch+1)%plot_update_epoch==0:
                results = []
                for batch in dataset_loader:
                    predict = model(batch.x, batch.edge_index,batch.edge_attr, batch.batch)
                    true_values = batch.y.squeeze()
                    for i in range(len(predict)):
                        predicted_value = predict[i].item()  # 使用 item() 获取标量值
                        true_value = true_values[i].item()  # 使用 item() 获取标量值
                        info = batch.info[i]  # 获取 info 标签
                        dx = batch.dx[i].item()      # 获取 dx 值
                        dy = batch.dy[i].item()      # 获取 dy 值
                        dz = batch.dz[i].item()      # 获取 dz 值
                        results.append([info, dx, dy, dz, predicted_value, true_value])
                # 定义 CSV 文件的列名
                columns = ['info','dx','dy','dz','predict','true']
                save_file_name = f'results_{epoch+1}.csv'
                # 保存结果到 CSV 文件 - 保存到 predict 文件夹
                results_file_path = os.path.join(predict_dir, save_file_name)
                pd.DataFrame(results, columns=columns).to_csv(results_file_path, index=False)
                
                # 删除前一次CSV(-plot_update_epoch) - 保持predict文件夹整洁
                if epoch > plot_update_epoch:
                    old_file_name = f'results_{epoch-plot_update_epoch+1}.csv'
                    old_file_path = os.path.join(predict_dir, old_file_name)
                    if os.path.exists(old_file_path):
                        os.remove(old_file_path)
                
                # 读取结果
                df = pd.read_csv(results_file_path)
                
                #作图 势垒 - 使用新的文件夹路径
                if do_barrierz:
                    #按照info分组，每个组画一个图
                    for info in df['info'].unique():
                        # 获取该材料的所有dz层
                        material_dz_values = df[df['info'] == info]['dz'].unique()
                        
                        # 检查该材料是否有足够的dz层数据点
                        if len(material_dz_values) < 2:  # 需要至少两个不同的dz值
                            print(f"❌ 警告: 材料 {info} 的数据点不足，跳过势垒图绘制")
                            continue
                            
                        file_name = f'barrier_z_{info}.png'
                        try:
                            plot_barrierz_subplot(df, info=info, epoch=epoch, save_path=barrierz_dir, file_name=file_name)
                            print(f"✅ 势垒图绘制成功: {info}")
                        except Exception as e:
                            print(f"❌ 势垒图绘制失败: {info} - 错误: {str(e)}")
                    print(f'✅ 势垒: epoch_{epoch+1} 绘制完成!')
                    
                #作图 E-Z - 使用新的文件夹路径
                if do_Ez:
                    #按照info分组，每个组画一个图
                    for info in df['info'].unique():
                        # 确认该材料有dx=0, dy=0的数据点
                        ez_data = df[(df['info'] == info) & (df['dx'] == 0) & (df['dy'] == 0)]
                        if len(ez_data) < 3:  # 至少需要3个点才能绘制有意义的曲线
                            print(f"警告: 材料 {info} 的E-Z数据点不足，跳过E-Z图绘制")
                            continue
                            
                        file_name = f'E_dz_{info}.png'
                        try:
                            plot_Ez_subplot(df, info, epoch, save_path=Ez_dir, file_name=file_name)
                            print(f"✅ E-Z图绘制成功: {info}")
                        except Exception as e:
                            print(f"❌ E-Z图绘制失败: {info} - 错误: {str(e)}")
                    print(f'✅ E-Z: epoch_{epoch+1} 绘制完成!')
                # 作图 EPS - 使用新的文件夹路径
                if do_eps:
                    # 作EPS图和势垒误差图
                    # 按照info分组，每个材料画所有dz值的图
                    for info in df['info'].unique():
                        file_name = f'eps_{info}.png'
                        try:
                            # 使用all_dz=True自动遍历该材料的所有dz层
                            barrier_dict = plot_eps_subplot(df, info=info, epoch=epoch, 
                                                          save_path=eps_dir, file_name=file_name, 
                                                          all_dz=False)
                            print(f"✅ 材料 {info} 的所有可用层EPS图绘制完成")
                        except Exception as e:
                            print(f"❌ 材料 {info} EPS图绘制失败: {str(e)}")
                    print(f'✅ EPS: epoch_{epoch+1} 绘制完成!')                    
                    
            # 保存每次迭代的模型和参数
            # 保存模型
            model_file_name = f'model_{epoch+1}.pt'
            torch.save(model.state_dict(), f'{model_dir}/{model_file_name}')
            
            # 保存当前参数
            params_to_save = {
                "hidden_dim_size": len(hidden_dim),
                "graph_type": graph_type,
                "dropout_rate": dropout_rate,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "weight_decay": weight_decay,
                "activation": activation,
                "num_heads": num_heads,
                "use_skip_connection": use_skip_connection,
                "aggregation": aggregation,
                "pooling": pooling,
                "learning_rate_decay": learning_rate_decay,
                "_current_epoch": epoch + 1,
                "_train_loss": avg_train_loss,
                "_test_loss": avg_test_loss,
                "_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            
            # 添加hidden_dim参数
            for i, dim in enumerate(hidden_dim):
                params_to_save[f"hidden_dim_{i}"] = dim
            
            # 保存参数到JSON
            params_file_name = f'params_{epoch+1}.json'
            with open(f'{model_dir}/{params_file_name}', 'w') as f:
                json.dump(params_to_save, f, indent=4)
            
            # 删除前一次的文件
            if epoch > 1:
                old_model_file = f'{model_dir}/model_{epoch}.pt'
                old_params_file = f'{model_dir}/params_{epoch}.json'
                
                for old_file in [old_model_file, old_params_file]:
                    if os.path.exists(old_file):
                        os.remove(old_file)
            
            print(f"✅ 第 {epoch+1}/{num_epochs} 轮模型和参数保存完成!")
        
        # 早停检查
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            early_stopping_counter = 0
            
            # 保存最佳模型和参数
            # 保存最佳模型
            best_model_name = f'best_model.pt'
            torch.save(model.state_dict(), f'{model_dir}/{best_model_name}')
            
            # 保存最佳参数
            best_params = params_to_save.copy()
            best_params["_best_test_loss"] = best_test_loss
            best_params["_best_epoch"] = epoch + 1
            
            best_params_name = f'best_params.json'
            with open(f'{model_dir}/{best_params_name}', 'w') as f:
                json.dump(best_params, f, indent=4)
                
            print(f"✅ 发现新的最佳模型! 测试损失: {best_test_loss:.6f}")
        else:
            early_stopping_counter += 1
            print(f"⏳ 早停计数器: {early_stopping_counter}/{early_stopping_patience}")
        
        if early_stopping_counter >= early_stopping_patience:
            print(f"❌ 早停触发! {early_stopping_patience} 轮没有改善")
            break
        
        # 验证完成后更新学习率
        scheduler.step(avg_test_loss)
        # 打印当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        print(f"✅ 当前学习率: {current_lr}")
        # 当调用scheduler.step(avg_test_loss)时，scheduler会：
        # 记录当前的验证损失值
        # 判断是否满足学习率调整条件
        # 如果满足条件，直接修改optimizer中的学习率参数
    #循环全部结束，保存最终模型和参数
    
    # 保存最终模型
    final_model_name = f'final_model.pt'
    torch.save(model.state_dict(), f'{model_dir}/{final_model_name}')
    
    # 保存最终参数
    final_params = params_to_save.copy()
    final_params["_final_epoch"] = num_epochs
    final_params["_final_test_loss"] = avg_test_loss
    final_params["_training_duration"] = f"{time.time() - start_time:.2f} seconds"
    
    final_params_name = f'final_params.json'
    with open(f'{model_dir}/{final_params_name}', 'w') as f:
        json.dump(final_params, f, indent=4)
    # 保存loss数据到CSV文件，方便后期重新作图
    # CSV格式：第一列是epoch，第二列是train_loss，第三列是test_loss
    columns = ['epoch', 'train_loss', 'test_loss']
    data = [[epoch+1, train_loss, test_loss] for epoch, train_loss, test_loss in zip(range(num_epochs), train_losses, test_losses)]
    df = pd.DataFrame(data, columns=columns)
    loss_csv_path = os.path.join(loss_dir, 'loss.csv')
    df.to_csv(loss_csv_path, index=False)
    print(f"✅ 损失数据已保存至: {loss_csv_path}")
    
    print("✅ 模型和参数保存完成!")
    print("="*50)
    print(f"📊 最终模型: {final_model_name}")
    print(f"📝 最终参数: {final_params_name}")
    print(f"⏱️ 训练用时: {final_params['_training_duration']}")
    print(f"📉 最终损失: {final_params['_final_test_loss']:.6f}")
    print("="*50)



