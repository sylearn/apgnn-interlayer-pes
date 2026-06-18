import os
import time
import torch
import json
import glob 
import sys
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import random
import uuid
import datetime
import pandas as pd
from utils import plot_loss_subplot,plot_predict_subplot,plot_loss_predict_merge,plot_predict_merge,check_path,check_device,get_dim,load_data,plot_eps_subplot,plot_Ez_subplot,plot_barrierz_subplot
from GNN_Model import GNN,normalize
"""
TODO:
    重构逻辑                        
    1. 先加载模型超参数
    2. 加载模型
    3. 加载数据集
"""

def print_data_info_of_fine_tune(train_dataset,test_dataset,fine_tune_size,hidden_dim,num_layers,num_epochs,graph_type,feature_dim,edge_dim,dropout_rate,learning_rate):
    print("📊 ====== 模型训练配置信息 ====== 📊")
    print("🔢 训练集大小: ", len(train_dataset))
    print("🧪 测试集大小: ", len(test_dataset)) 
    print("🔄 微调数据大小(加入到训练集): ", fine_tune_size)
    print("🧠 网络结构: ", hidden_dim)
    print("🔍 网络层数: ", num_layers)
    print("🔁 训练轮数: ", num_epochs)
    print("📈 图类型: ", graph_type)
    print("⚙️ 特征维度: ", feature_dim)
    print("🔗 边维度: ", edge_dim)
    print("💧 dropout率: ", dropout_rate)
    print("📉 学习率: ", learning_rate)
    print("✨" + "="*30 + "✨")

def data_loader(dataset: torch.utils.data.Dataset, train_dataset: torch.utils.data.Dataset, test_dataset: torch.utils.data.Dataset, batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    数据加载器
    
    参数:
        dataset: 数据集
        train_dataset: 训练数据集
        test_dataset: 测试数据集
        batch_size: 批量大小
    
    返回:
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        dataset_loader: 数据集加载器
    """
    # 确保batch_size不大于数据集大小
    train_batch_size = min(batch_size, len(train_dataset))
    test_batch_size = min(batch_size, len(test_dataset))
    dataset_batch_size = min(batch_size, len(dataset))
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, drop_last=False)
    # 创建测试数据加载器
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False, drop_last=False)
    # 创建数据集加载器
    dataset_loader = DataLoader(dataset, batch_size=dataset_batch_size, shuffle=False, drop_last=False)
    return train_loader, test_loader, dataset_loader

def split_dataset_of_fine_tune_random(test_dataset_original: torch.utils.data.Dataset, fine_tune_size: int = 100, seed: int = 42, sampling_method: str = 'random') -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """
    从测试数据集中选择fine_tune_size个数据进行微调
    
    参数:
        test_dataset_original: 原始测试数据集
        fine_tune_size: 微调数据大小
        seed: 随机种子
        sampling_method: 抽样方法，可选 'random'(随机抽样) 或 'uniform'(等距离抽样)
    
    返回:
        train_samples: 训练样本列表
        test_samples: 测试样本列表
    """
    # 确保fine_tune_size不超过数据集大小
    fine_tune_size = min(fine_tune_size, len(test_dataset_original))
    
    if sampling_method == 'random':
        # 随机抽样
        random.seed(seed)
        selected_indices = random.sample(range(len(test_dataset_original)), fine_tune_size)
    elif sampling_method == 'uniform':
        # 等距离抽样
        # 首先获取所有样本的y值（标签）
        y_values = []
        for i in range(len(test_dataset_original)):
            y_values.append(test_dataset_original[i].y.item())
        
        # 根据y值排序并获取排序后的索引
        sorted_indices = sorted(range(len(y_values)), key=lambda i: y_values[i])
        
        # 等距离选择样本
        interval = len(sorted_indices) / fine_tune_size
        selected_indices = []
        for i in range(fine_tune_size):
            # 从每个区间中选择中间位置的样本
            idx = int(i * interval + interval / 2)
            # 确保索引在有效范围内
            idx = min(idx, len(sorted_indices) - 1)
            selected_indices.append(sorted_indices[idx])
    else:
        raise ValueError(f"不支持的抽样方法: {sampling_method}，请使用 'random' 或 'uniform'")
    
    # 构建训练集
    train_samples = [test_dataset_original[i] for i in selected_indices]
    
    # 将测试集中与训练集重复的数据删除
    test_indices = list(set(range(len(test_dataset_original))) - set(selected_indices))
    test_samples = [test_dataset_original[i] for i in test_indices]
    
    return train_samples, test_samples

def load_best_params(model_path: str = None) -> dict:
    """
    加载最佳超参数
    
    参数:
        model_path: 加载参数的目录
    
    返回:
        default_params: 默认超参数
    """
    # 设置默认参数
    default_params = {
        "ratio": 0.8,                                   # 训练集占比
        "hidden_dim_size": 2,                           # 隐藏层数量 (与hidden_dim长度一致)
        "hidden_dim": [128, 96],                        # 隐藏层大小
        "hidden_dim_0": 128,                            # 第一层隐藏层大小
        "hidden_dim_1": 96,                             # 第二层隐藏层大小
        "graph_type": "SAGE",                           # 图神经网络类型
        "dropout_rate": 0.11180246399506999,            # Dropout率
        "learning_rate": 0.004429616138482195,          # 学习率
        "batch_size": 128,                              # 批量大小
        "weight_decay": 0.0005909557979854045,          # 权重衰减
        "activation": "LeakyReLU",                      # 激活函数
        "num_heads": 1,                                 # 注意力头数
        "use_skip_connection": False,                   # 是否使用跳跃连接
        "aggregation": "mean",                          # 聚合函数
        "pooling": "add",                               # 池化方法
        "learning_rate_decay": 0.222421467625078,       # 学习率衰减因子
        # 额外训练参数（非超参数优化部分）
        "num_epochs": 100,                              # 训练轮数，对比不需要那么多轮数
        "learning_rate_min": 1e-5,                      # 最小学习率
        "learning_update_epoch": 5,                     # 学习率更新频率
        "plot_update_epoch": 20,                        # 绘图更新频率
        "do_eps": False,                                 # 是否生成EPS图
        "do_barrierz": False,                            # 是否生成势垒图
        "do_Ez": False                                   # 是否生成E-Z图
    }
    if model_path and os.path.exists(model_path):
        param_files = []
        # 1. 首先查找best参数文件
        best_params_pattern = os.path.join(model_path, "best_params.json")
        if os.path.exists(best_params_pattern):
            param_files.append(best_params_pattern)
            
        # 2. 如果没有best文件，查找final参数文件
        if not param_files:
            final_params_pattern = os.path.join(model_path, "final_params.json")
            if os.path.exists(final_params_pattern):
                param_files.append(final_params_pattern)
            
        # 3. 如果还是没有，查找最新的常规参数文件
        if not param_files:
            regular_params_pattern = os.path.join(model_path, "params_*.json")
            if os.path.exists(regular_params_pattern):
                param_files.append(regular_params_pattern)

        # 如果找到参数文件，使用前面找到的第一个参数文件
        if param_files:
            # 获取最新的参数文件
            profile_file = param_files[0]
            try:
                with open(profile_file, 'r') as f:
                    loaded_params = json.load(f)
                print(f"从模型目录加载参数文件成功: {profile_file}")
                
                # 更新参数（忽略元数据字段）
                for key, value in loaded_params.items():
                    if not key.startswith('_'):
                        default_params[key] = value
                
                # 特殊处理hidden_dim字段
                if 'hidden_dim_size' in loaded_params:
                    hidden_dim = []
                    for i in range(loaded_params['hidden_dim_size']):
                        hidden_dim_key = f"hidden_dim_{i}"
                        if hidden_dim_key in loaded_params:
                            hidden_dim.append(loaded_params[hidden_dim_key])
                    default_params['hidden_dim'] = hidden_dim
                
                print("使用已保存的模型参数")
                return default_params
                
            except Exception as e:
                print(f"读取参数文件出错: {e}")
    
    param_files = [f for f in param_files if f] 
    
    for param_file in param_files:
        if os.path.exists(param_file):
            try:
                with open(param_file, 'r') as f:
                    best_params = json.load(f)
                print(f"加载超参数优化文件成功: {param_file}")
                
                # 更新参数
                for key, value in best_params.items():
                    if not key.startswith('_'):
                        default_params[key] = value
                
                # 特殊处理hidden_dim字段
                if 'hidden_dim_size' in best_params:
                    hidden_dim = []
                    for i in range(best_params['hidden_dim_size']):
                        hidden_dim_key = f"hidden_dim_{i}"
                        if hidden_dim_key in best_params:
                            hidden_dim.append(best_params[hidden_dim_key])
                    default_params['hidden_dim'] = hidden_dim
                
                print("使用优化后的超参数")
                return default_params
                
            except Exception as e:
                print(f"读取优化参数文件出错: {e}")
    
    print("未找到任何参数文件，退出[0] or 使用默认参数[1]?")
    choice = input("请输入:")
    if choice == '0':
        exit(1)
    else:
        return default_params

def find_pretrained_model(train_model_path: str) -> str:
    """
    查找预训练模型文件  
    
    参数:
        model_path: 训练模型路径
    
    返回:
        model_param_path: 模型参数路径
    """
    if not os.path.exists(train_model_path):
        print(f"【错误】未找到预训练模型目录: {train_model_path}")
        exit(1)
    
    # 查找目录下的所有pt文件
    model_files = glob.glob(f'{train_model_path}/*.pt')
    
    if not model_files:
        print(f"【错误】在目录 {train_model_path} 中未找到任何模型文件")
        exit(1)
    
    # 优先选择final开头的文件
    final_models = [f for f in model_files if os.path.basename(f).startswith('final')]
    if final_models:
        model_param_path = final_models[0]
        print(f"找到final模型: {model_param_path}")
    else:
        # 如果没有final模型，再查找best开头的文件
        best_models = [f for f in model_files if os.path.basename(f).startswith('best')]
        if best_models:
            model_param_path = best_models[0]
            print(f"未找到final模型，使用best模型: {model_param_path}")
        else:
            # 如果final和best都没有，则使用第一个找到的模型文件
            model_param_path = model_files[0]
            print(f"未找到final或best模型，使用替代模型: {model_param_path}")
    
    return model_param_path

def save_results(model: torch.nn.Module, test_loader_original: DataLoader, model_path: str, epoch: int, plot_update_epoch: int, columns: list[str] = ['info','dx','dy','dz','predict','true']) -> str:
    """
    保存预测结果到CSV文件
    
    参数:
        model: 模型
        test_loader_original: 测试数据加载器
        model_path: 模型路径
        epoch: 当前轮数
        plot_update_epoch: 绘图更新轮数
        columns: 列名
    
    返回:
        results_path: 结果路径
    """
    results = []
    with torch.no_grad():
        for batch in test_loader_original:
            predict = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).squeeze()
            true_values = batch.y.squeeze()
            for i in range(len(predict)):
                predicted_value = predict[i].item()
                true_value = true_values[i].item()
                info = batch.info[i]
                dx = batch.dx[i].item()
                dy = batch.dy[i].item()
                dz = batch.dz[i].item()
                results.append([info, dx, dy, dz, predicted_value, true_value])
    
    # 保存结果到CSV
    results_path = f'{model_path}/TL_results_{epoch+1}.csv'
    pd.DataFrame(results, columns=columns).to_csv(results_path, index=False)
    
    # 删除前一次CSV
    if epoch > plot_update_epoch:
        old_results_path = f'{model_path}/TL_results_{epoch-plot_update_epoch+1}.csv'
        if os.path.exists(old_results_path):
            os.remove(old_results_path)
    
    return results_path

def generate_plots(df: pd.DataFrame, epoch: int, do_eps: bool, do_barrierz: bool, do_Ez: bool, img_eps_path: str, img_barrierz_path: str, img_Ez_path: str):
    """
    根据结果生成各类图表
    
    参数:
        df: 结果数据框
        epoch: 当前轮数
        do_eps: 是否生成EPS图
        do_barrierz: 是否生成势垒图
        do_Ez: 是否生成E-Z图
        img_eps_path: EPS图路径
        img_barrierz_path: 势垒图路径
        img_Ez_path: E-Z图路径
    """
    # 作EPS图
    if do_eps:
        for info in df['info'].unique():
            file_name = f'eps_{info}.png'
            try:
                # 使用all_dz=True自动遍历该材料的所有dz层
                barrier_dict = plot_eps_subplot(
                    df, info=info, epoch=epoch,
                    save_path=img_eps_path,
                    file_name=file_name,
                    all_dz=True
                )
                print(f"材料 {info} 的所有可用层EPS图绘制完成")
            except Exception as e:
                print(f"材料 {info} EPS图绘制失败: {str(e)}")
        print(f'EPS: epoch_{epoch+1} 绘制完成!')
    
    # 作势能面图
    if do_barrierz:
        for info in df['info'].unique():
            file_name = f'barrier_z_{info}.png'
            try:
                _,dz_array,true_barrier_array,pre_barrier_array = plot_barrierz_subplot(
                    df, info=info, epoch=epoch,
                    save_path=img_barrierz_path,
                    file_name=file_name
                )
                print(f"✅ 材料 {info} 的势垒图绘制完成")
            except Exception as e:
                print(f"⚠️ 材料 {info} 的势垒图绘制失败: {str(e)}")
                # 确保变量存在，避免后续引用错误
                dz_array = df[df['info'] == info]['dz'].unique()
                df_info = df[df['info'] == info]
                true_barrier_array = []
                pre_barrier_array = []
                for dz in dz_array:
                    df_dz = df_info[df_info['dz'] == dz]
                    if len(df_dz) > 0:
                        true_barrier = np.nanmax(df_dz['true']) - np.nanmin(df_dz['true'])
                        pre_barrier = np.nanmax(df_dz['predict']) - np.nanmin(df_dz['predict'])
                        true_barrier_array.append(true_barrier)
                        pre_barrier_array.append(pre_barrier)
            print(f'✅ 势垒: epoch_{epoch+1} 绘制完成!')
    
    # 作E-Z图
    if do_Ez:
        for info in df['info'].unique():
            file_name = f'E_dz_{info}.png'
            try:
                _,dz_array,true_Ez_array,pre_Ez_array = plot_Ez_subplot(
                    df, info, epoch,
                    save_path=img_Ez_path,
                    file_name=file_name
                )
                print(f"✅ 材料 {info} 的E-Z图绘制完成")
            except Exception as e:
                print(f"⚠️ 材料 {info} 的E-Z图绘制失败: {str(e)}")
                # 确保变量存在，避免后续引用错误
                dz_array = df[df['info'] == info]['dz'].unique()
                true_Ez_array = df[df['info'] == info]['true'].values
                pre_Ez_array = df[df['info'] == info]['predict'].values
            print(f'✅ E-Z: epoch_{epoch+1} 绘制完成!')

def get_structure_name(hidden_dim: list[int]) -> str:
    """根据隐藏层维度生成结构名称"""
    structure_name = ''
    for i, hidden in enumerate(hidden_dim):
        structure_name += str(hidden)
        if i != len(hidden_dim) - 1:
            structure_name += '_'
    return structure_name

def train_epoch(model: torch.nn.Module, optimizer: torch.optim.Optimizer, train_loader: DataLoader, criterion: torch.nn.Module, device: torch.device) -> tuple[float, list[float], list[float], float, float, float, float]:
    """训练单个epoch
    
    参数:
        model: 模型
        optimizer: 优化器
        train_loader: 训练数据加载器
        criterion: 损失函数
        device: 设备
    
    返回:
        avg_train_loss: 平均训练损失
        train_output: 训练输出
        train_target: 训练目标
        r2_train: R2得分
        mae_train: 平均绝对误差
        rmse_train: 均方根误差
        normalized_error_rate_train: 归一化误差率
    """
    model.train()
    total_loss = 0
    train_output = []
    train_target = []
    
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        loss = criterion(out.squeeze(), batch.y.squeeze())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        train_output.append(out.squeeze())
        train_target.append(batch.y.squeeze())
    
    avg_train_loss = total_loss / len(train_loader)
    #当最后一个批次只有一个样本时，squeeze()操作可能会导致维度完全消失，需要恢复维度
    if len(train_output) > 0 and train_output[-1].dim() == 0:
        train_output[-1] = train_output[-1].unsqueeze(0)
    if len(train_target) > 0 and train_target[-1].dim() == 0:
        train_target[-1] = train_target[-1].unsqueeze(0)
    train_output = torch.cat(train_output, dim=0).squeeze().detach().cpu().numpy()
    train_target = torch.cat(train_target, dim=0).squeeze().cpu().numpy()
    
    r2_train = r2_score(train_target, train_output)
    mae_train = np.mean(np.abs(train_output - train_target))
    
    # 计算平均误差率 - 采用更稳健的方法
    # 方法1：使用RMSE（均方根误差）
    rmse_train = np.sqrt(np.mean((train_output - train_target) ** 2))
    # 方法2：使用归一化的平均绝对误差
    # 计算目标值的范围（最大值-最小值）
    train_range = np.max(train_target) - np.min(train_target)
    # 归一化MAE：将MAE除以数据范围，避免除以接近零的数值
    normalized_mae_train = mae_train / (train_range + 1e-10)
    # 转为百分比
    normalized_error_rate_train = normalized_mae_train * 100
    
    return avg_train_loss, train_output, train_target, r2_train, mae_train, rmse_train, normalized_error_rate_train

def evaluate_model(model: torch.nn.Module, test_loader: DataLoader, criterion: torch.nn.Module, device: torch.device) -> tuple[float, list[float], list[float], float, float, float, float]:
    """评估模型

    参数:
        model: 模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 设备
    
    返回:
        avg_test_loss: 平均测试损失
        test_output: 测试输出
        test_target: 测试目标
        r2_test: R2得分
        mae_test: 平均绝对误差
        rmse_test: 均方根误差
        normalized_error_rate_test: 归一化误差率
    """
    model.eval()
    total_test_loss = 0
    test_output = []
    test_target = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = criterion(out.squeeze(), batch.y.squeeze())
            total_test_loss += loss.item()
            test_output.append(out.cpu())
            test_target.append(batch.y.cpu())
    
    avg_test_loss = total_test_loss / len(test_loader)
    #当最后一个批次只有一个样本时，squeeze()操作可能会导致维度完全消失，需要恢复维度
    if len(test_output) > 0 and test_output[-1].dim() == 0:
        test_output[-1] = test_output[-1].unsqueeze(0)
    if len(test_target) > 0 and test_target[-1].dim() == 0:
        test_target[-1] = test_target[-1].unsqueeze(0)
    test_output = torch.cat(test_output, dim=0).squeeze().detach().cpu().numpy()
    test_target = torch.cat(test_target, dim=0).squeeze().cpu().numpy()
    
    r2_test = r2_score(test_target, test_output)
    mae_test = np.mean(np.abs(test_output - test_target))
    
    # 计算测试集误差率 - 使用更稳健的方法
    # 方法1：使用RMSE（均方根误差）
    rmse_test = np.sqrt(np.mean((test_output - test_target) ** 2))
    # 方法2：使用归一化的平均绝对误差
    # 计算目标值的范围
    test_range = np.max(test_target) - np.min(test_target)
    # 归一化MAE：将MAE除以数据范围
    normalized_mae_test = mae_test / (test_range + 1e-10)
    # 转为百分比
    normalized_error_rate_test = normalized_mae_test * 100
    
    return avg_test_loss, test_output, test_target, r2_test, mae_test, rmse_test, normalized_error_rate_test
    
def print_train_params(params: dict, title: str = "迁移学习参数"):
    """打印参数信息，美观格式化输出
    
    参数:
        params: 参数
        title: 标题
    """
    print("\n" + "="*50)
    print(f"【{title}】")
    print("-"*50)
    for key, value in params.items():
        print(f"{key}: {value}")
    print("="*50 + "\n")

if __name__ == "__main__":
    # 设置数据路径
    if os.name == 'nt':
        load_data_pt = 'data/merged_test_filtered.pt'
    else:
        load_data_pt = 'data/merged_test_filtered.pt'
    print(f"✅ 使用数据集: {load_data_pt}")
    # 随机种子
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    train_base_path = os.path.join('result', 'training')
    # 获取train_base_path下的所有文件夹
    #train_run_ids = [f for f in os.listdir(train_base_path) if os.path.isdir(os.path.join(train_base_path, f))]
    train_run_id='20250429_172947_c84196df'
    print(f"✅ 使用训练模型ID: {train_run_id}")
    # 加载参数(训练集参数)
    train_model_path = os.path.join(train_base_path,train_run_id, 'model')
    if not train_model_path:
        raise FileNotFoundError(f"找不到包含ID为 {train_run_id} 的模型路径")
    # 使用找到的第一个匹配路径
    params = load_best_params(model_path=train_model_path)
    #print(f"✅ 找到模型路径: {train_model_path}")
    print(f"✅ 加载训练模型ID: {train_run_id}")
    # 打印最终使用的参数
    print_train_params(params)    

    # 设置唯一运行ID，确保文件不会冲突
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    base_path = os.path.join('result', 'transfer', run_id)
    
    # 创建各类图片和数据保存的子文件夹
    loss_dir = os.path.join(base_path, 'loss')
    comparison_dir = os.path.join(base_path, 'comparison')  # 对比图专用文件夹
    data_dir = os.path.join(base_path, 'data')  # 原始数据保存文件夹
    model_dir = os.path.join(base_path, 'model')  # 模型保存文件夹（如果需要）
    #eps_dir = os.path.join(base_path, 'eps')
    #Ez_dir = os.path.join(base_path, 'Ez')
    #barrierz_dir = os.path.join(base_path, 'barrierz')
    
    # 创建所有必要的子文件夹
    for dir_path in [loss_dir, comparison_dir, data_dir, model_dir]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)

    # 创建带有运行ID的文件和目录名称
    if not os.path.exists(base_path):
        os.makedirs(base_path)
    print(f"🚀 加载训练模型ID: {train_run_id}")
    print(f"🚀 当前迁移学习运行ID: {run_id}")
    
    # 提取需要的参数
    # 关键参数: 微调数据集大小
    fine_tune_size = params.get('fine_tune_size', 100)  # 默认值为100
    # 是否冻结前几层
    freeze_layers = params.get('freeze_layers', False)  # 默认值为False
    # 模型参数
    hidden_dim = params['hidden_dim'] # 隐藏层维度
    num_layers = len(hidden_dim) + 2 # 层数
    graph_type = params['graph_type'] # 图类型
    dropout_rate = params['dropout_rate'] # 丢弃率
    learning_rate = params['learning_rate']*1 # 学习率
    batch_size = params['batch_size'] # 批次大小
    weight_decay = params['weight_decay'] # 权重衰减
    activation = params['activation'] # 激活函数
    num_heads = params['num_heads'] # 注意力头数
    use_skip_connection = params['use_skip_connection'] # 是否使用跳跃连接
    aggregation = params['aggregation'] # 聚合函数
    pooling = params['pooling'] # 池化方法
    learning_rate_decay = params['learning_rate_decay'] # 学习率衰减
    
    # 额外训练参数
    num_epochs = params['num_epochs'] # 训练轮数
    learning_rate_min = params['learning_rate_min'] # 最小学习率
    learning_update_epoch = params['learning_update_epoch'] # 学习率更新轮数
    plot_update_epoch = params['plot_update_epoch'] # 绘图更新轮数
    do_eps = params['do_eps'] # 是否绘制EPS图
    do_barrierz = params['do_barrierz'] # 是否绘制势垒图
    do_Ez = params['do_Ez'] # 是否绘制E-Z图
    # 检查是否用cuda
    device = check_device()
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ 当前使用的计算设备: {device}")
    # 是否使用预训练模型
    #use_pretrained_model = params.get('use_pretrained_model', False)  # 默认值为False
    #use_pretrained_model = [False,True] # 是否使用预训练模型
    is_use_pretrained_model = [True,False] # 是否使用预训练模型
    # 读取数据
    test_dataset_original = load_data(load_data_pt, device)
    feature_dim, edge_dim = get_dim(test_dataset_original)

    #特征归一化
    param_file_path = os.path.join("normalize_param.txt")

    if os.path.exists(param_file_path):
        print(f"✅ 归一化参数文件存在，使用标准归一化参数")
        normalize(test_dataset_original,None,device, param_file_path=param_file_path)
    else:
        print(f"⚠️ 归一化参数文件不存在，使用默认归一化") 
        normalize(test_dataset_original,None,device)

    # 保存实验配置参数到data文件夹
    experiment_config = {
        'run_id': run_id,
        'timestamp': timestamp,
        'train_model_id': train_run_id,
        'data_file': load_data_pt,
        'seed': seed,
        'params': params,
        'is_use_pretrained_model': is_use_pretrained_model,
        'device': str(device)
    }
    with open(os.path.join(data_dir, 'experiment_config.json'), 'w', encoding='utf-8') as f:
        json.dump(experiment_config, f, indent=4, ensure_ascii=False)
    print(f"✅ 实验配置已保存至: {os.path.join(data_dir, 'experiment_config.json')}")

    # 查看info有哪几个（不重复）
    info_list = list(set([item.info for item in test_dataset_original]))
    info_select = info_list
    failed_info = []
    #info_select排序
    info_select.sort()
    # 创建一个列表来保存每个材料的测试结果
    results_pretrained = []
    results_random = []
    count=0
    for info in tqdm(info_select, desc="处理材料"):
        count+=1
        print(f"🔍 处理材料: {info}，第{count}个")
        # 筛选该材料进行微调
        test_dataset_selected = [item for item in test_dataset_original if item.info == info]
        # 计算数据集大小
        data_size = len(test_dataset_selected)
        if data_size < fine_tune_size:
            print(f"⚠️ {info} 数据集大小不足: {data_size}<{fine_tune_size}，无法进行微调，请调整fine_tune_size")
            failed_info.append({'info': info, 'data_size': data_size})
            continue
        # 微调数据划分（训练集和测试集）
        train_dataset, test_dataset = split_dataset_of_fine_tune_random(test_dataset_selected, fine_tune_size=fine_tune_size, seed=seed, sampling_method='uniform')
        # 打印数据信息
        print_data_info_of_fine_tune(train_dataset, test_dataset, fine_tune_size, hidden_dim, num_layers, num_epochs, graph_type, feature_dim, edge_dim, dropout_rate, learning_rate)
        # 创建 DataLoader
        train_loader, test_loader, test_loader_selected = data_loader(test_dataset_selected, train_dataset, test_dataset, batch_size)
        # 遍历use_pretrained_model
        for use_pretrained_model in is_use_pretrained_model:
            # 根据是否使用预训练模型设置不同的学习率
            # 预训练模型通常使用较小的学习率以保留预训练知识
            if use_pretrained_model:
                learning_rate_pretrained = learning_rate * 0.1  # 预训练模型使用1/10的学习率
            else:
                learning_rate_pretrained = learning_rate  # 随机初始化使用原始学习率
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
            # 名称后缀
            if use_pretrained_model:
                # 查找并加载预训练模型
                pretrained_model_path =os.path.join('result', 'training',train_run_id, 'model')    
                model_param_path = find_pretrained_model(pretrained_model_path)
                # 读取模型 - 添加map_location以支持跨设备加载（CPU/CUDA）
                model.load_state_dict(torch.load(model_param_path, map_location=device))
                print(f"✅ 成功加载预训练模型: {model_param_path}")
                #名称后缀
                model_name_suffix = '_pretrained'
            else:
                # 随机初始化模型
                print(f"🎲 使用随机初始化模型进行对比实验（未加载预训练模型）")
                model_name_suffix = '_random'
            # 根据参数决定是否冻结前几层
            if freeze_layers:
                # 冻结前num_layers-1-2层
                # -2 是因为num layers是包含输入层和输出层数目。
                # -1 是因为for循环对前num_layers-1层进行遍历冻结，最后一层不进行冻结
                for i in range(num_layers-1-2):  
                    for param in model.convs[i].parameters():
                        param.requires_grad = False
                print(f"✅ 已冻结前{num_layers-1-2}层参数")
            else:
                print("✅ 不冻结任何层,进行全参数微调")
            # 损失函数
            criterion = nn.MSELoss().to(device)
            # 训练
            train_losses = []
            test_losses = []
            print("开始训练!")
            print("----------------------------------")
            
            # 添加学习率调度器
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate_pretrained, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=learning_rate_decay,
                patience=learning_update_epoch,
                min_lr=learning_rate_min
            )
            
            # 早停设置
            early_stopping_patience = 30
            early_stopping_counter = 0
            best_test_loss = float('inf')
            
            # 计时
            start_time = time.time()
            
            for epoch in range(num_epochs):
                # 训练一个epoch
                avg_train_loss, train_output, train_target, r2_train, mae_train, rmse_train, normalized_error_rate_train = train_epoch(
                    model, optimizer, train_loader, criterion, device
                )
                train_losses.append(avg_train_loss)
                
                # 评估模型
                avg_test_loss, test_output, test_target, r2_test, mae_test, rmse_test, normalized_error_rate_test = evaluate_model(
                    model, test_loader, criterion, device
                )
                test_losses.append(avg_test_loss)
                
                # 记录训练时间
                end_time = time.time()
                # 更新学习率调度器
                scheduler.step(avg_test_loss)
                # 打印当前学习率
                current_lr = optimizer.param_groups[0]['lr']
                # 打印结果
                print(f'🧪 材料: {info}')
                print(f'📊 Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.6f}, Test Loss: {avg_test_loss:.6f}')
                print(f'📈 当前学习率: {current_lr:.6f}')
                print(f'📈 RMSE - 训练集: {rmse_train:.4f}, 测试集: {rmse_test:.4f}')
                print(f'📉 MAE - 训练集: {mae_train:.4f}, 测试集: {mae_test:.4f}')
                print(f'📊 归一化误差率 - 训练集: {normalized_error_rate_train:.2f}%, 测试集: {normalized_error_rate_test:.2f}%')
                print(f'⏱️ 训练时间: {end_time - start_time:.2f} 秒')
                print("----------------------------------")
                
                
                # 早停检查
                if avg_test_loss < best_test_loss:
                    best_test_loss = avg_test_loss
                    early_stopping_counter = 0
                    # 保存最佳模型
                    #best_model_path = os.path.join(base_path,'model', f'best_model_{info}_{model_name_suffix}.pt')
                    #torch.save(model.state_dict(), best_model_path)
                    print(f"✅ 发现新的最佳模型! 测试损失: {best_test_loss:.6f}")
                else:
                    early_stopping_counter += 1
                    if early_stopping_counter >= early_stopping_patience:
                        print(f"⚠️ 早停触发! {early_stopping_patience} 轮没有改善")
                        break
                
                if epoch <= 0:
                    continue
                else:
                    # 绘图 - 使用新的文件夹路径
                    try:
                        file_name = f'loss_{info}{model_name_suffix}.png'
                        plot_loss_subplot(train_losses, test_losses, graph_type, epoch, save_path=loss_dir, file_name=file_name)
                    except:
                        print(f"⚠️ 绘图失败: {file_name}")
                    try:
                        file_name = f'predict_{info}{model_name_suffix}.png'
                        plot_predict_subplot(train_target, train_output, test_target, test_output, graph_type, epoch, r2_train, mae_train, r2_test, mae_test, save_path=loss_dir, file_name=file_name)
                    except:
                        print(f"⚠️ 绘图失败: {file_name}")
                    try:
                        file_name = f'loss_merge_{info}{model_name_suffix}.png'
                        plot_loss_predict_merge(train_losses, test_losses, graph_type, epoch, save_path=loss_dir, file_name=file_name)
                    except:
                        print(f"⚠️ 绘图失败: {file_name}")
                    try:
                        file_name = f'predict_merge_{info}{model_name_suffix}.png'
                        plot_predict_merge(train_target, train_output, test_target, test_output, graph_type, r2_train, mae_train, r2_test, mae_test, save_path=loss_dir, file_name=file_name)
                    except:
                        print(f"⚠️ 绘图失败: {file_name}")
            # 保存每个材料的训练结果
            result_dict = {
                'info': info,
                'num_epochs': epoch+1,
                'final_train_loss': avg_train_loss,
                'final_test_loss': avg_test_loss,
                'r2_train': r2_train,
                'r2_test': r2_test, 
                'mae_train': mae_train,
                'mae_test': mae_test,
                'rmse_train': rmse_train,
                'rmse_test': rmse_test,
                'best_test_loss': best_test_loss,
                'fine_tune_size': fine_tune_size,
                'test_size': len(test_dataset),
                'learning_rate': learning_rate_pretrained
            }
            
            # 根据模型类型选择结果列表并保存
            results = results_pretrained if use_pretrained_model else results_random
            results.append(result_dict)
            
            # 保存到对应的CSV文件到data文件夹
            file_name = 'results_pretrained.csv' if use_pretrained_model else 'results_random.csv'
            pd.DataFrame(results).to_csv(os.path.join(data_dir, file_name), index=False)
            
            # 同时保存每个材料的训练和测试损失历史到data文件夹
            loss_history = pd.DataFrame({
                'epoch': range(1, len(train_losses) + 1),
                'train_loss': train_losses,
                'test_loss': test_losses
            })
            loss_history_file = f'loss_history_{info}{"_pretrained" if use_pretrained_model else "_random"}.csv'
            loss_history.to_csv(os.path.join(data_dir, loss_history_file), index=False)
        
        # ========== 实时更新对比分析（每完成一个材料就更新一次） ==========
        if count >= 1:  # 至少完成一个材料就开始绘制
            print(f"\n{'='*60}")
            print(f"🎨 更新对比分析图表（已完成 {count}/{len(info_select)} 个材料）...")
            print(f"{'='*60}")
            
            try:
                # 读取当前已完成的结果数据
                results_pretrained_pd = pd.read_csv(os.path.join(data_dir, 'results_pretrained.csv'))
                results_random_pd = pd.read_csv(os.path.join(data_dir, 'results_random.csv'))
                
                # 合并两个结果表
                results_merged = pd.merge(
                    results_pretrained_pd, 
                    results_random_pd, 
                    on='info', 
                    suffixes=('_pretrained', '_random')
                )
                
                # 计算改善百分比
                results_merged['test_loss_improvement_%'] = (
                    (results_merged['final_test_loss_random'] - results_merged['final_test_loss_pretrained']) / 
                    results_merged['final_test_loss_random'] * 100
                )
                results_merged['r2_improvement_%'] = (
                    (results_merged['r2_test_pretrained'] - results_merged['r2_test_random']) / 
                    abs(results_merged['r2_test_random']) * 100
                )
                results_merged['mae_improvement_%'] = (
                    (results_merged['mae_test_random'] - results_merged['mae_test_pretrained']) / 
                    results_merged['mae_test_random'] * 100
                )
                results_merged['rmse_improvement_%'] = (
                    (results_merged['rmse_test_random'] - results_merged['rmse_test_pretrained']) / 
                    results_merged['rmse_test_random'] * 100
                )
                results_merged['epochs_reduction_%'] = (
                    (results_merged['num_epochs_random'] - results_merged['num_epochs_pretrained']) / 
                    results_merged['num_epochs_random'] * 100
                )
                
                # 保存详细对比数据（实时更新）
                results_merged.to_csv(os.path.join(data_dir, 'material_wise_comparison.csv'), index=False)
                results_merged.to_csv(os.path.join(comparison_dir, 'material_wise_comparison.csv'), index=False)

                # 计算统计数据
                numeric_columns = ['num_epochs', 'final_test_loss', 'r2_test', 'mae_test', 'rmse_test', 'best_test_loss']
                results_pretrained_mean = results_pretrained_pd[numeric_columns].mean()
                results_pretrained_std = results_pretrained_pd[numeric_columns].std()
                results_random_mean = results_random_pd[numeric_columns].mean()
                results_random_std = results_random_pd[numeric_columns].std()
                
                improvement_columns = ['test_loss_improvement_%', 'r2_improvement_%', 'mae_improvement_%', 'rmse_improvement_%', 'epochs_reduction_%']
                improvement_mean = results_merged[improvement_columns].mean()
                improvement_std = results_merged[improvement_columns].std()
                
                # 保存统计数据
                comparison_stats = pd.DataFrame({
                    'metric': numeric_columns,
                    'pretrained_mean': [results_pretrained_mean[col] for col in numeric_columns],
                    'pretrained_std': [results_pretrained_std[col] for col in numeric_columns],
                    'random_mean': [results_random_mean[col] for col in numeric_columns],
                    'random_std': [results_random_std[col] for col in numeric_columns],
                    'improvement_%': [
                        ((results_random_mean[col] - results_pretrained_mean[col]) / results_random_mean[col] * 100) 
                        if col not in ['r2_test', 'num_epochs']
                        else ((results_pretrained_mean[col] - results_random_mean[col]) / abs(results_random_mean[col]) * 100) 
                        for col in numeric_columns
                    ]
                })
                comparison_stats.to_csv(os.path.join(data_dir, 'comparison_statistics.csv'), index=False)
                comparison_stats.to_csv(os.path.join(comparison_dir, 'comparison_statistics.csv'), index=False)
                
                improvement_summary = pd.DataFrame({
                    'metric': improvement_columns,
                    'mean_improvement_%': [improvement_mean[col] for col in improvement_columns],
                    'std_improvement_%': [improvement_std[col] for col in improvement_columns]
                })
                improvement_summary.to_csv(os.path.join(comparison_dir, 'improvement_summary.csv'), index=False)

                # ========== 1. 材料级别改善对比图（实时更新） ==========
                fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
                fig1.suptitle(f'Per-Material Improvement Comparison\n(Completed: {count}/{len(info_select)} materials, fine-tune size={fine_tune_size})',
                            fontsize=16, fontweight='bold', y=0.995)

                improvement_metrics = ['test_loss_improvement_%', 'r2_improvement_%', 'mae_improvement_%', 'rmse_improvement_%']
                improvement_labels = ['Test Loss\nImprovement (%)', 'R²\nImprovement (%)', 'MAE\nImprovement (%)', 'RMSE\nImprovement (%)']

                for i, (metric, label) in enumerate(zip(improvement_metrics, improvement_labels)):
                    row = i // 2
                    col = i % 2
                    ax = axes1[row, col]
                    
                    materials = results_merged['info'].values
                    improvements = results_merged[metric].values
                    
                    colors_bars = ['#27ae60' if imp > 0 else '#e74c3c' for imp in improvements]
                    
                    y_pos = np.arange(len(materials))
                    bars = ax.barh(y_pos, improvements, color=colors_bars, alpha=0.7, edgecolor='black', linewidth=1)
                    
                    for j, (bar, imp) in enumerate(zip(bars, improvements)):
                        width = bar.get_width()
                        label_x = width + (1 if width > 0 else -1)
                        ha = 'left' if width > 0 else 'right'
                        ax.text(label_x, bar.get_y() + bar.get_height()/2, f'{imp:.1f}%',
                               ha=ha, va='center', fontsize=9, fontweight='bold')
                    
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(materials, fontsize=9)
                    ax.set_xlabel('Improvement (%)', fontsize=11, fontweight='bold')
                    ax.set_title(label, fontsize=12, fontweight='bold', pad=10)
                    ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
                    ax.grid(True, alpha=0.3, linestyle='--', axis='x')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)

                plt.tight_layout()
                material_improvement_path = os.path.join(comparison_dir, 'material_wise_improvement.png')
                plt.savefig(material_improvement_path, dpi=300, bbox_inches='tight', facecolor='white')
                plt.savefig(material_improvement_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
                plt.close()

                # ========== 2. 总体性能对比图（实时更新） ==========
                fig2, axes2 = plt.subplots(2, 3, figsize=(18, 12))
                fig2.suptitle(f'Overall Performance Comparison: Pretrained vs Random\n(Completed: {count}/{len(info_select)} materials, fine-tune size={fine_tune_size})',
                            fontsize=16, fontweight='bold', y=0.995)

                colors = ['#3498db', '#e74c3c']
                metrics = ['final_test_loss', 'best_test_loss', 'r2_test', 'mae_test', 'rmse_test', 'num_epochs']
                metric_labels = ['Final Test Loss', 'Best Test Loss', 'R² Score', 'MAE', 'RMSE', 'Training Epochs']

                for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
                    row = i // 3
                    col = i % 3
                    ax = axes2[row, col]

                    pretrained_mean = results_pretrained_mean[metric]
                    pretrained_std = results_pretrained_std[metric]
                    random_mean = results_random_mean[metric]
                    random_std = results_random_std[metric]

                    if metric in ['r2_test', 'num_epochs']:
                        improvement = ((pretrained_mean - random_mean) / abs(random_mean) * 100)
                    else:
                        improvement = ((random_mean - pretrained_mean) / random_mean * 100)

                    x_pos = [0, 1]
                    means = [pretrained_mean, random_mean]
                    stds = [pretrained_std, random_std]
                    labels_bar = ['Pretrained', 'Random']

                    bars = ax.bar(x_pos, means, yerr=stds, capsize=8,
                                color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

                    improvement_text = f'({improvement:+.1f}%)' if improvement > 0 else f'({improvement:.1f}%)'
                    ax.set_title(f'{label}\n{improvement_text}', fontsize=12, fontweight='bold', pad=10)
                    
                    ax.set_ylabel(f'{label}', fontsize=10)
                    ax.set_xticks(x_pos)
                    ax.set_xticklabels(labels_bar, fontsize=10)

                    for j, (bar, mean, std) in enumerate(zip(bars, means, stds)):
                        height = bar.get_height()
                        y_pos_text = height + std + 0.02*abs(max(means))
                        ax.text(bar.get_x() + bar.get_width()/2., y_pos_text,
                            f'{mean:.4f}\n±{std:.4f}', ha='center', va='bottom',
                            fontsize=9, fontweight='bold')

                    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_linewidth(1.2)
                    ax.spines['bottom'].set_linewidth(1.2)

                    y_max = max(means) + max(stds) + 0.15 * abs(max(means))
                    y_min = min(0, min(means) - max(stds) - 0.1 * abs(min(means)))
                    ax.set_ylim(y_min, y_max)

                plt.tight_layout()
                overall_comparison_path = os.path.join(comparison_dir, 'overall_performance_comparison.png')
                plt.savefig(overall_comparison_path, dpi=300, bbox_inches='tight', facecolor='white')
                plt.savefig(overall_comparison_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
                plt.close()

                # ========== 3. 改善百分比雷达图（实时更新） ==========
                fig3 = plt.figure(figsize=(10, 10))
                ax3 = fig3.add_subplot(111, projection='polar')
                
                categories = ['Test Loss', 'R² Score', 'MAE', 'RMSE', 'Epochs']
                improvements_radar = [
                    improvement_mean['test_loss_improvement_%'],
                    improvement_mean['r2_improvement_%'],
                    improvement_mean['mae_improvement_%'],
                    improvement_mean['rmse_improvement_%'],
                    improvement_mean['epochs_reduction_%']
                ]
                
                angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
                improvements_radar += improvements_radar[:1]
                angles += angles[:1]
                
                ax3.plot(angles, improvements_radar, 'o-', linewidth=2, color='#2ecc71', label='Improvement')
                ax3.fill(angles, improvements_radar, alpha=0.25, color='#2ecc71')
                ax3.set_xticks(angles[:-1])
                ax3.set_xticklabels(categories, fontsize=11)
                ax3.set_ylim(0, max(improvements_radar) * 1.2)
                ax3.set_title(f'Improvement Radar Chart\n(Completed: {count}/{len(info_select)} materials, fine-tune size={fine_tune_size})',
                             fontsize=14, fontweight='bold', pad=20)
                ax3.grid(True)
                
                for angle, improvement, category in zip(angles[:-1], improvements_radar[:-1], categories):
                    ax3.text(angle, improvement, f'{improvement:.1f}%', 
                            ha='center', va='center', fontsize=10, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
                
                plt.tight_layout()
                radar_path = os.path.join(comparison_dir, 'improvement_radar.png')
                plt.savefig(radar_path, dpi=300, bbox_inches='tight', facecolor='white')
                plt.savefig(radar_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
                plt.close()

                # 打印当前统计结果
                print(f"\n{'='*80}")
                print(f"📊 CURRENT PERFORMANCE SUMMARY (Completed: {count}/{len(info_select)} materials)")
                print(f"{'='*80}")
                print(f"{'Metric':<20} {'Pretrained':<25} {'Random':<25} {'Improvement':<15}")
                print(f"{'-'*80}")
                for metric, label in zip(metrics, metric_labels):
                    pretrained_val = results_pretrained_mean[metric]
                    pretrained_std_val = results_pretrained_std[metric]
                    random_val = results_random_mean[metric]
                    random_std_val = results_random_std[metric]

                    if metric in ['r2_test', 'num_epochs']:
                        improvement = ((pretrained_val - random_val) / abs(random_val) * 100)
                    else:
                        improvement = ((random_val - pretrained_val) / random_val * 100)

                    print(f"{label:<20} {pretrained_val:>8.4f}±{pretrained_std_val:<8.4f} "
                          f"{random_val:>8.4f}±{random_std_val:<8.4f} {improvement:>+10.2f}%")
                print(f"{'='*80}\n")
                
                print(f"✅ 对比图表已更新至 comparison 文件夹")
                
            except Exception as e:
                print(f"⚠️ 更新对比图表时出错: {str(e)}")
                import traceback
                traceback.print_exc()
    
    # ========== 所有材料处理完成，打印最终汇总 ==========
    print("\n" + "="*80)
    print("🎉 所有材料处理完成！")
    print("="*80)
    print(f"📊 成功处理: {count}/{len(info_select)} 个材料")
    print(f"📂 所有对比图表和数据已保存至: {comparison_dir}")
    print(f"📂 原始训练数据已保存至: {data_dir}")
    print("="*80 + "\n")
    
    # 保存失败材料信息
    if failed_info:
        failed_info_df = pd.DataFrame(failed_info)
        failed_info_df.to_csv(os.path.join(data_dir, 'failed_materials.csv'), index=False)
        failed_info_df.to_csv(os.path.join(comparison_dir, 'failed_materials.csv'), index=False)
        print(f"\n⚠️ {len(failed_info)} 个材料处理失败，详见: {os.path.join(comparison_dir, 'failed_materials.csv')}")
    
    # 保存最终的实验摘要
    summary_info = {
        'total_materials': len(info_select),
        'successful_materials': count - len(failed_info),
        'failed_materials': len(failed_info),
        'completed_time': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(os.path.join(base_path, 'experiment_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary_info, f, indent=4, ensure_ascii=False)
    
    print(f"\n✅ 实验完成！")
    print(f"📂 结果保存位置: {base_path}")
    print(f"📊 成功处理: {summary_info['successful_materials']}/{summary_info['total_materials']} 个材料")
    print(f"⏰ 完成时间: {summary_info['completed_time']}")


