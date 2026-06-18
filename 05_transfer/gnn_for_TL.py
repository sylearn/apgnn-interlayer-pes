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
        "hidden_dim_size": 2,            # 隐藏层数量
        "hidden_dim": [128,128],     # 隐藏层大小
        "graph_type": "SAGE",            # 图神经网络类型
        "dropout_rate": 0.1066,            # Dropout率
        "learning_rate": 0.00114,          # 学习率
        "batch_size": 64,               # 批量大小
        "weight_decay": 0.006955,           # 权重衰减
        "activation": "ReLU",             # 激活函数
        "num_heads": 1,                  # 注意力头数
        "use_skip_connection": False,    # 是否使用跳跃连接
        "aggregation": "mean",           # 聚合函数
        "pooling": "add",                # 池化方法
        "learning_rate_decay": 0.1,      # 学习率衰减因子1
        # 额外训练参数（非超参数优化部分）
        "num_epochs": 100,               # 训练轮数
        "learning_rate_min": 0.00001,    # 最小学习率
        "learning_update_epoch": 5,      # 学习率更新频率
        "plot_update_epoch": 10,         # 绘图更新频率
        "do_eps": True,                 # 是否生成EPS图
        "do_barrierz": True,             # 是否生成势垒图
        "do_Ez": True,                 # 是否生成E-Z图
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
    
    # 如果没有找到任何参数文件，提示用户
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
    print("✅ 开始迁移学习")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ 当前使用的计算设备: {device}")
    print("----------------------------------")
    use_pretrained_model = True # 是否使用预训练模型
    if use_pretrained_model:
        print("✅ 使用预训练模型")
    else:
        print("🎲 使用随机初始化模型进行对比实验（未加载预训练模型）")
    # 设置数据路径 - 使用正确的.pt文件
    if os.name == 'nt':
        load_data_pt = 'data/merged_test_filtered.pt'
    else:
        load_data_pt = 'data/merged_test_filtered.pt'
    print(f"✅ 使用数据集: {load_data_pt}")
    import uuid
    import datetime
    # 随机种子
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    train_base_path = os.path.join('result', 'training')
    
    # 获取train_base_path下的所有文件夹
    train_run_ids = [f for f in os.listdir(train_base_path) if os.path.isdir(os.path.join(train_base_path, f))]

    # windows/macos时让用户自行选择，如果回车表示最新一个，linux时直接使用最新一个
    if sys.platform == 'win32' or sys.platform == 'darwin':
        print("✅ 训练模型ID列表:")
        for i, run_id in enumerate(train_run_ids, 1):
            print(f"{i}. {run_id}")
        choice = input("请选择训练模型ID序号(直接回车选择最新):")
        if choice == '':
            train_run_id = train_run_ids[-1]
        else:
            try:
                idx = int(choice) - 1
                train_run_id = train_run_ids[idx]
            except (ValueError, IndexError):
                print("⚠️ 无效输入,使用最新模型")
                train_run_id = train_run_ids[-1]
    else:
        train_run_id = train_run_ids[-1]
    print(f"✅ 使用训练模型ID: {train_run_id}")
    # 加载参数(训练集参数)
    train_model_path = os.path.join(train_base_path,train_run_id, 'model')
    if not train_model_path:
        raise FileNotFoundError(f"找不到包含ID为 {train_run_id} 的模型路径")
    # 使用找到的第一个匹配路径
    params = load_best_params(model_path=train_model_path)
    print(f"✅ 找到模型路径: {train_model_path}")
    print(f"✅ 加载训练模型ID: {train_run_id}")
    # 打印最终使用的参数
    print_train_params(params)    

    # 设置唯一运行ID，确保文件不会冲突
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    base_path = os.path.join('result', 'transfer', run_id)
    
    # 创建各类图片和数据保存的子文件夹
    loss_dir = os.path.join(base_path, 'loss')
    eps_dir = os.path.join(base_path, 'eps')
    Ez_dir = os.path.join(base_path, 'Ez')
    barrierz_dir = os.path.join(base_path, 'barrierz')
    model_dir = os.path.join(base_path, 'model')
    data_dir = os.path.join(base_path, 'data')  # 【新增】数据文件夹，保存实验配置、材料结果汇总、训练历史、失败材料记录
    
    # 创建所有必要的子文件夹
    for dir_path in [loss_dir, eps_dir, Ez_dir, barrierz_dir, model_dir, data_dir]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)

    # 创建带有运行ID的文件和目录名称
    if not os.path.exists(base_path):
        os.makedirs(base_path)
    print(f"🚀 加载训练模型ID: {train_run_id}")
    print(f"🚀 当前迁移学习运行ID: {run_id}")
    
    # 保存实验配置参数到data文件夹
    experiment_config = {
        'run_id': run_id,
        'timestamp': timestamp,
        'train_model_id': train_run_id,
        'data_file': load_data_pt,
        'seed': seed,
        'params': params,
        'use_pretrained_model': use_pretrained_model,
        'device': str(device)
    }
    with open(os.path.join(data_dir, 'experiment_config.json'), 'w', encoding='utf-8') as f:
        json.dump(experiment_config, f, indent=4, ensure_ascii=False)
    print(f"✅ 实验配置已保存至: {os.path.join(data_dir, 'experiment_config.json')}")
        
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
    
    # 是否使用预训练模型
    use_pretrained_model = params.get('use_pretrained_model', False)  # 默认值为False

    # 检查是否用cuda
    device = check_device()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ 当前使用的计算设备: {device}")

    # 读取数据
    test_dataset_original = load_data(load_data_pt, device)
    feature_dim, edge_dim = get_dim(test_dataset_original)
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
    
    # 查找并加载预训练模型
    pretrained_model_path =os.path.join('result', 'training',train_run_id, 'model')    
    model_param_path = find_pretrained_model(pretrained_model_path)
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

    # 查看info有哪几个（不重复）
    info_list = list(set([item.info for item in test_dataset_original]))
    if os.name == 'nt':
        print(f"✅ info有: {info_list}")
        # 随机抽取5个info
        info_select = random.sample(info_list, min(10, len(info_list)))
        print(f"✅ 随机抽取的info: {info_select}")
    else:
        # 如果是linux，则直接使用所有info
        info_select = info_list
    failed_info = []
    # 创建列表保存每个材料的训练结果
    materials_results = []
    #info_select排序
    info_select.sort()
    # 如果info是一个列表，也就是多个材料，则需要for循环进行一个一个材料的微调
    for info in tqdm(info_select, desc="处理材料"):
        # 筛选该材料进行微调
        test_dataset_selected = [item for item in test_dataset_original if item.info == info]
        # 计算数据集大小
        data_size = len(test_dataset_selected)
        if data_size < fine_tune_size:
            print(f"⚠️ {info} 数据集大小不足: {data_size}<{fine_tune_size}，无法进行微调，请调整fine_tune_size")
            failed_info.append({'info': info, 'data_size': data_size})
            continue
        if use_pretrained_model:
            # 读取模型 - 添加map_location以支持跨设备加载（CPU/CUDA）
            model.load_state_dict(torch.load(model_param_path, map_location=device))
            print(f"✅ 成功加载预训练模型: {model_param_path}")
        else:
            # 随机初始化模型
            print(f"🎲 使用随机初始化模型进行对比实验（未加载预训练模型）")
        # 微调数据划分（训练集和测试集）
        train_dataset, test_dataset = split_dataset_of_fine_tune_random(test_dataset_selected, fine_tune_size=fine_tune_size, seed=seed, sampling_method='uniform')
        
        # 特征归一化
        param_file_path = os.path.join("normalize_param.txt")

        if os.path.exists(param_file_path):
            print(f"✅ 归一化参数文件存在，使用标准归一化参数")
            normalize(train_dataset, test_dataset, device, param_file_path=param_file_path)
        else:
            print(f"⚠️ 归一化参数文件不存在，使用默认归一化") 
            normalize(train_dataset, test_dataset, device)
        
        # 打印数据信息
        print_data_info_of_fine_tune(train_dataset, test_dataset, fine_tune_size, hidden_dim, num_layers, num_epochs, graph_type, feature_dim, edge_dim, dropout_rate, learning_rate)
        # 创建 DataLoader
        train_loader, test_loader, test_loader_selected = data_loader(test_dataset_selected, train_dataset, test_dataset, batch_size)
        # 损失函数
        criterion = nn.MSELoss().to(device)
        # 训练
        train_losses = []
        test_losses = []
        print("开始训练!")
        print("----------------------------------")
        
        # 添加学习率调度器
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=learning_rate_decay,
            patience=learning_update_epoch,
            min_lr=learning_rate_min
        )
        
        # 早停设置
        early_stopping_patience = 20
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
                best_model_path = os.path.join(base_path,'model', f'best_model_{info}.pt')
                torch.save(model.state_dict(), best_model_path)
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
                file_name = f'loss_{info}.png'
                plot_loss_subplot(train_losses, test_losses, graph_type, epoch, save_path=loss_dir, file_name=file_name)
                
                file_name = f'predict_{info}.png'
                plot_predict_subplot(train_target, train_output, test_target, test_output, graph_type, epoch, r2_train, mae_train, r2_test, mae_test, save_path=loss_dir, file_name=file_name)
                
                file_name = f'loss_merge_{info}.png'
                plot_loss_predict_merge(train_losses, test_losses, graph_type, epoch, save_path=loss_dir, file_name=file_name)
                
                file_name = f'predict_merge_{info}.png'
                plot_predict_merge(train_target, train_output, test_target, test_output, graph_type, r2_train, mae_train, r2_test, mae_test, save_path=loss_dir, file_name=file_name)
                
                # 保存结果并生成图表
                if (epoch + 1) % plot_update_epoch == 0:
                    # 保存结果到CSV - 使用新的文件夹路径
                    results_path = os.path.join(base_path, f'results_{info}_{epoch+1}.csv')
                    results = []
                    with torch.no_grad():
                        for batch in test_loader_selected:
                            predict = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).squeeze()
                            true_values = batch.y.squeeze()
                            for i in range(len(predict)):
                                predicted_value = predict[i].item()
                                true_value = true_values[i].item()
                                batch_info = batch.info[i]  # 避免覆盖外层的info变量
                                dx = batch.dx[i].item()
                                dy = batch.dy[i].item()
                                dz = batch.dz[i].item()
                                results.append([batch_info, dx, dy, dz, predicted_value, true_value])
                    
                    # 保存结果到CSV
                    columns = ['info','dx','dy','dz','predict','true']
                    pd.DataFrame(results, columns=columns).to_csv(results_path, index=False)
                    
                    # 删除前一次CSV
                    if epoch > plot_update_epoch:
                        old_results_path = os.path.join(base_path, f'results_{info}_{epoch-plot_update_epoch+1}.csv')
                        if os.path.exists(old_results_path):
                            os.remove(old_results_path)
                    
                    # 读取结果
                    df = pd.read_csv(results_path)
                    
                    # 作EPS图 - 使用新的文件夹路径
                    if do_eps:
                        for info in df['info'].unique():
                            file_name = f'eps_{info}.png'
                            try:
                                # 使用all_dz=True自动遍历该材料的所有dz层
                                barrier_dict = plot_eps_subplot(
                                    df, info=info, epoch=epoch,
                                    save_path=eps_dir,
                                    file_name=file_name,
                                    all_dz=True
                                )
                                print(f"✅ 材料 {info} 的所有可用层EPS图绘制完成")
                            except Exception as e:
                                print(f"⚠️ 材料 {info} EPS图绘制失败: {str(e)}")
                        print(f'✅ EPS: epoch_{epoch+1} 绘制完成!')
                    
                    # 作势能面图 - 使用新的文件夹路径
                    if do_barrierz:
                        for info in df['info'].unique():
                            file_name = f'barrier_z_{info}.png'
                            try:
                                _,dz_array,true_barrier_array,pre_barrier_array = plot_barrierz_subplot(
                                    df, info=info, epoch=epoch,
                                    save_path=barrierz_dir,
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
                    
                    # 作E-Z图 - 使用新的文件夹路径
                    if do_Ez:
                        for info in df['info'].unique():
                            file_name = f'E_dz_{info}.png'
                            try:
                                _,dz_array,true_Ez_array,pre_Ez_array = plot_Ez_subplot(
                                    df, info, epoch,
                                    save_path=Ez_dir,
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
        
        # 保存最终模型 - 保存到原路径
        model_final_path = os.path.join(base_path, 'model', f'model_final_{info}.pt')
        torch.save(model.state_dict(), model_final_path)
        print("💾 迁移学习模型保存完成!")
        print("----------------------------------")
        
        # 保存每个材料的训练结果到汇总列表
        material_result = {
            'info': info,
            'num_epochs': epoch + 1,
            'final_train_loss': avg_train_loss,
            'final_test_loss': avg_test_loss,
            'best_test_loss': best_test_loss,
            'r2_train': r2_train,
            'r2_test': r2_test,
            'mae_train': mae_train,
            'mae_test': mae_test,
            'rmse_train': rmse_train,
            'rmse_test': rmse_test,
            'fine_tune_size': fine_tune_size,
            'test_size': len(test_dataset),
            'data_size': data_size
        }
        materials_results.append(material_result)
        
        # 实时保存材料结果汇总
        pd.DataFrame(materials_results).to_csv(
            os.path.join(data_dir, 'materials_results.csv'), 
            index=False
        )

        # 保存训练历史数据，方便后期修图
        # Loss历史数据 - 保存到data文件夹
        columns = ['epoch', 'train_loss', 'test_loss']
        loss_data = [[epoch+1, train_loss, test_loss] for epoch, (train_loss, test_loss) in enumerate(zip(train_losses, test_losses))]
        df_loss = pd.DataFrame(loss_data, columns=columns)
        df_loss.to_csv(os.path.join(data_dir, f'loss_history_{info}.csv'), index=False)
        print(f"✅ 材料 {info} 的训练历史数据保存完成")

        # Barrierz数据 - 保存到barrierz文件夹
        columns = ['dz', 'Barrierz_DFT', 'Barrierz_GNN']
        try:
            barrier_data = [[dz, true_barrier, pre_barrier] for dz, true_barrier, pre_barrier in zip(dz_array, true_barrier_array, pre_barrier_array)]
            df_barrier = pd.DataFrame(barrier_data, columns=columns)
            df_barrier.to_csv(os.path.join(barrierz_dir, f'barrierz_{info}.csv'), index=False)
            print(f"✅ 材料 {info} 的势垒数据保存完成")
        except Exception as e:
            print(f"⚠️ 材料 {info} 的势垒数据保存失败: {str(e)}")

        # Ez数据 - 保存到Ez文件夹
        columns = ['dz', 'Ez_DFT', 'Ez_GNN']
        try:
            ez_data = [[dz, true_Ez, pre_Ez] for dz, true_Ez, pre_Ez in zip(dz_array, true_Ez_array, pre_Ez_array)]
            df_ez = pd.DataFrame(ez_data, columns=columns)
            df_ez.to_csv(os.path.join(Ez_dir, f'Ez_{info}.csv'), index=False)
            print(f"✅ 材料 {info} 的E-Z数据保存完成")
        except Exception as e:
            print(f"⚠️ 材料 {info} 的E-Z数据保存失败: {str(e)}")
        
    # 保存失败材料信息
    if failed_info:
        failed_info_df = pd.DataFrame(failed_info)
        failed_info_df.to_csv(os.path.join(data_dir, 'failed_materials.csv'), index=False)
        print(f"\n⚠️ {len(failed_info)} 个材料处理失败，详见: {os.path.join(data_dir, 'failed_materials.csv')}")
    
    # 保存最终的实验摘要
    summary_info = {
        'total_materials': len(info_select),
        'successful_materials': len(info_select) - len(failed_info),
        'failed_materials': len(failed_info),
        'use_pretrained_model': use_pretrained_model,
        'fine_tune_size': fine_tune_size,
        'freeze_layers': freeze_layers,
        'completed_time': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(os.path.join(base_path, 'experiment_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary_info, f, indent=4, ensure_ascii=False)
    
    # 结束
    print("\n" + "="*60) 
    print("🎯 迁移学习完成!")
    print("="*60)
    print(f"📂 结果保存位置: {base_path}")
    print(f"📊 成功处理: {summary_info['successful_materials']}/{summary_info['total_materials']} 个材料")
    
    if failed_info:
        print(f"\n⚠️ 以下材料迁移学习失败:")
        for item in failed_info:
            print(f"❗ {item['info']} 数据集大小不足: {item['data_size']}<{fine_tune_size}，无法进行微调")
    else:
        print("🎉 所有材料迁移学习成功!")
    
    print(f"⏰ 完成时间: {summary_info['completed_time']}")
    print("="*60)




