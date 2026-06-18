# 超参数优化模块
import optuna
import torch
import os
import json
import uuid
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from GNN_Model import GNN, normalize,generate_normalize_param
from utils import check_path, check_device, get_dim, load_data
# 添加交叉验证导入
from cross_validation import cross_validate

def split_dataset_of_random(dataset: torch.utils.data.Dataset, ratio: float, seed: int = 42) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """
    随机划分数据集为训练集和测试集
    
    参数:
        dataset: 需要划分的数据集
        ratio: 训练集占总数据集的比例
        seed: 随机种子，确保结果可复现，默认为42
        
    返回:
        train_dataset: 训练数据集
        test_dataset: 测试数据集
    """
    # 打印分隔线
    print("\n" + "=" * 40)
    print("📊 数据集随机划分".center(40))
    print("-" * 40)
    
    print("🔄 正在划分训练集和测试集...")
    
    # 计算训练集和测试集大小
    train_size = int(len(dataset) * ratio)
    test_size = len(dataset) - train_size
    
    # 使用固定随机种子进行划分，确保结果可复现
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    # 打印划分结果
    print(f"✅ 数据集划分完成!")
    print(f"   • 总数据集大小: {len(dataset)}")
    print(f"   • 训练集大小: {train_size} ({ratio*100:.1f}%)")
    print(f"   • 测试集大小: {test_size} ({(1-ratio)*100:.1f}%)")
    print("=" * 40 + "\n")
    
    return train_dataset, test_dataset

def objective(trial: optuna.Trial, dataset: torch.utils.data.Dataset, device: torch.device) -> float:
    """
    超参数优化目标函数
    
    参数:
        trial: Optuna建议对象
        dataset: 数据集对象
        device: 设备对象

    返回:
        mean_loss: 平均损失值
    """
    # 获取数据集特征维度
    from utils import get_dim
    feature_dim, edge_dim = get_dim(dataset)
    print(f"📊 数据集特征维度: 节点特征={feature_dim}维, 边特征={edge_dim}维")
    
    # 定义超参数搜索空间
    # 隐藏层数量
    hidden_dim_size = trial.suggest_int("hidden_dim_size", 3, 4)  # 隐藏层数量
    
    # 对于第一层，确保维度与输入特征维度匹配
    # 重新设计为固定参数空间的递减网络结构
    available_dims = [512, 256, 192, 160, 128, 96, 64, 32]  # 可选维度，按降序排列
    
    # 选择网络结构模式
    network_pattern = trial.suggest_categorical("network_pattern", [
        "decreasing",    # 递减型：[256, 128, 64]
        "funnel",        # 漏斗型：[512, 256, 64] (快速递减)
        "gradual",       # 渐减型：[256, 192, 128, 96] (缓慢递减)
    ])
    
    # 使用索引方式确保递减，避免动态选择空间问题
    # 第一层：选择起始维度的索引，确保有足够空间生成递减序列
    max_start_idx = max(0, len(available_dims) - hidden_dim_size)
    start_dim_idx = trial.suggest_int("start_dim_idx", 0, max_start_idx)
    
    # 根据模式和层数生成递减的隐藏层维度
    hidden_dim = []

    if network_pattern == "decreasing":
        # 严格递减：每层选择下一个更小的维度
        for i in range(hidden_dim_size):
            dim_idx = start_dim_idx + i  # 确保递减
            if dim_idx < len(available_dims):
                hidden_dim.append(available_dims[dim_idx])
            else:
                hidden_dim.append(32)  # 最小维度
                
    elif network_pattern == "funnel":
        # 漏斗型：快速递减，跳跃式选择维度
        max_step = max(1, (len(available_dims) - start_dim_idx) // hidden_dim_size)
        step_size = trial.suggest_int("funnel_step", 1, min(3, max_step))  # 跳跃步长
        for i in range(hidden_dim_size):
            dim_idx = start_dim_idx + i * step_size
            if dim_idx < len(available_dims):
                hidden_dim.append(available_dims[dim_idx])
            else:
                hidden_dim.append(32)  # 最小维度
                
    elif network_pattern == "gradual":
        # 渐减型：缓慢递减，较小的跳跃
        for i in range(hidden_dim_size):
            if i == 0:
                hidden_dim.append(available_dims[start_dim_idx])
            else:
                # 每层递减，但步长较小
                prev_idx = available_dims.index(hidden_dim[i-1])
                next_idx = min(prev_idx + 1, len(available_dims) - 1)
                # 确保不会选择相同的维度
                if next_idx == prev_idx and next_idx < len(available_dims) - 1:
                    next_idx += 1
                hidden_dim.append(available_dims[next_idx])
    
    # 将实际生成的网络结构保存到trial的用户属性中
    # 这样在保存最佳参数时可以获取到实际的网络结构
    trial.set_user_attr("actual_hidden_dim", hidden_dim)
    
    # 重要：将具体的层维度作为独立参数添加到trial中，保持原有格式兼容
    for i, dim in enumerate(hidden_dim):
        trial.set_user_attr(f"hidden_dim_{i}", dim)
    
    # 定义图卷积类型 - 扩展更多选项专注结构优化
    graph_type = trial.suggest_categorical("graph_type", [
        # 基础GNN模型
        #"GCN",          # 基本图卷积网络
        #"GraphConv",    # 通用图卷积
        "SAGE",          # GraphSAGE方法
        # 支持边特征的注意力模型
        #"GAT",          # 图注意力网络
        #"GATv2Conv",    # 图注意力网络v2版本  
        #"TransformerConv", # 图Transformer卷积
        # 额外支持边特征和全图预测的模型
        #"NNConv",       # 使用边特征的神经网络卷积
        #"EdgeConv",     # 边卷积网络 
        #"GINEConv",     # 图同构网络带边特征
        #"PNAConv",      # 主体邻居聚合卷积 
    ])
    
    # === 网络结构相关参数（重点优化） ===
    # 跳跃连接 - 改为优化参数
    use_skip_connection = trial.suggest_categorical("use_skip_connection", [True, False])
    
    # 暂时注释掉GNN模型不支持的参数
    # # 批量归一化
    # use_batch_norm = trial.suggest_categorical("use_batch_norm", [True, False])
    # 
    # # 层归一化
    # use_layer_norm = trial.suggest_categorical("use_layer_norm", [True, False])
    
    # 注意力头数（对支持的模型）
    if graph_type in ["GAT", "GATv2Conv", "TransformerConv"]:
        num_heads = trial.suggest_categorical("num_heads", [1, 2, 4, 8])
    else:
        num_heads = 1
    
    # 聚合函数
    aggregation = None
    if graph_type in ["SAGE", "PNAConv"]:
        aggregation = trial.suggest_categorical("aggregation", ["mean"])
    
    # 全图读出(pooling)函数选择 - 限制为模型支持的选项
    pooling = trial.suggest_categorical("pooling", ["add"])
    
    # 暂时注释掉GNN模型不支持的参数
    # # 图层之间的连接方式
    # layer_connection = trial.suggest_categorical("layer_connection", ["sequential", "dense", "highway"])
    
    # === 固定的训练超参数（暂不优化） ===
    # 固定学习率相关参数
    learning_rate = 0.002  # 固定学习率
    learning_rate_decay = 0.9  # 固定学习率衰减
    
    # 固定正则化参数  
    dropout_rate = 0.1  # 固定dropout率
    weight_decay = 1e-4  # 固定权重衰减
    
    # 固定训练配置
    batch_size = 128  # 固定批大小
    activation = "ReLU"  # 固定激活函数
    
    # 打印完整的超参数组合用于调试
    def format_param_value(value):
        """格式化参数值，使其更美观"""
        if isinstance(value, float):
            if value < 0.001 or value > 1000:
                return f"{value:.6f}"
            else:
                return f"{value:.4f}"
        elif isinstance(value, (list, tuple)):
            return f"{value}"
        else:
            return f"{value}"

    # 打印超参数配置
    print("\n" + "✨" + "="*48 + "✨")
    print(f"🔍 【试验 {trial.number}】超参数配置:")
    print("-"*50)
    
    # 打印模型架构信息
    print("🏗️ 【模型架构】")
    print(f"  📊 数据集特征: 节点特征={feature_dim}维, 边特征={edge_dim}维")
    print(f"  🔄 图卷积类型: {graph_type}")
    print(f"  🏗️ 网络结构模式: {network_pattern}")
    print(f"  📐 隐藏层配置: {str(hidden_dim)} (共{hidden_dim_size}层)")
    print("-"*50)
    
    # 打印训练参数
    print("⚙️ 【训练参数】")
    print(f"  📈 学习率: {format_param_value(learning_rate)}")
    print(f"  📦 批处理大小: {batch_size}")
    print(f"  🎲 Dropout率: {format_param_value(dropout_rate)}")
    print(f"  🏋️ 权重衰减: {format_param_value(weight_decay)}")
    print(f"  📉 学习率衰减: {format_param_value(learning_rate_decay)}")
    print("-"*50)
    
    # 打印模型特有参数
    print("🧠 【结构参数】")
    print(f"  ⚡ 激活函数: {activation}")
    print(f"  👁️ 注意力头数: {num_heads}")
    print(f"  🔄 使用跳跃连接: {'✅ 是' if use_skip_connection else '❌ 否'}")
    if aggregation:
        print(f"  🔗 聚合函数: {aggregation}")
    print(f"  🌐 全图读出函数: {pooling}")
    
    print("✨" + "="*48 + "✨\n")

    try:
        # 使用交叉验证来评估当前超参数组合
        # 为了加速超参数搜索，使用较少的折数和训练轮数
        mean_loss, cv_results = cross_validate(
            dataset,
            n_splits=3,  # 使用3折交叉验证而非默认的5折，以加快速度
            hidden_dim=hidden_dim, # 隐藏层维度
            graph_type=graph_type, # 图卷积类型
            dropout_rate=dropout_rate, # 丢弃率
            learning_rate=learning_rate, # 学习率
            learning_rate_decay=learning_rate_decay, # 学习率衰减因子
            batch_size=batch_size, # 批大小
            num_epochs=30,  # 减少训练轮数以加快优化速度
            device=device, 
            # 传递模型支持的超参数
            weight_decay=weight_decay, # 权重衰减
            activation=activation, # 激活函数
            num_heads=num_heads, # 注意力头数
            use_skip_connection=use_skip_connection, # 跳跃连接
            aggregation=aggregation, # 聚合函数
            pooling=pooling # 全图读出函数
        )
        
        # 保存每次试验的交叉验证结果以便绘图使用
        trial.set_user_attr("cv_results", cv_results)
        trial.set_user_attr("cv_std", np.std(cv_results))
        
        return mean_loss
    except RuntimeError as e:
        # 处理维度不匹配等错误
        print("\n" + "="*50)
        print(f"❌ 【试验 {trial.number} 失败】".center(48))
        print("-"*50)
        print(f"📛 错误类型: {type(e).__name__}")
        print(f"💬 错误信息: {e}")
        print("="*50 + "\n")
        # 返回一个较大的损失值，让优化器知道这是一个不好的参数组合
        return float('inf')

# 可视化回调函数
def plot_optimization_history(study: optuna.Study, run_plot_dir: str, run_id: str = None, y_limit: tuple[float, float] = None, style: str = "publication") -> None:
    """
    绘制优化历史图表，包含试验值、最佳值和方差。
    
    参数:
        study: Optuna study对象
        run_plot_dir: 图表保存目录
        run_id: 运行ID，用于生成唯一文件名
        y_limit: 自定义y轴限制，格式为(min_val, max_val)或None（自动计算）
        style: 图表样式，可选"publication"或"default"
    """
    # 创建保存图表的目录
    os.makedirs(run_plot_dir, exist_ok=True)
    
    # 设置绘图样式
    if style == "publication":
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            'font.family': 'serif',
            'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
            'font.size': 12,
            'axes.labelsize': 14,
            'axes.titlesize': 16,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 12,
            'figure.figsize': (10, 6),
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1
        })
    
    # 创建图形和轴
    fig, ax = plt.subplots()
    
    # 获取所有试验的值
    trials = study.trials
    values = [t.value for t in trials if t.value is not None]
    indices = list(range(1, len(values) + 1))
    
    # 获取交叉验证结果的标准差
    cv_stds = [t.user_attrs.get("cv_std", 0) for t in trials if t.value is not None]
    
    # 处理离群值
    if not y_limit:
        # 自动计算合理的Y轴范围
        # 使用四分位数范围(IQR)法则找出并剔除离群值的影响
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        lower_bound = max(0, q1 - 1.5 * iqr)  # 确保不低于0
        upper_bound = q3 + 1.5 * iqr
        
        # 确保上界至少是最佳值的2倍，以便有足够空间展示其他值
        min_value = min(values)
        upper_bound = max(upper_bound, min_value * 2)
        
        y_limit = (lower_bound, upper_bound)
    
    # 计算累积最小值
    best_values = np.minimum.accumulate(values)
    
    # 绘制所有试验值的散点图
    ax.scatter(indices, values, color='#3498db', alpha=0.4, marker='o', 
              label='Trial Value', s=40, edgecolors='white', linewidths=0.5)
    
    # 使用交叉验证标准差绘制误差条
    ax.errorbar(indices, values, yerr=cv_stds, fmt='none', ecolor='#2980b9', 
               alpha=0.3, capsize=3, label='CV Std Dev')
    
    # 绘制最佳值
    ax.plot(indices, best_values, 'o-', color='#e74c3c', linewidth=2.5, 
           label='Best Value', markerfacecolor='#e74c3c', markersize=6, 
           markeredgecolor='white', markeredgewidth=0.7)
    
    # 设置Y轴限制
    ax.set_ylim(y_limit)
    
    # 提高可读性的额外设置
    ax.set_xlabel('Trial Number', fontweight='bold')
    ax.set_ylabel('Objective Value (Loss)', fontweight='bold')
    ax.set_title('Hyperparameter Optimization History', fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # 确保X轴显示整数
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # 添加图例
    ax.legend(frameon=True, loc='upper right', framealpha=0.9, 
             edgecolor='lightgray')
    
    # 添加最佳值注释
    best_trial_idx = np.argmin(values)
    best_trial_num = best_trial_idx + 1
    best_cv_std = cv_stds[best_trial_idx]
    # 添加最佳值注释
    ax.annotate(f'Best: {best_values[-1]:.2f} ± {best_cv_std:.2f}\nTrial: {best_trial_num}',
               xy=(indices[best_trial_idx], best_values[best_trial_idx]),
               xytext=(10, 30), textcoords='offset points',
               arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=.2', color='#e74c3c'),
               bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='lightgray', alpha=0.9))
    
    # 美化图表边框
    for spine in ax.spines.values():
        spine.set_color('lightgray')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    filepath = os.path.join(run_plot_dir, "optimization_history.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"优化历史图保存至 {filepath}")
    
    # 保存数据到CSV文件
    data = {
        'Trial': indices,
        'Value': values,
        'CV_Std': cv_stds,
        'Best_Value': best_values
    }
    df = pd.DataFrame(data)
    csv_filepath = os.path.join(run_plot_dir, "optimization_history.csv")
    df.to_csv(csv_filepath, index=False)
    print(f"优化历史数据保存至 {csv_filepath}")
    
    plt.close()

# 绘制参数重要性
def plot_param_importances(study, run_plot_dir, run_id=None, style="publication"):
    """
    绘制参数重要性图表。
    
    参数:
        study: Optuna study对象
        run_plot_dir: 图表保存目录
        run_id: 运行ID，用于生成唯一文件名
        style: 图表样式，可选"publication"或"default"
    """
    # 设置绘图样式
    if style == "publication":
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams.update({
            'font.family': 'serif',
            'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
            'font.size': 12,
            'axes.labelsize': 14,
            'axes.titlesize': 16,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 12,
            'figure.figsize': (10, 6),
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1
        })
    
    # 创建保存图表的目录
    os.makedirs(run_plot_dir, exist_ok=True)
    
    # 计算参数重要性
    try:
        importances = optuna.importance.get_param_importances(study)
        
        # 绘制参数重要性
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 排序参数
        params = list(importances.keys())
        importance_values = list(importances.values())
        sorted_indices = np.argsort(importance_values)
        
        # 准备数据
        sorted_params = [params[i] for i in sorted_indices]
        sorted_importances = [importance_values[i] for i in sorted_indices]
        
        # 创建色彩映射
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(sorted_params)))
        
        # 水平条形图
        bars = ax.barh(sorted_params, sorted_importances, color=colors)
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            width = bar.get_width()
            if width >= 0.01:  # 只标注重要性大于1%的参数
                ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                       f'{width:.3f}', va='center', fontsize=10)
        
        # 设置标题和标签
        ax.set_xlabel('Relative Importance', fontweight='bold')
        ax.set_ylabel('Parameter', fontweight='bold')
        ax.set_title('Hyperparameter Importance', fontweight='bold')
        
        # 美化图表
        ax.grid(True, linestyle='--', axis='x', alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color('lightgray')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        filepath = os.path.join(run_plot_dir, "param_importances.png")
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"参数重要性图保存至 {filepath}")
        plt.close()
        
        # 保存数据到CSV文件
        data = {
            'Parameter': sorted_params,
            'Importance': sorted_importances
        }
        df = pd.DataFrame(data)
        csv_filepath = os.path.join(run_plot_dir, "param_importances.csv")
        df.to_csv(csv_filepath, index=False)
        print(f"参数重要性数据保存至 {csv_filepath}")
    except Exception as e:
        print(f"无法绘制参数重要性: {e}")

def reconstruct_hidden_dims(network_pattern: str, start_dim_idx: int, hidden_dim_size: int, funnel_step: int = None) -> list:
    """
    从保存的参数重建隐藏层维度结构
    
    参数:
        network_pattern: 网络模式 ('decreasing', 'funnel', 'gradual')
        start_dim_idx: 起始维度索引
        hidden_dim_size: 隐藏层数量
        funnel_step: 漏斗模式的步长 (仅funnel模式需要)
    
    返回:
        hidden_dim: 重建的隐藏层维度列表
    """
    available_dims = [512, 384, 320, 256, 192, 160, 128, 96, 64, 32]
    hidden_dim = []
    
    if network_pattern == "decreasing":
        for i in range(hidden_dim_size):
            dim_idx = start_dim_idx + i
            if dim_idx < len(available_dims):
                hidden_dim.append(available_dims[dim_idx])
            else:
                hidden_dim.append(32)
                
    elif network_pattern == "funnel":
        if funnel_step is None:
            funnel_step = 1  # 默认步长
        for i in range(hidden_dim_size):
            dim_idx = start_dim_idx + i * funnel_step
            if dim_idx < len(available_dims):
                hidden_dim.append(available_dims[dim_idx])
            else:
                hidden_dim.append(32)
                
    elif network_pattern == "gradual":
        for i in range(hidden_dim_size):
            if i == 0:
                hidden_dim.append(available_dims[start_dim_idx])
            else:
                prev_idx = available_dims.index(hidden_dim[i-1])
                next_idx = min(prev_idx + 1, len(available_dims) - 1)
                if next_idx == prev_idx and next_idx < len(available_dims) - 1:
                    next_idx += 1
                hidden_dim.append(available_dims[next_idx])
    
    return hidden_dim

def find_best_hyperparameters(dataset: torch.utils.data.Dataset, device: torch.device, n_trials: int = 50, plot_dir: str = "plots", sample_size: int = 10000, run_id: str = None) -> tuple[dict, optuna.Study, str]:
    """
    寻找最佳超参数
    
    参数:
        dataset: 数据集
        device: 设备
        n_trials: 试验次数
        plot_dir: 图表保存目录
        sample_size: 采样大小
        run_id: 运行ID
    
    返回:
        best_params: 最佳超参数字典
        study: Optuna study对象
        run_id: 运行ID
    """
    if run_id is None:
        run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    # 创建特定于此次运行的plot_dir目录
    run_plot_dir = os.path.join(plot_dir, run_id)
    os.makedirs(run_plot_dir, exist_ok=True)
    print("\n" + "=" * 50)
    print("📊 数据集采样与图表设置".center(50))
    print("-" * 50)
    
    print(f"📂 图表将保存至: {run_plot_dir}")
    
    # 加载完整数据集
    print(f"📈 原始数据集大小: {len(dataset)} 个样本")
    
    # 智能采样：随机抽取固定大小样本
    if len(dataset) > sample_size:
        indices = torch.randperm(len(dataset))[:sample_size]
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"✂️ 采样后数据集大小: {len(dataset)} 个样本")
        print(f"   采样率: {len(dataset)/sample_size:.2%}")
    else:
        print(f"✅ 使用完整数据集: {len(dataset)} 个样本")
        print(f"   采样率: 100%")
    
    print("=" * 50 + "\n")
    
    # 创建Optuna study
    study = optuna.create_study(direction="minimize")
    
    # 设置回调函数实时更新图表
    def callback(study, trial):
        # 每5次试验更新一次图表
        if len(study.trials) % 5 == 0:
            plot_optimization_history(study=study, run_plot_dir=run_plot_dir, run_id=run_id)
            plot_param_importances(study=study, run_plot_dir=run_plot_dir, run_id=run_id)
            current_best = study.best_value
            
            # 保存当前最佳参数，包含实际网络结构
            current_best_params = {
                "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
                "trial_number": len(study.trials),
                "best_value": current_best,
                "best_params": study.best_params.copy(),  # 使用copy避免修改原对象
                "run_id": run_id
            }
            
            # 添加具体的层维度参数到best_params中，保持格式兼容
            best_trial = study.best_trial
            for attr_name, attr_value in best_trial.user_attrs.items():
                if attr_name.startswith("hidden_dim_") and attr_name != "actual_hidden_dim":
                    current_best_params["best_params"][attr_name] = attr_value
            
            # 添加实际的网络结构
            if "actual_hidden_dim" in study.best_trial.user_attrs:
                current_best_params["actual_hidden_dim"] = study.best_trial.user_attrs["actual_hidden_dim"]
            
            # 保存到临时文件
            temp_file = os.path.join(run_plot_dir, "current_best_params.json")
            with open(temp_file, 'w') as f:
                json.dump(current_best_params, f, indent=4)
            
            print("\n" + "✨" + "="*48 + "✨")
            print(f"🔍 试验进度: {len(study.trials)}/{n_trials} ({len(study.trials)/n_trials*100:.1f}%)")
            print(f"🏆 当前最佳损失: {current_best:.6f}")
            print(f"⚙️ 最佳参数配置:")
            for param, value in study.best_params.items():
                print(f"   • {param}: {value}")
            # 打印实际网络结构
            if "actual_hidden_dim" in study.best_trial.user_attrs:
                print(f"   • 实际网络结构: {study.best_trial.user_attrs['actual_hidden_dim']}")
            print(f"💾 当前最佳参数已保存至: {temp_file}")
            print("✨" + "="*48 + "✨\n")
    
    # 开始优化（方法：贝叶斯优化）
    study.optimize(lambda trial: objective(trial, dataset, device), n_trials=n_trials, callbacks=[callback])
    
    # 优化结束后绘制所有图表
    plot_optimization_history(study=study, run_plot_dir=run_plot_dir, run_id=run_id)
    plot_param_importances(study=study, run_plot_dir=run_plot_dir, run_id=run_id)
    
    # 打印最佳超参数
    print("\n" + "="*80)
    print(f"🎉 【超参数优化完成】共完成 {len(study.trials)} 次试验 🎉".center(80))
    print("="*80)
    print(f"🏆 最佳验证损失: {study.best_value:.6f}")
    print("-"*80)
    print("⚙️ 最佳超参数配置:")
    for param, value in study.best_params.items():
        print(f"  {param}: {value}")
    
    # 打印实际的网络结构
    if "actual_hidden_dim" in study.best_trial.user_attrs:
        actual_hidden_dim = study.best_trial.user_attrs["actual_hidden_dim"]
        print(f"\n🏗️ 实际网络结构:")
        print(f"  隐藏层维度: {actual_hidden_dim}")
        print(f"  网络深度: {len(actual_hidden_dim)} 层")
        print(f"  总参数数量估计: 输入层→{actual_hidden_dim[0]}→...→{actual_hidden_dim[-1]}→输出层")
    
    print("="*80 + "\n")
    
    return study.best_params, study, run_id  # 返回最佳参数、study对象和运行ID

def save_best_hyperparameters(base_dir: str, best_params: dict, run_id: str = None, filepath: str = 'best_hyperparameters.json', history_file: str = 'hyperparameter_history.json', validation_loss: float = None, study: optuna.Study = None) -> None:
    """
    保存最佳超参数和历史记录
    
    参数:
        base_dir: 基础目录
        best_params: 最佳超参数字典
        run_id: 运行ID，用于生成唯一文件名
        filepath: 最佳超参数保存文件名
        history_file: 历史记录保存文件名
        validation_loss: 验证损失值
        study: Optuna study对象，用于获取最佳试验的用户属性
    """
    os.makedirs(base_dir, exist_ok=True)
    # 如果提供了运行ID，使用它来生成唯一文件名
    if run_id is not None:
        # 为最佳参数创建运行特定的目录
        run_dir = os.path.join(base_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)
        
        # 更新最佳参数文件路径
        filepath = os.path.join(run_dir, filepath)
        
        # 更新历史文件路径（保持在base_dir下）
        history_file = os.path.join(base_dir, history_file)
    
    # 创建完整的参数记录
    params_record = best_params.copy()
    if validation_loss is not None:
        params_record["_validation_loss"] = validation_loss
    
    # 如果提供了study对象，获取最佳试验的实际网络结构
    if study is not None:
        best_trial = study.best_trial
        
        # 保存实际网络结构到用户属性
        if "actual_hidden_dim" in best_trial.user_attrs:
            params_record["actual_hidden_dim"] = best_trial.user_attrs["actual_hidden_dim"]
            print(f"✅ 已保存实际网络结构: {best_trial.user_attrs['actual_hidden_dim']}")
        
        # 重要：将具体的层维度参数添加到best_params中，保持格式兼容
        for attr_name, attr_value in best_trial.user_attrs.items():
            if attr_name.startswith("hidden_dim_") and attr_name != "actual_hidden_dim":
                params_record[attr_name] = attr_value
                print(f"✅ 已保存层维度参数: {attr_name} = {attr_value}")
    
    # 文件保存函数
    def save_json(data: dict, path: str, message: str) -> None:
        with open(path, 'w') as f:
            json.dump(data, f, indent=4)
        print(message)
    
    # 保存参数文件
    save_json(params_record, filepath, f"\n【参数保存】最佳超参数已保存至: {filepath}")
    
    # 更新历史记录
    history_record = {
        "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        "run_id": run_id,
        "params": best_params,
        "validation_loss": validation_loss
    }
    
    # 如果有实际网络结构，也加入历史记录
    if study is not None and "actual_hidden_dim" in study.best_trial.user_attrs:
        history_record["actual_hidden_dim"] = study.best_trial.user_attrs["actual_hidden_dim"]
    
    # 读取现有历史记录
    history = []
    if os.path.exists(history_file):
        try:
            with open(history_file, 'r') as f:
                history = json.load(f)
        except:
            pass
    
    # 添加并保存历史记录
    history.append(history_record)
    save_json(history, history_file, f"【历史记录】超参数历史记录已更新: {history_file}")
    
    # 打印统计信息
    print("\n" + "="*50)
    print("📊 【历史记录统计】".center(48))
    print("-"*50)
    print(f"✅ 成功添加新的超参数记录")
    print(f"📈 当前历史记录总数: {len(history)} 条")
    print(f"📁 历史文件路径: {history_file}")
    print("="*50 + "\n")

if __name__ == "__main__":
    # 生成唯一运行ID
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    base_dir = os.path.join("result", "hpo")
    plot_dir = os.path.join("result", "hpo")
    # 设置设备
    device = check_device()
    # 如果是在macOS上，使用cpu
    import sys
    device = "cpu" if sys.platform == "darwin" else device
    # 设置试验次数
    n_trials = 100
    # 设置采样大小 苹果Mac使用1000，其他使用100000
    sample_size = 1000 if sys.platform == "darwin" else 100000
    # 设置设置数据集
    load_data_pt = os.path.join("data", "merged_train_filtered.pt")
    # 加载数据
    dataset = load_data(load_data_pt, device)
    print("\n" + "="*80)
    print("🚀 【GNN超参数优化】开始优化过程 🚀".center(80))
    print("="*80)
    print(f"📂 【结果保存路径】{base_dir}")
    print(f"📊 【图表保存路径】{plot_dir}")
    print(f"🔑 【运行ID】{run_id}")
    print(f"📂 【数据路径】{load_data_pt}")
    print(f"💻 【设备】{device}")
    print("-"*80)
    
    # 开始 归一化数据集
    param_file_path = os.path.join("normalize_param.txt")
    if not os.path.exists(param_file_path):
        print("\n" + "="*50)
        print("📝 【归一化参数生成】".center(48))
        print("-"*50)
        print("❗ 归一化参数文件不存在，正在生成...")
        # 加载完整的训练集
        full_train_dataset = load_data("data/merged_train.pt", device)
        generate_normalize_param(train_dataset=full_train_dataset, device=device, param_file=param_file_path)
        print("✅ 归一化参数文件已成功生成")
        print("="*50)
    
    # 归一化数据集
    print("\n" + "="*50)
    print("🔄 【数据集归一化】".center(48))
    print("-"*50)
    print("⏳ 正在对数据集进行归一化处理...")
    normalize(train_dataset=dataset, device=device, param_file_path=param_file_path)
    print("✅ 数据集归一化完成")
    print("="*50)
    
    # 执行优化
    print(f"🔍 【优化配置】将进行 {n_trials} 次试验，采样大小为 {sample_size:,}")
    print("="*80 + "\n")
    
    # 执行优化
    print("⏳ 开始超参数搜索过程...")
    best_params, study, run_id = find_best_hyperparameters(dataset=dataset, device=device, n_trials=n_trials, plot_dir=plot_dir, sample_size=sample_size, run_id=run_id)
    print("✅ 超参数优化完成")
    print("="*50)
    
    # 保存最佳超参数，包括验证损失
    print(f"💾 正在保存最佳超参数配置...")
    save_best_hyperparameters(base_dir=base_dir, best_params=best_params, run_id=run_id, validation_loss=study.best_value, study=study)
    print(f"✅ 最佳验证损失: {study.best_value:.6f}")
    print("="*50)
    # 完成
    print("\n" + "="*80)
    print("🎉 【GNN超参数优化】已完成全部优化过程 🎉".center(80))
    print("-"*80)
    print(f"📊 最佳超参数已保存，可用于模型训练")
    print(f"🔑 运行ID: {run_id}")
    print("="*80) 