"""
迁移学习实验 - 样本数扫描版本
=====================================
系统性评估预训练模型在不同微调样本数下相对于随机初始化的性能优势。

核心功能：
1. 在 10 个样本量梯度 (20, 40, …, 200) 下对全部验证材料执行微调实验
2. 对比 pretrained vs from-scratch 两种初始化策略
3. 生成 Nature 风格可视化（仅 CSV + PNG）：
   - fig_main_comparison    : MAE / RMSE 性能对比曲线
   - fig_transfer_advantage : ΔMAE 绝对改善 + 相对改善百分比
   - fig_all_metrics        : MAE / RMSE / R² / Loss 综合网格（SI）

作者: GNN_for_PES Project
日期: 2026-03
"""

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
from utils import (plot_loss_subplot, plot_predict_subplot, plot_loss_predict_merge, 
                   plot_predict_merge, check_path, check_device, get_dim, load_data)
from GNN_Model import GNN, normalize

# ============================================================================
# 配置参数区域
# ============================================================================

# 样本数扫描配置
SAMPLE_SIZES = list(range(20, 201, 20))

# 是否使用预训练模型的两种设置
IS_USE_PRETRAINED_MODEL = [True, False]  # True=预训练, False=随机初始化

# ============================================================================
# 工具函数
# ============================================================================

def print_experiment_header():
    """打印实验头部信息"""
    print("\n" + "="*80)
    print("🔬 迁移学习实验 - 样本数扫描版本")
    print("="*80)
    print(f"📊 样本数扫描范围: {SAMPLE_SIZES[0]} ~ {SAMPLE_SIZES[-1]}，步长: {SAMPLE_SIZES[1]-SAMPLE_SIZES[0]}")
    print(f"🔄 对比设置: Pretrained vs Random Initialized")
    print("="*80 + "\n")


def print_data_info_of_fine_tune(train_dataset, test_dataset, sample_size, hidden_dim, num_layers, 
                                  num_epochs, graph_type, feature_dim, edge_dim, dropout_rate, learning_rate):
    """打印微调数据信息"""
    print("📊 ====== 模型训练配置信息 ====== 📊")
    print(f"🔢 训练集大小: {len(train_dataset)}")
    print(f"🧪 测试集大小: {len(test_dataset)}")
    print(f"📈 目标样本数: {sample_size}")
    print(f"🧠 网络结构: {hidden_dim}")
    print(f"🔍 网络层数: {num_layers}")
    print(f"🔁 训练轮数: {num_epochs}")
    print(f"📈 图类型: {graph_type}")
    print(f"⚙️ 特征维度: {feature_dim}")
    print(f"🔗 边维度: {edge_dim}")
    print(f"💧 dropout率: {dropout_rate}")
    print(f"📉 学习率: {learning_rate}")
    print("✨" + "="*30 + "✨")


def data_loader(dataset, train_dataset, test_dataset, batch_size):
    """创建数据加载器"""
    train_batch_size = min(batch_size, len(train_dataset))
    test_batch_size = min(batch_size, len(test_dataset))
    dataset_batch_size = min(batch_size, len(dataset))
    
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False, drop_last=False)
    dataset_loader = DataLoader(dataset, batch_size=dataset_batch_size, shuffle=False, drop_last=False)
    
    return train_loader, test_loader, dataset_loader


def split_dataset_by_sample_size(dataset_original, sample_size, seed=42, sampling_method='uniform'):
    """
    根据固定样本数从数据集中划分训练集和测试集
    
    参数:
        dataset_original: 原始数据集
        sample_size: 训练集样本数
        seed: 随机种子
        sampling_method: 抽样方法，'random'(随机) 或 'uniform'(等距离/分层抽样)
    
    返回:
        train_samples: 训练样本列表
        test_samples: 测试样本列表
    """
    total_size = len(dataset_original)
    train_size = min(sample_size, total_size - 1)  # 确保至少保留1个测试样本
    train_size = max(1, train_size)  # 至少1个训练样本
    
    if sampling_method == 'random':
        random.seed(seed)
        selected_indices = random.sample(range(total_size), train_size)
    elif sampling_method == 'uniform':
        # 等距离抽样：根据y值排序后均匀采样
        y_values = [dataset_original[i].y.item() for i in range(total_size)]
        sorted_indices = sorted(range(len(y_values)), key=lambda i: y_values[i])
        
        interval = len(sorted_indices) / train_size
        selected_indices = []
        for i in range(train_size):
            idx = int(i * interval + interval / 2)
            idx = min(idx, len(sorted_indices) - 1)
            selected_indices.append(sorted_indices[idx])
    else:
        raise ValueError(f"不支持的抽样方法: {sampling_method}")
    
    train_samples = [dataset_original[i] for i in selected_indices]
    test_indices = list(set(range(total_size)) - set(selected_indices))
    test_samples = [dataset_original[i] for i in test_indices]
    
    return train_samples, test_samples


def load_best_params(model_path=None):
    """加载最佳超参数"""
    default_params = {
        "ratio": 0.8,
        "hidden_dim_size": 2,
        "hidden_dim": [128, 96],
        "hidden_dim_0": 128,
        "hidden_dim_1": 96,
        "graph_type": "SAGE",
        "dropout_rate": 0.11180246399506999,
        "learning_rate": 0.004429616138482195,
        "batch_size": 128,
        "weight_decay": 0.0005909557979854045,
        "activation": "LeakyReLU",
        "num_heads": 1,
        "use_skip_connection": False,
        "aggregation": "mean",
        "pooling": "add",
        "learning_rate_decay": 0.222421467625078,
        "num_epochs": 100,
        "learning_rate_min": 1e-5,
        "learning_update_epoch": 5,
        "plot_update_epoch": 20,
    }
    
    if model_path and os.path.exists(model_path):
        param_files = []
        best_params_pattern = os.path.join(model_path, "best_params.json")
        if os.path.exists(best_params_pattern):
            param_files.append(best_params_pattern)
        
        if not param_files:
            final_params_pattern = os.path.join(model_path, "final_params.json")
            if os.path.exists(final_params_pattern):
                param_files.append(final_params_pattern)
        
        if param_files:
            profile_file = param_files[0]
            try:
                with open(profile_file, 'r') as f:
                    loaded_params = json.load(f)
                print(f"从模型目录加载参数文件成功: {profile_file}")
                
                for key, value in loaded_params.items():
                    if not key.startswith('_'):
                        default_params[key] = value
                
                if 'hidden_dim_size' in loaded_params:
                    hidden_dim = []
                    for i in range(loaded_params['hidden_dim_size']):
                        hidden_dim_key = f"hidden_dim_{i}"
                        if hidden_dim_key in loaded_params:
                            hidden_dim.append(loaded_params[hidden_dim_key])
                    default_params['hidden_dim'] = hidden_dim
                
                return default_params
            except Exception as e:
                print(f"读取参数文件出错: {e}")
    
    print("使用默认参数")
    return default_params


def find_pretrained_model(train_model_path):
    """查找预训练模型文件"""
    if not os.path.exists(train_model_path):
        print(f"【错误】未找到预训练模型目录: {train_model_path}")
        exit(1)
    
    model_files = glob.glob(f'{train_model_path}/*.pt')
    
    if not model_files:
        print(f"【错误】在目录 {train_model_path} 中未找到任何模型文件")
        exit(1)
    
    final_models = [f for f in model_files if os.path.basename(f).startswith('final')]
    if final_models:
        return final_models[0]
    
    best_models = [f for f in model_files if os.path.basename(f).startswith('best')]
    if best_models:
        return best_models[0]
    
    return model_files[0]


def train_epoch(model, optimizer, train_loader, criterion, device):
    """训练单个epoch"""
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
    
    if len(train_output) > 0 and train_output[-1].dim() == 0:
        train_output[-1] = train_output[-1].unsqueeze(0)
    if len(train_target) > 0 and train_target[-1].dim() == 0:
        train_target[-1] = train_target[-1].unsqueeze(0)
    
    train_output = torch.cat(train_output, dim=0).squeeze().detach().cpu().numpy()
    train_target = torch.cat(train_target, dim=0).squeeze().cpu().numpy()
    
    r2_train = r2_score(train_target, train_output)
    mae_train = np.mean(np.abs(train_output - train_target))
    rmse_train = np.sqrt(np.mean((train_output - train_target) ** 2))
    
    return avg_train_loss, train_output, train_target, r2_train, mae_train, rmse_train


def evaluate_model(model, test_loader, criterion, device):
    """评估模型"""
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
    
    if len(test_output) > 0 and test_output[-1].dim() == 0:
        test_output[-1] = test_output[-1].unsqueeze(0)
    if len(test_target) > 0 and test_target[-1].dim() == 0:
        test_target[-1] = test_target[-1].unsqueeze(0)
    
    test_output = torch.cat(test_output, dim=0).squeeze().detach().cpu().numpy()
    test_target = torch.cat(test_target, dim=0).squeeze().cpu().numpy()
    
    r2_test = r2_score(test_target, test_output)
    mae_test = np.mean(np.abs(test_output - test_target))
    rmse_test = np.sqrt(np.mean((test_output - test_target) ** 2))
    
    return avg_test_loss, test_output, test_target, r2_test, mae_test, rmse_test


# ============================================================================
# Nature-Style Visualization
# ============================================================================

NATURE_COLORS = {
    'pretrained': '#0072B2',
    'random': '#D55E00',
    'improvement': '#009E73',
    'neutral': '#555555',
}


def setup_nature_style():
    """Configure matplotlib rcParams for Nature-quality figures."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8,
        'axes.linewidth': 0.6,
        'axes.labelsize': 9,
        'axes.titlesize': 10,
        'axes.labelpad': 4,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.pad': 3,
        'ytick.major.pad': 3,
        'legend.fontsize': 7.5,
        'legend.frameon': False,
        'legend.handlelength': 1.5,
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'mathtext.default': 'regular',
    })


def _panel_label(ax, label, x=-0.14, y=1.06):
    """Add panel label in bold (a), (b), etc."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top', ha='left')


def _agg(results_df, metric):
    """Group by sample_size and compute mean ± std for each model_type."""
    pre = results_df[results_df['model_type'] == 'pretrained'].groupby('sample_size')[metric].agg(['mean', 'std'])
    rnd = results_df[results_df['model_type'] == 'random'].groupby('sample_size')[metric].agg(['mean', 'std'])
    sizes = sorted(set(pre.index) & set(rnd.index))
    return pre, rnd, sizes


def _style_ax(ax, xlabel='Number of fine-tuning samples', ylabel=''):
    """Apply consistent axis styling."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='both', top=False, right=False)


def plot_main_comparison(results_df, save_dir):
    """
    Main figure (Fig. A): MAE and RMSE vs fine-tuning sample size.
    Two-panel comparison — pretrained vs random initialization with
    shaded ±1 std bands.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))

    csv_rows = []
    panels = [
        (ax1, 'mae_test', 'Test MAE (meV/Å²)', '(a)'),
        (ax2, 'rmse_test', 'Test RMSE (meV/Å²)', '(b)'),
    ]

    for ax, metric, ylabel, label in panels:
        pre, rnd, sizes = _agg(results_df, metric)

        pre_mean = [pre.loc[s, 'mean'] for s in sizes]
        pre_std  = [pre.loc[s, 'std']  for s in sizes]
        rnd_mean = [rnd.loc[s, 'mean'] for s in sizes]
        rnd_std  = [rnd.loc[s, 'std']  for s in sizes]

        ax.fill_between(sizes,
                        [m - s for m, s in zip(rnd_mean, rnd_std)],
                        [m + s for m, s in zip(rnd_mean, rnd_std)],
                        color=NATURE_COLORS['random'], alpha=0.12, linewidth=0)
        ax.plot(sizes, rnd_mean, '-s',
                color=NATURE_COLORS['random'], markersize=3.5,
                markerfacecolor='white', markeredgewidth=0.8,
                linewidth=1.2, label='From scratch')

        ax.fill_between(sizes,
                        [m - s for m, s in zip(pre_mean, pre_std)],
                        [m + s for m, s in zip(pre_mean, pre_std)],
                        color=NATURE_COLORS['pretrained'], alpha=0.12, linewidth=0)
        ax.plot(sizes, pre_mean, '-o',
                color=NATURE_COLORS['pretrained'], markersize=3.5,
                markerfacecolor='white', markeredgewidth=0.8,
                linewidth=1.2, label='Pretrained')

        _style_ax(ax, ylabel=ylabel)
        ax.legend(loc='upper right')
        _panel_label(ax, label)

        for i, s in enumerate(sizes):
            csv_rows.append({
                'sample_size': s, 'metric': metric,
                'pretrained_mean': pre_mean[i], 'pretrained_std': pre_std[i],
                'random_mean': rnd_mean[i], 'random_std': rnd_std[i],
            })

    plt.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(save_dir, 'fig_main_comparison.png'),
                dpi=300, facecolor='white')
    plt.close(fig)

    pd.DataFrame(csv_rows).to_csv(
        os.path.join(save_dir, 'fig_main_comparison.csv'), index=False)
    print("  Saved: fig_main_comparison.png / .csv")


def plot_transfer_advantage(results_df, save_dir):
    """
    Transfer-learning advantage figure (Fig. B):
      (a) Absolute improvement ΔMAE = MAE_scratch − MAE_pretrained
      (b) Relative improvement (%)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))

    pre, rnd, sizes = _agg(results_df, 'mae_test')

    deltas     = [rnd.loc[s, 'mean'] - pre.loc[s, 'mean'] for s in sizes]
    delta_stds = [np.sqrt(pre.loc[s, 'std']**2 + rnd.loc[s, 'std']**2) for s in sizes]
    rel_imps   = [(rnd.loc[s, 'mean'] - pre.loc[s, 'mean']) / rnd.loc[s, 'mean'] * 100
                  if rnd.loc[s, 'mean'] > 1e-10 else 0 for s in sizes]

    # (a) ΔMAE
    ax1.fill_between(sizes,
                     [d - e for d, e in zip(deltas, delta_stds)],
                     [d + e for d, e in zip(deltas, delta_stds)],
                     color=NATURE_COLORS['improvement'], alpha=0.12, linewidth=0)
    ax1.plot(sizes, deltas, '-o',
             color=NATURE_COLORS['improvement'], markersize=3.5,
             markerfacecolor='white', markeredgewidth=0.8, linewidth=1.2)
    ax1.axhline(y=0, color='#999999', linewidth=0.5, linestyle='--')
    _style_ax(ax1, ylabel=r'$\Delta$MAE (meV/Å²)')
    _panel_label(ax1, '(a)')

    # (b) Relative improvement — bar chart with polynomial trend
    bar_width = (max(sizes) - min(sizes)) / len(sizes) * 0.72
    bars = ax2.bar(sizes, rel_imps, width=bar_width,
                   color=NATURE_COLORS['improvement'], alpha=0.55,
                   edgecolor=NATURE_COLORS['improvement'], linewidth=0.4)
    if len(sizes) > 3:
        z = np.polyfit(sizes, rel_imps, 2)
        x_smooth = np.linspace(min(sizes), max(sizes), 200)
        ax2.plot(x_smooth, np.poly1d(z)(x_smooth), '-',
                 color='#333333', linewidth=0.9, alpha=0.6)
    _style_ax(ax2, ylabel='Relative improvement (%)')
    _panel_label(ax2, '(b)')

    plt.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(save_dir, 'fig_transfer_advantage.png'),
                dpi=300, facecolor='white')
    plt.close(fig)

    csv_rows = []
    for i, s in enumerate(sizes):
        csv_rows.append({
            'sample_size': s,
            'delta_mae': deltas[i], 'delta_mae_std': delta_stds[i],
            'relative_improvement_pct': rel_imps[i],
            'pretrained_mae': pre.loc[s, 'mean'],
            'pretrained_mae_std': pre.loc[s, 'std'],
            'random_mae': rnd.loc[s, 'mean'],
            'random_mae_std': rnd.loc[s, 'std'],
        })
    pd.DataFrame(csv_rows).to_csv(
        os.path.join(save_dir, 'fig_transfer_advantage.csv'), index=False)
    print("  Saved: fig_transfer_advantage.png / .csv")


def plot_all_metrics_grid(results_df, save_dir):
    """
    Supplementary figure: 2×2 grid showing MAE, RMSE, R², and Test Loss.
    """
    configs = [
        ('mae_test',        'Test MAE (meV/Å²)',  True,  '(a)'),
        ('rmse_test',       'Test RMSE (meV/Å²)', True,  '(b)'),
        ('r2_test',         r'Test $R^2$',        False, '(c)'),
        ('final_test_loss', 'Test Loss (MSE)',     True,  '(d)'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    axes = axes.flatten()
    csv_rows = []

    for idx, (metric, ylabel, lower_better, panel) in enumerate(configs):
        ax = axes[idx]
        pre, rnd, sizes = _agg(results_df, metric)

        pre_mean = [pre.loc[s, 'mean'] for s in sizes]
        pre_std  = [pre.loc[s, 'std']  for s in sizes]
        rnd_mean = [rnd.loc[s, 'mean'] for s in sizes]
        rnd_std  = [rnd.loc[s, 'std']  for s in sizes]

        ax.fill_between(sizes,
                        [m - e for m, e in zip(rnd_mean, rnd_std)],
                        [m + e for m, e in zip(rnd_mean, rnd_std)],
                        color=NATURE_COLORS['random'], alpha=0.10, linewidth=0)
        ax.plot(sizes, rnd_mean, '-s',
                color=NATURE_COLORS['random'], markersize=3,
                markerfacecolor='white', markeredgewidth=0.6,
                linewidth=1.0, label='From scratch')

        ax.fill_between(sizes,
                        [m - e for m, e in zip(pre_mean, pre_std)],
                        [m + e for m, e in zip(pre_mean, pre_std)],
                        color=NATURE_COLORS['pretrained'], alpha=0.10, linewidth=0)
        ax.plot(sizes, pre_mean, '-o',
                color=NATURE_COLORS['pretrained'], markersize=3,
                markerfacecolor='white', markeredgewidth=0.6,
                linewidth=1.0, label='Pretrained')

        _style_ax(ax, ylabel=ylabel)
        legend_loc = 'upper right' if lower_better else 'lower right'
        ax.legend(loc=legend_loc, fontsize=6.5)
        _panel_label(ax, panel)

        for i, s in enumerate(sizes):
            csv_rows.append({
                'sample_size': s, 'metric': metric,
                'pretrained_mean': pre_mean[i], 'pretrained_std': pre_std[i],
                'random_mean': rnd_mean[i], 'random_std': rnd_std[i],
            })

    plt.tight_layout(h_pad=2.5, w_pad=2.5)
    fig.savefig(os.path.join(save_dir, 'fig_all_metrics.png'),
                dpi=300, facecolor='white')
    plt.close(fig)

    pd.DataFrame(csv_rows).to_csv(
        os.path.join(save_dir, 'fig_all_metrics.csv'), index=False)
    print("  Saved: fig_all_metrics.png / .csv")


def plot_all_figures(results_df, save_dir):
    """Generate all publication-quality figures."""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    setup_nature_style()
    print("\nGenerating publication-quality figures ...")
    plot_main_comparison(results_df, save_dir)
    plot_transfer_advantage(results_df, save_dir)
    plot_all_metrics_grid(results_df, save_dir)
    print("All figures generated.")


# ============================================================================
# 主训练循环
# ============================================================================

def run_single_experiment(material_dataset, sample_size, use_pretrained, params, device, 
                           pretrained_model_path, info_name):
    """
    运行单次实验
    """
    hidden_dim = params['hidden_dim']
    num_layers = len(hidden_dim) + 2
    graph_type = params['graph_type']
    dropout_rate = params['dropout_rate']
    learning_rate = params['learning_rate']
    batch_size = params['batch_size']
    weight_decay = params['weight_decay']
    activation = params['activation']
    num_heads = params['num_heads']
    use_skip_connection = params['use_skip_connection']
    aggregation = params['aggregation']
    pooling = params['pooling']
    learning_rate_decay = params['learning_rate_decay']
    num_epochs = params['num_epochs']
    learning_rate_min = params['learning_rate_min']
    learning_update_epoch = params['learning_update_epoch']
    
    feature_dim = material_dataset[0].x.shape[1]
    edge_dim = material_dataset[0].edge_attr.shape[1]
    
    # 数据划分 - 使用固定样本数
    train_dataset, test_dataset = split_dataset_by_sample_size(
        material_dataset, sample_size=sample_size, seed=42, sampling_method='uniform'
    )
    
    if len(train_dataset) < 1 or len(test_dataset) < 1:
        return None
    
    train_loader, test_loader, _ = data_loader(material_dataset, train_dataset, test_dataset, batch_size)
    
    # 学习率设置 - 两种方法使用相同学习率
    learning_rate_actual = learning_rate
    
    # 初始化模型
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
    
    if use_pretrained:
        model_file = find_pretrained_model(pretrained_model_path)
        model.load_state_dict(torch.load(model_file, map_location=device))
    
    criterion = nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate_actual, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=learning_rate_decay,
        patience=learning_update_epoch, min_lr=learning_rate_min
    )
    
    early_stopping_patience = 30
    early_stopping_counter = 0
    best_test_loss = float('inf')
    best_epoch = 0
    best_metrics = {}
    
    for epoch in range(num_epochs):
        avg_train_loss, _, _, r2_train, mae_train, rmse_train = train_epoch(
            model, optimizer, train_loader, criterion, device
        )
        
        avg_test_loss, _, _, r2_test, mae_test, rmse_test = evaluate_model(
            model, test_loader, criterion, device
        )
        
        scheduler.step(avg_test_loss)
        
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            best_epoch = epoch + 1
            best_metrics = {
                'r2_train': r2_train, 'mae_train': mae_train, 'rmse_train': rmse_train,
                'r2_test': r2_test, 'mae_test': mae_test, 'rmse_test': rmse_test,
                'train_loss': avg_train_loss, 'test_loss': avg_test_loss
            }
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_patience:
                break
    
    result_dict = {
        'info': info_name,
        'sample_size': sample_size,
        'model_type': 'pretrained' if use_pretrained else 'random',
        'num_epochs': epoch + 1,
        'best_epoch': best_epoch,
        'final_train_loss': avg_train_loss,
        'final_test_loss': avg_test_loss,
        'best_test_loss': best_test_loss,
        'r2_train': best_metrics.get('r2_train', r2_train),
        'r2_test': best_metrics.get('r2_test', r2_test),
        'mae_train': best_metrics.get('mae_train', mae_train),
        'mae_test': best_metrics.get('mae_test', mae_test),
        'rmse_train': best_metrics.get('rmse_train', rmse_train),
        'rmse_test': best_metrics.get('rmse_test', rmse_test),
        'train_size': len(train_dataset),
        'test_size': len(test_dataset),
        'learning_rate': learning_rate_actual
    }
    
    return result_dict


# ============================================================================
# 主函数
# ============================================================================

if __name__ == "__main__":
    print_experiment_header()
    
    # ========== 配置 ==========
    load_data_pt = 'data/merged_test_filtered.pt'
    print(f"✅ 使用数据集: {load_data_pt}")
    
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    train_base_path = os.path.join('result', 'training')
    train_run_id = '20250429_172947_c84196df'
    print(f"✅ 使用训练模型ID: {train_run_id}")
    
    train_model_path = os.path.join(train_base_path, train_run_id, 'model')
    params = load_best_params(model_path=train_model_path)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    base_path = os.path.join('result', 'transfer_sample_scan', run_id)
    
    data_dir = os.path.join(base_path, 'data')
    figures_dir = os.path.join(base_path, 'figures')
    
    for dir_path in [data_dir, figures_dir]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
    
    print(f"🚀 当前运行ID: {run_id}")
    print(f"📂 结果保存目录: {base_path}")
    
    device = check_device()
    print(f"✅ 使用计算设备: {device}")
    
    test_dataset_original = load_data(load_data_pt, device)
    feature_dim, edge_dim = get_dim(test_dataset_original)
    
    param_file_path = "normalize_param.txt"
    if os.path.exists(param_file_path):
        print(f"✅ 使用归一化参数文件: {param_file_path}")
        normalize(test_dataset_original, None, device, param_file_path=param_file_path)
    else:
        print(f"⚠️ 归一化参数文件不存在，使用默认归一化")
        normalize(test_dataset_original, None, device)
    
    experiment_config = {
        'run_id': run_id,
        'timestamp': timestamp,
        'train_model_id': train_run_id,
        'data_file': load_data_pt,
        'seed': seed,
        'sample_sizes': SAMPLE_SIZES,
        'params': params,
        'device': str(device)
    }
    with open(os.path.join(data_dir, 'experiment_config.json'), 'w', encoding='utf-8') as f:
        json.dump(experiment_config, f, indent=4, ensure_ascii=False)
    
    info_list = sorted(list(set([item.info for item in test_dataset_original])))
    print(f"📊 共有 {len(info_list)} 种材料")
    
    all_results = []
    failed_experiments = []
    
    # ========== 主实验循环 ==========
    total_experiments = len(info_list) * len(SAMPLE_SIZES) * len(IS_USE_PRETRAINED_MODEL)
    experiment_count = 0
    
    for info in tqdm(info_list, desc="处理材料"):
        material_dataset = [item for item in test_dataset_original if item.info == info]
        data_size = len(material_dataset)
        
        # 检查数据量是否足够（至少需要最大样本数+10个测试样本）
        min_required = max(SAMPLE_SIZES) + 10
        if data_size < min_required:
            print(f"⚠️ {info} 数据量不足({data_size} < {min_required}), 跳过")
            failed_experiments.append({'info': info, 'reason': f'数据量不足: {data_size} < {min_required}'})
            continue
        
        for sample_size in SAMPLE_SIZES:
            # 额外检查：确保有足够的测试样本
            if data_size - sample_size < 10:
                print(f"⚠️ {info} 在 sample_size={sample_size} 时测试样本不足, 跳过")
                continue
            
            for use_pretrained in IS_USE_PRETRAINED_MODEL:
                experiment_count += 1
                model_type = 'pretrained' if use_pretrained else 'random'
                
                print(f"\n[{experiment_count}/{total_experiments}] "
                      f"材料: {info}, 样本数: {sample_size}, 模型: {model_type}")
                
                try:
                    result = run_single_experiment(
                        material_dataset=material_dataset,
                        sample_size=sample_size,
                        use_pretrained=use_pretrained,
                        params=params,
                        device=device,
                        pretrained_model_path=train_model_path,
                        info_name=info
                    )
                    
                    if result:
                        all_results.append(result)
                        
                        results_df = pd.DataFrame(all_results)
                        results_df.to_csv(os.path.join(data_dir, 'all_results.csv'), index=False)
                        
                except Exception as e:
                    print(f"❌ 实验失败: {str(e)}")
                    failed_experiments.append({
                        'info': info, 'sample_size': sample_size, 'model_type': model_type,
                        'reason': str(e)
                    })
        
        # 每完成一个材料就更新图表
        if len(all_results) > 0:
            results_df = pd.DataFrame(all_results)
            try:
                plot_all_figures(results_df, figures_dir)
            except Exception as e:
                print(f"⚠️ 更新图表失败: {str(e)}")
    
    # ========== 最终汇总 ==========
    print("\n" + "="*80)
    print("🎉 实验完成!")
    print("="*80)
    
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(os.path.join(data_dir, 'all_results.csv'), index=False)
        
        plot_all_figures(results_df, figures_dir)
        
        print("\n📊 实验统计摘要:")
        print("-"*70)
        
        for sample_size in SAMPLE_SIZES:
            sample_data = results_df[results_df['sample_size'] == sample_size]
            if len(sample_data) == 0:
                continue
            pretrained = sample_data[sample_data['model_type'] == 'pretrained']['mae_test'].mean()
            random_init = sample_data[sample_data['model_type'] == 'random']['mae_test'].mean()
            if random_init > 0:
                improvement = (random_init - pretrained) / random_init * 100
                print(f"样本数 {sample_size:>3}: MAE(Pre)={pretrained:.4f}, MAE(Rand)={random_init:.4f}, "
                      f"提升={improvement:>+6.2f}%")
        
        print("-"*70)
    
    if failed_experiments:
        failed_df = pd.DataFrame(failed_experiments)
        failed_df.to_csv(os.path.join(data_dir, 'failed_experiments.csv'), index=False)
        print(f"\n⚠️ {len(failed_experiments)} 个实验失败，详见: failed_experiments.csv")
    
    summary = {
        'total_materials': len(info_list),
        'total_sample_sizes': len(SAMPLE_SIZES),
        'sample_sizes': SAMPLE_SIZES,
        'total_experiments': experiment_count,
        'successful_experiments': len(all_results),
        'failed_experiments': len(failed_experiments),
        'completed_time': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(os.path.join(base_path, 'experiment_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    
    print(f"\n✅ 所有结果已保存至: {base_path}")
    print(f"📊 成功实验: {len(all_results)}/{experiment_count}")
    print(f"⏰ 完成时间: {summary['completed_time']}")

