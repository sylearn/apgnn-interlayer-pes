"""
迁移学习实验 - Ratio 扫描版本
=====================================
本脚本用于系统性地评估预训练模型在不同训练数据占比下的优势。

核心功能：
1. 在多种训练数据占比 (ratio: 0.1~0.9) 下自动重复实验
2. 对比 pretrain vs no-pretrain 的性能差异
3. 生成三类可视化图表：
   - 图A：主结果曲线图 (x=ratio, y=指标)
   - 图B：优势差值图 (ΔMetric)
   - 图C：相对提升百分比图

作者: GNN_for_PES Project
日期: 2026-01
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

# Ratio 扫描配置
RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # 训练集占比范围

# 是否使用预训练模型的两种设置
IS_USE_PRETRAINED_MODEL = [True, False]  # True=预训练, False=随机初始化

# ============================================================================
# 工具函数
# ============================================================================

def print_experiment_header():
    """打印实验头部信息"""
    print("\n" + "="*80)
    print("🔬 迁移学习实验 - Ratio 扫描版本")
    print("="*80)
    print(f"📊 Ratio 扫描范围: {RATIOS}")
    print(f"🔄 对比设置: Pretrained vs Random Initialized")
    print("="*80 + "\n")


def print_data_info_of_fine_tune(train_dataset, test_dataset, ratio, hidden_dim, num_layers, 
                                  num_epochs, graph_type, feature_dim, edge_dim, dropout_rate, learning_rate):
    """打印微调数据信息"""
    print("📊 ====== 模型训练配置信息 ====== 📊")
    print(f"🔢 训练集大小: {len(train_dataset)}")
    print(f"🧪 测试集大小: {len(test_dataset)}")
    print(f"📈 训练集占比 (ratio): {ratio:.1%}")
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


def split_dataset_by_ratio(test_dataset_original, ratio, seed=42, sampling_method='uniform'):
    """
    根据 ratio 比例从数据集中划分训练集和测试集
    
    参数:
        test_dataset_original: 原始数据集
        ratio: 训练集占比 (0.0~1.0)
        seed: 随机种子
        sampling_method: 抽样方法，'random'(随机) 或 'uniform'(等距离/分层抽样)
    
    返回:
        train_samples: 训练样本列表
        test_samples: 测试样本列表
    """
    total_size = len(test_dataset_original)
    train_size = max(1, int(total_size * ratio))  # 至少1个样本
    train_size = min(train_size, total_size - 1)  # 至少保留1个测试样本
    
    if sampling_method == 'random':
        random.seed(seed)
        selected_indices = random.sample(range(total_size), train_size)
    elif sampling_method == 'uniform':
        # 等距离抽样：根据y值排序后均匀采样
        y_values = [test_dataset_original[i].y.item() for i in range(total_size)]
        sorted_indices = sorted(range(len(y_values)), key=lambda i: y_values[i])
        
        interval = len(sorted_indices) / train_size
        selected_indices = []
        for i in range(train_size):
            idx = int(i * interval + interval / 2)
            idx = min(idx, len(sorted_indices) - 1)
            selected_indices.append(sorted_indices[idx])
    else:
        raise ValueError(f"不支持的抽样方法: {sampling_method}")
    
    train_samples = [test_dataset_original[i] for i in selected_indices]
    test_indices = list(set(range(total_size)) - set(selected_indices))
    test_samples = [test_dataset_original[i] for i in test_indices]
    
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
# 可视化函数 - 核心图表
# ============================================================================

def plot_figure_a_main_curves(results_df, save_dir, metric_columns=None):
    """
    图A：主结果曲线图
    x = ratio, y = 各指标值
    两条曲线对比：pretrain vs nopretrain
    """
    if metric_columns is None:
        metric_columns = ['mae_test', 'rmse_test', 'final_test_loss', 'r2_test']
    
    metric_labels = {
        'mae_test': 'MAE (meV/Å²)',
        'rmse_test': 'RMSE (meV/Å²)',
        'final_test_loss': 'Test Loss (MSE)',
        'r2_test': 'R² Score',
        'best_test_loss': 'Best Test Loss',
        'num_epochs': 'Training Epochs'
    }
    
    # ========== 保存图A的原始数据 ==========
    figure_a_data = []
    
    n_metrics = len(metric_columns)
    n_cols = min(2, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 5*n_rows), facecolor='white')
    if n_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_metrics > 1 else [axes]
    
    fig.suptitle('Figure A: Performance vs Training Ratio\n(Pretrained vs Random Initialized)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    colors = {'pretrained': '#2E86AB', 'random': '#E94F37'}  # 蓝色=预训练, 红色=随机
    markers = {'pretrained': 'o', 'random': 's'}
    
    for idx, metric in enumerate(metric_columns):
        ax = axes[idx]
        
        # 分组统计
        pretrained_data = results_df[results_df['model_type'] == 'pretrained'].groupby('ratio')[metric].agg(['mean', 'std'])
        random_data = results_df[results_df['model_type'] == 'random'].groupby('ratio')[metric].agg(['mean', 'std'])
        
        # 收集数据用于保存
        for r in pretrained_data.index:
            figure_a_data.append({
                'ratio': r,
                'metric': metric,
                'model_type': 'pretrained',
                'mean': pretrained_data.loc[r, 'mean'],
                'std': pretrained_data.loc[r, 'std']
            })
        for r in random_data.index:
            figure_a_data.append({
                'ratio': r,
                'metric': metric,
                'model_type': 'random',
                'mean': random_data.loc[r, 'mean'],
                'std': random_data.loc[r, 'std']
            })
        
        # 绘制预训练曲线
        ax.errorbar(pretrained_data.index, pretrained_data['mean'], yerr=pretrained_data['std'],
                   color=colors['pretrained'], marker=markers['pretrained'], 
                   linewidth=2.5, markersize=8, capsize=4, capthick=1.5,
                   label='Pretrained', alpha=0.9)
        
        # 绘制随机初始化曲线
        ax.errorbar(random_data.index, random_data['mean'], yerr=random_data['std'],
                   color=colors['random'], marker=markers['random'],
                   linewidth=2.5, markersize=8, capsize=4, capthick=1.5,
                   label='Random Init', alpha=0.9)
        
        ax.set_xlabel('Training Ratio', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_labels.get(metric, metric), fontsize=12, fontweight='bold')
        ax.set_title(f'{metric_labels.get(metric, metric)}', fontsize=13, fontweight='bold', pad=10)
        
        ax.legend(loc='best', frameon=True, fancybox=True, framealpha=0.9, fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 设置x轴刻度
        ax.set_xticks(RATIOS)
        ax.set_xticklabels([f'{r:.1f}' for r in RATIOS])
    
    # 隐藏多余的子图
    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(save_dir, 'figure_a_main_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 保存图A的原始数据
    figure_a_df = pd.DataFrame(figure_a_data)
    figure_a_df.to_csv(os.path.join(save_dir, 'figure_a_data.csv'), index=False)
    print(f"✅ 图A已保存: {save_path}")
    print(f"   📊 图A数据已保存: figure_a_data.csv")


def plot_figure_b_delta_curves(results_df, save_dir, metric_columns=None):
    """
    图B：优势差值图
    x = ratio, y = ΔMetric = Metric(random) - Metric(pretrained)
    正值表示预训练更好（对于 loss/mae/rmse）
    对于 R² 则是 pretrained - random
    """
    if metric_columns is None:
        metric_columns = ['mae_test', 'rmse_test', 'final_test_loss', 'r2_test']
    
    metric_labels = {
        'mae_test': 'ΔMAE',
        'rmse_test': 'ΔRMSE', 
        'final_test_loss': 'ΔTest Loss',
        'r2_test': 'ΔR²',
        'best_test_loss': 'ΔBest Loss',
        'num_epochs': 'ΔEpochs'
    }
    
    # 对于这些指标，"越小越好"，所以差值 = random - pretrained > 0 表示预训练好
    lower_is_better = ['mae_test', 'rmse_test', 'final_test_loss', 'best_test_loss']
    
    # ========== 保存图B的原始数据 ==========
    figure_b_data = []
    
    n_metrics = len(metric_columns)
    n_cols = min(2, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 5*n_rows), facecolor='white')
    if n_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_metrics > 1 else [axes]
    
    fig.suptitle('Figure B: Improvement (Δ) by Pretraining\n(Positive = Pretrained is Better)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    for idx, metric in enumerate(metric_columns):
        ax = axes[idx]
        
        # 计算每个ratio下的差值
        pretrained_data = results_df[results_df['model_type'] == 'pretrained'].groupby('ratio')[metric].agg(['mean', 'std'])
        random_data = results_df[results_df['model_type'] == 'random'].groupby('ratio')[metric].agg(['mean', 'std'])
        
        ratios = sorted(set(pretrained_data.index) & set(random_data.index))
        
        deltas = []
        delta_stds = []
        for r in ratios:
            if metric in lower_is_better:
                # 对于越小越好的指标：Δ = random - pretrained
                delta = random_data.loc[r, 'mean'] - pretrained_data.loc[r, 'mean']
            else:
                # 对于越大越好的指标（如R²）：Δ = pretrained - random
                delta = pretrained_data.loc[r, 'mean'] - random_data.loc[r, 'mean']
            
            # 误差传播：两个独立测量的差的标准差
            delta_std = np.sqrt(pretrained_data.loc[r, 'std']**2 + random_data.loc[r, 'std']**2)
            deltas.append(delta)
            delta_stds.append(delta_std)
            
            # 收集数据用于保存
            figure_b_data.append({
                'ratio': r,
                'metric': metric,
                'delta': delta,
                'delta_std': delta_std,
                'pretrained_mean': pretrained_data.loc[r, 'mean'],
                'pretrained_std': pretrained_data.loc[r, 'std'],
                'random_mean': random_data.loc[r, 'mean'],
                'random_std': random_data.loc[r, 'std']
            })
        
        # 绘制差值曲线
        colors = ['#27ae60' if d > 0 else '#e74c3c' for d in deltas]
        ax.bar(ratios, deltas, width=0.06, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
        ax.errorbar(ratios, deltas, yerr=delta_stds, fmt='none', color='black', capsize=4, capthick=1.5)
        
        # 添加零线
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, zorder=0)
        
        # 添加数值标签
        for i, (r, d) in enumerate(zip(ratios, deltas)):
            va = 'bottom' if d >= 0 else 'top'
            offset = 0.01 * max(abs(max(deltas)), abs(min(deltas))) if deltas else 0.01
            y_pos = d + offset if d >= 0 else d - offset
            ax.text(r, y_pos, f'{d:.4f}', ha='center', va=va, fontsize=9, fontweight='bold')
        
        ax.set_xlabel('Training Ratio', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_labels.get(metric, f'Δ{metric}'), fontsize=12, fontweight='bold')
        ax.set_title(f'{metric_labels.get(metric, f"Δ{metric}")} (Positive = Pretrained Better)', 
                     fontsize=12, fontweight='bold', pad=10)
        
        ax.grid(True, linestyle='--', alpha=0.3, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xticks(RATIOS)
        ax.set_xticklabels([f'{r:.1f}' for r in RATIOS])
    
    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(save_dir, 'figure_b_delta_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 保存图B的原始数据
    figure_b_df = pd.DataFrame(figure_b_data)
    figure_b_df.to_csv(os.path.join(save_dir, 'figure_b_data.csv'), index=False)
    print(f"✅ 图B已保存: {save_path}")
    print(f"   📊 图B数据已保存: figure_b_data.csv")


def plot_figure_c_relative_improvement(results_df, save_dir, metric_columns=None):
    """
    图C：相对提升百分比图
    x = ratio, y = RelImprovement = (Metric_base - Metric_pre) / Metric_base * 100%
    用于回答"预训练在小样本区域提升更显著吗？"
    """
    if metric_columns is None:
        metric_columns = ['mae_test', 'rmse_test', 'final_test_loss', 'r2_test']
    
    metric_labels = {
        'mae_test': 'MAE Improvement (%)',
        'rmse_test': 'RMSE Improvement (%)',
        'final_test_loss': 'Test Loss Improvement (%)',
        'r2_test': 'R² Improvement (%)',
        'best_test_loss': 'Best Loss Improvement (%)',
        'num_epochs': 'Epochs Reduction (%)'
    }
    
    lower_is_better = ['mae_test', 'rmse_test', 'final_test_loss', 'best_test_loss', 'num_epochs']
    
    # ========== 保存图C的原始数据 ==========
    figure_c_data = []
    
    n_metrics = len(metric_columns)
    n_cols = min(2, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 5*n_rows), facecolor='white')
    if n_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_metrics > 1 else [axes]
    
    fig.suptitle('Figure C: Relative Improvement by Pretraining (%)\n(Higher = Better Pretraining Advantage)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    for idx, metric in enumerate(metric_columns):
        ax = axes[idx]
        
        pretrained_data = results_df[results_df['model_type'] == 'pretrained'].groupby('ratio')[metric].mean()
        random_data = results_df[results_df['model_type'] == 'random'].groupby('ratio')[metric].mean()
        
        ratios = sorted(set(pretrained_data.index) & set(random_data.index))
        
        improvements = []
        for r in ratios:
            baseline = random_data.loc[r]
            pretrained_val = pretrained_data.loc[r]
            
            if abs(baseline) < 1e-10:
                improvement = 0
            elif metric in lower_is_better:
                # 越小越好：improvement = (baseline - pretrained) / baseline * 100
                improvement = (baseline - pretrained_val) / abs(baseline) * 100
            else:
                # 越大越好（如R²）：improvement = (pretrained - baseline) / |baseline| * 100
                improvement = (pretrained_val - baseline) / abs(baseline) * 100
            
            improvements.append(improvement)
            
            # 收集数据用于保存
            figure_c_data.append({
                'ratio': r,
                'metric': metric,
                'relative_improvement_pct': improvement,
                'pretrained_mean': pretrained_val,
                'random_mean': baseline
            })
        
        # 绘制相对提升曲线
        colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]
        bars = ax.bar(ratios, improvements, width=0.06, color=colors, alpha=0.7, 
                     edgecolor='black', linewidth=1)
        
        # 添加零线
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, zorder=0)
        
        # 添加趋势线
        if len(ratios) > 1:
            z = np.polyfit(ratios, improvements, 1)
            p = np.poly1d(z)
            ax.plot(ratios, p(ratios), '--', color='#3498db', linewidth=2, alpha=0.7, 
                   label=f'Trend (slope={z[0]:.2f})')
            ax.legend(loc='best', fontsize=10)
        
        # 添加数值标签
        for r, imp in zip(ratios, improvements):
            va = 'bottom' if imp >= 0 else 'top'
            offset = 1 if imp >= 0 else -1
            ax.text(r, imp + offset, f'{imp:.1f}%', ha='center', va=va, fontsize=9, fontweight='bold')
        
        ax.set_xlabel('Training Ratio', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_labels.get(metric, f'{metric} Improvement (%)'), fontsize=12, fontweight='bold')
        ax.set_title(f'{metric_labels.get(metric, metric)}', fontsize=12, fontweight='bold', pad=10)
        
        ax.grid(True, linestyle='--', alpha=0.3, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xticks(RATIOS)
        ax.set_xticklabels([f'{r:.1f}' for r in RATIOS])
    
    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(save_dir, 'figure_c_relative_improvement.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 保存图C的原始数据
    figure_c_df = pd.DataFrame(figure_c_data)
    figure_c_df.to_csv(os.path.join(save_dir, 'figure_c_data.csv'), index=False)
    print(f"✅ 图C已保存: {save_path}")
    print(f"   📊 图C数据已保存: figure_c_data.csv")


def plot_summary_heatmap(results_df, save_dir):
    """
    汇总热力图：展示不同ratio下各指标的提升百分比
    """
    metrics = ['mae_test', 'rmse_test', 'final_test_loss', 'r2_test']
    metric_labels = ['MAE', 'RMSE', 'Test Loss', 'R²']
    lower_is_better = ['mae_test', 'rmse_test', 'final_test_loss']
    
    improvements_matrix = []
    heatmap_data = []  # 用于保存热力图数据
    
    for metric_idx, metric in enumerate(metrics):
        pretrained_data = results_df[results_df['model_type'] == 'pretrained'].groupby('ratio')[metric].mean()
        random_data = results_df[results_df['model_type'] == 'random'].groupby('ratio')[metric].mean()
        
        ratios = sorted(set(pretrained_data.index) & set(random_data.index))
        
        row_improvements = []
        for r in ratios:
            baseline = random_data.loc[r]
            pretrained_val = pretrained_data.loc[r]
            
            if abs(baseline) < 1e-10:
                improvement = 0
            elif metric in lower_is_better:
                improvement = (baseline - pretrained_val) / abs(baseline) * 100
            else:
                improvement = (pretrained_val - baseline) / abs(baseline) * 100
            
            row_improvements.append(improvement)
            
            # 收集数据用于保存
            heatmap_data.append({
                'metric': metric,
                'metric_label': metric_labels[metric_idx],
                'ratio': r,
                'improvement_pct': improvement,
                'pretrained_mean': pretrained_val,
                'random_mean': baseline
            })
        
        improvements_matrix.append(row_improvements)
    
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
    
    improvements_array = np.array(improvements_matrix)
    
    # 创建热力图
    im = ax.imshow(improvements_array, cmap='RdYlGn', aspect='auto', vmin=-50, vmax=50)
    
    ax.set_xticks(np.arange(len(ratios)))
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_xticklabels([f'{r:.1f}' for r in ratios], fontsize=11)
    ax.set_yticklabels(metric_labels, fontsize=11)
    
    ax.set_xlabel('Training Ratio', fontsize=12, fontweight='bold')
    ax.set_ylabel('Metric', fontsize=12, fontweight='bold')
    ax.set_title('Pretraining Improvement Heatmap (%)\n(Green = Pretrained Better)', 
                 fontsize=14, fontweight='bold', pad=15)
    
    # 添加数值标签
    for i in range(len(metrics)):
        for j in range(len(ratios)):
            val = improvements_array[i, j]
            color = 'white' if abs(val) > 25 else 'black'
            ax.text(j, i, f'{val:.1f}%', ha='center', va='center', color=color, fontsize=10, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Improvement (%)', fontsize=11)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'summary_heatmap.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 保存热力图的原始数据
    heatmap_df = pd.DataFrame(heatmap_data)
    heatmap_df.to_csv(os.path.join(save_dir, 'heatmap_data.csv'), index=False)
    
    # 额外保存为矩阵格式 (更方便Excel查看)
    heatmap_matrix = pd.DataFrame(
        improvements_matrix, 
        index=metric_labels, 
        columns=[f'ratio_{r:.1f}' for r in ratios]
    )
    heatmap_matrix.to_csv(os.path.join(save_dir, 'heatmap_matrix.csv'))
    
    print(f"✅ 汇总热力图已保存: {save_path}")
    print(f"   📊 热力图数据已保存: heatmap_data.csv, heatmap_matrix.csv")


def plot_all_figures(results_df, save_dir):
    """生成所有可视化图表"""
    print("\n📊 开始生成可视化图表...")
    
    # 确保目录存在
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 图A: 主结果曲线
    plot_figure_a_main_curves(results_df, save_dir)
    
    # 图B: 差值图
    plot_figure_b_delta_curves(results_df, save_dir)
    
    # 图C: 相对提升百分比
    plot_figure_c_relative_improvement(results_df, save_dir)
    
    # 汇总热力图
    plot_summary_heatmap(results_df, save_dir)
    
    print("✅ 所有可视化图表生成完成!")


# ============================================================================
# 主训练循环
# ============================================================================

def run_single_experiment(material_dataset, ratio, use_pretrained, params, device, 
                           pretrained_model_path, info_name):
    """
    运行单次实验
    
    参数:
        material_dataset: 当前材料的数据集
        ratio: 训练集占比
        use_pretrained: 是否使用预训练模型
        params: 模型参数
        device: 计算设备
        pretrained_model_path: 预训练模型路径
        info_name: 材料名称
    
    返回:
        result_dict: 包含所有指标的结果字典
    """
    # 提取参数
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
    
    # 获取特征维度
    feature_dim = material_dataset[0].x.shape[1]
    edge_dim = material_dataset[0].edge_attr.shape[1]
    
    # 数据划分
    train_dataset, test_dataset = split_dataset_by_ratio(
        material_dataset, ratio=ratio, seed=42, sampling_method='uniform'
    )
    
    if len(train_dataset) < 1 or len(test_dataset) < 1:
        return None
    
    # 创建数据加载器
    train_loader, test_loader, _ = data_loader(material_dataset, train_dataset, test_dataset, batch_size)
    
    # 学习率设置
    # 注意：预训练和随机初始化使用相同学习率，让两者在公平条件下对比
    # 原来预训练用 0.1x 学习率是为了"保护"预训练知识，但这在大样本下反而限制了优化
    # 如果需要更保守的微调策略，可以改回 learning_rate * 0.1
    learning_rate_actual = learning_rate  # 两种方法使用相同学习率
    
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
    
    # 加载预训练权重（如果需要）
    if use_pretrained:
        model_file = find_pretrained_model(pretrained_model_path)
        model.load_state_dict(torch.load(model_file, map_location=device))
    
    # 优化器和损失函数
    criterion = nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate_actual, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=learning_rate_decay,
        patience=learning_update_epoch, min_lr=learning_rate_min
    )
    
    # 早停设置
    early_stopping_patience = 30
    early_stopping_counter = 0
    best_test_loss = float('inf')
    best_epoch = 0
    best_metrics = {}
    
    # 训练循环
    for epoch in range(num_epochs):
        avg_train_loss, _, _, r2_train, mae_train, rmse_train = train_epoch(
            model, optimizer, train_loader, criterion, device
        )
        
        avg_test_loss, _, _, r2_test, mae_test, rmse_test = evaluate_model(
            model, test_loader, criterion, device
        )
        
        scheduler.step(avg_test_loss)
        
        # 记录最佳模型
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
    
    # 构建结果字典
    result_dict = {
        'info': info_name,
        'ratio': ratio,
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
    
    # 预训练模型配置
    train_base_path = os.path.join('result', 'training')
    train_run_id = '20250429_172947_c84196df'
    print(f"✅ 使用训练模型ID: {train_run_id}")
    
    # 加载参数
    train_model_path = os.path.join(train_base_path, train_run_id, 'model')
    params = load_best_params(model_path=train_model_path)
    
    # 创建输出目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    base_path = os.path.join('result', 'transfer_ratio_scan', run_id)
    
    data_dir = os.path.join(base_path, 'data')
    figures_dir = os.path.join(base_path, 'figures')
    model_dir = os.path.join(base_path, 'model')
    
    for dir_path in [data_dir, figures_dir, model_dir]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
    
    print(f"🚀 当前运行ID: {run_id}")
    print(f"📂 结果保存目录: {base_path}")
    
    # 检查设备
    device = check_device()
    print(f"✅ 使用计算设备: {device}")
    
    # 加载数据
    test_dataset_original = load_data(load_data_pt, device)
    feature_dim, edge_dim = get_dim(test_dataset_original)
    
    # 归一化
    param_file_path = "normalize_param.txt"
    if os.path.exists(param_file_path):
        print(f"✅ 使用归一化参数文件: {param_file_path}")
        normalize(test_dataset_original, None, device, param_file_path=param_file_path)
    else:
        print(f"⚠️ 归一化参数文件不存在，使用默认归一化")
        normalize(test_dataset_original, None, device)
    
    # 保存实验配置
    experiment_config = {
        'run_id': run_id,
        'timestamp': timestamp,
        'train_model_id': train_run_id,
        'data_file': load_data_pt,
        'seed': seed,
        'ratios': RATIOS,
        'params': params,
        'device': str(device)
    }
    with open(os.path.join(data_dir, 'experiment_config.json'), 'w', encoding='utf-8') as f:
        json.dump(experiment_config, f, indent=4, ensure_ascii=False)
    
    # 获取所有材料
    info_list = sorted(list(set([item.info for item in test_dataset_original])))
    print(f"📊 共有 {len(info_list)} 种材料")
    
    # 存储所有结果
    all_results = []
    failed_experiments = []
    
    # ========== 主实验循环 ==========
    total_experiments = len(info_list) * len(RATIOS) * len(IS_USE_PRETRAINED_MODEL)
    experiment_count = 0
    
    for info in tqdm(info_list, desc="处理材料"):
        # 筛选当前材料数据
        material_dataset = [item for item in test_dataset_original if item.info == info]
        data_size = len(material_dataset)
        
        if data_size < 10:
            print(f"⚠️ {info} 数据量不足({data_size}), 跳过")
            failed_experiments.append({'info': info, 'reason': f'数据量不足: {data_size}'})
            continue
        
        for ratio in RATIOS:
            for use_pretrained in IS_USE_PRETRAINED_MODEL:
                experiment_count += 1
                model_type = 'pretrained' if use_pretrained else 'random'
                
                print(f"\n[{experiment_count}/{total_experiments}] "
                      f"材料: {info}, ratio: {ratio:.1f}, 模型: {model_type}")
                
                try:
                    result = run_single_experiment(
                        material_dataset=material_dataset,
                        ratio=ratio,
                        use_pretrained=use_pretrained,
                        params=params,
                        device=device,
                        pretrained_model_path=train_model_path,
                        info_name=info
                    )
                    
                    if result:
                        all_results.append(result)
                        
                        # 实时保存结果
                        results_df = pd.DataFrame(all_results)
                        results_df.to_csv(os.path.join(data_dir, 'all_results.csv'), index=False)
                        
                except Exception as e:
                    print(f"❌ 实验失败: {str(e)}")
                    failed_experiments.append({
                        'info': info, 'ratio': ratio, 'model_type': model_type,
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
    
    # 保存最终结果
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(os.path.join(data_dir, 'all_results.csv'), index=False)
        
        # 生成最终图表
        plot_all_figures(results_df, figures_dir)
        
        # 打印统计摘要
        print("\n📊 实验统计摘要:")
        print("-"*60)
        
        for ratio in RATIOS:
            ratio_data = results_df[results_df['ratio'] == ratio]
            pretrained = ratio_data[ratio_data['model_type'] == 'pretrained']['mae_test'].mean()
            random_init = ratio_data[ratio_data['model_type'] == 'random']['mae_test'].mean()
            improvement = (random_init - pretrained) / random_init * 100
            print(f"Ratio {ratio:.1f}: MAE(Pre)={pretrained:.4f}, MAE(Rand)={random_init:.4f}, "
                  f"提升={improvement:.2f}%")
        
        print("-"*60)
    
    # 保存失败记录
    if failed_experiments:
        failed_df = pd.DataFrame(failed_experiments)
        failed_df.to_csv(os.path.join(data_dir, 'failed_experiments.csv'), index=False)
        print(f"\n⚠️ {len(failed_experiments)} 个实验失败，详见: failed_experiments.csv")
    
    # 保存实验摘要
    summary = {
        'total_materials': len(info_list),
        'total_ratios': len(RATIOS),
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

