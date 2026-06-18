import os
import time
import torch
import json
import glob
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
import platform
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from utils import check_path,check_device,get_dim,load_data
from GNN_Model import GNN,normalize
"""
TODO:
    重构逻辑                        
    1. 先加载模型超参数
    2. 加载模型
    3. 加载数据集
"""
#忽略警告
import warnings
warnings.filterwarnings("ignore")

# 设置支持中文和特殊符号显示
if platform.system() == 'Darwin':
    # 设置macOS系统下的优质字体
    plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Songti SC', 'STHeiti', 'Arial Unicode MS']
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei'] # 设置字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
plt.rcParams['mathtext.fontset'] = 'cm'  # 使用Computer Modern数学字体

def set_font():
    """
    设置字体
    Returns:
        font_family: 字体列表
    """
    if platform.system() == 'Darwin':
        # 设置macOS系统下的优质字体
        font_family = [ 'Songti SC', 'STHeiti', 'Arial Unicode MS']
    else:
        font_family = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
    return font_family

    

# 设置全局绘图样式 - 学术发表级别
plt.rcParams.update({
    'font.size': 12,
    'axes.linewidth': 1.5,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05
})

# 设置学术发表用颜色方案
COLORS = {
    'primary': '#1f77b4',        # Blue
    'secondary': '#ff7f0e',      # Orange
    'highlight': '#d62728',      # Red
    'accent': '#2ca02c',         # Green
    'neutral': '#7f7f7f',        # Gray
    'dft': '#2C3E50',            # DFT data color
    'gnn': '#E74C3C',            # GNN prediction color
}


def plot_loss_subplot(train_losses, test_losses, graph_type, epoch, save_path, file_name):
    """
    绘制训练和测试损失曲线（双子图版本），学术发表级别
    参数:
        train_losses: 训练损失列表
        test_losses: 测试损失列表
        graph_type: 图表类型
        epoch: 当前训练轮次
        save_path: 保存路径
        file_name: 保存文件名
    """
    start_epoch=3
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 创建子图，移除sharey参数，让两个图表使用独立的y轴
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    
    # 计算一些统计信息，增加图表信息量
    train_min = min(train_losses)
    train_final = train_losses[-1]
    train_improvement = ((train_losses[0] - train_final) / train_losses[0]) * 100
    
    test_min = min(test_losses)
    test_final = test_losses[-1]
    test_improvement = ((test_losses[0] - test_final) / test_losses[0]) * 100
    
    # 绘制训练损失曲线 (左侧)
    epochs = np.arange(1, epoch+2)
    
    # 训练损失曲线（左侧）
    # 如果迭代数目大于start_epoch，则只从start_epoch开始画
    if len(epochs) > start_epoch:
        plot_epochs = epochs[start_epoch-1:]
        plot_losses = train_losses[start_epoch-1:]
        axes[0].plot(plot_epochs, plot_losses, 
                    color=COLORS['primary'], linewidth=2.5, 
                    marker='o', markersize=5, markevery=max(1, len(plot_epochs)//15),
                    label='Training Loss')
    else:
        axes[0].plot(epochs, train_losses, 
                    color=COLORS['primary'], linewidth=2.5, 
                    marker='o', markersize=5, markevery=max(1, len(epochs)//15),
                    label='Training Loss')
    
    # 标注最小值点
    #min_epoch = train_losses.index(train_min) + 1
    #axes[0].scatter(min_epoch, train_min, color=COLORS['highlight'], s=100, zorder=5, 
    #               label=f'Min: {train_min:.4f} (Epoch {min_epoch})')
    
    # 设置样式
    axes[0].set_xlabel('Epoch', fontweight='bold')
    axes[0].set_ylabel('Loss (MSE)', fontweight='bold')
    axes[0].set_title(f'Training Loss ({graph_type})', fontweight='bold', pad=10)
    # 设置y轴格式为普通数字
    axes[0].yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    # 设置x轴为整数
    axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # 添加网格线
    axes[0].grid(True, linestyle='--', alpha=0.3)
    
    # 添加信息文本框
    axes[0].text(1.02, 0.98, 
                 f"Initial: {train_losses[0]:.2f}\nFinal: {train_final:.2f}\nImprovement: {train_improvement:.1f}%",
                 transform=axes[0].transAxes, 
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor=COLORS['primary'], boxstyle='round,pad=0.5'),
                 ha='left', va='top', fontsize=10)
    
    # 测试损失曲线 (右侧)
    # 如果迭代数目大于start_epoch，则只从start_epoch开始画
    if len(epochs) > start_epoch:
        plot_epochs = epochs[start_epoch-1:]
        plot_losses = test_losses[start_epoch-1:]
        axes[1].plot(plot_epochs, plot_losses, 
                    color=COLORS['secondary'], linewidth=2.5, 
                    marker='s', markersize=5, markevery=max(1, len(plot_epochs)//15),
                    label='Test Loss')
    else:
        axes[1].plot(epochs, test_losses, 
                color=COLORS['secondary'], linewidth=2.5, 
                marker='s', markersize=5, markevery=max(1, len(epochs)//15),
                label='Test Loss')
    
    # 标注最小值点
    #min_epoch = test_losses.index(test_min) + 1
    #axes[1].scatter(min_epoch, test_min, color=COLORS['highlight'], s=100, zorder=5,
    #               label=f'Min: {test_min:.4f} (Epoch {min_epoch})')
    
    # 设置样式
    axes[1].set_xlabel('Epoch', fontweight='bold')
    axes[1].set_ylabel('Loss (MSE)', fontweight='bold')  # 为右侧图表添加y轴标签
    axes[1].set_title(f'Test Loss ({graph_type})', fontweight='bold', pad=10)
    # 设置y轴格式为普通数字
    axes[1].yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    # 设置x轴为整数
    axes[1].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # 添加网格线
    axes[1].grid(True, linestyle='--', alpha=0.3)
    
    # 添加信息文本框
    axes[1].text(1.02, 0.98, 
                 f"Initial: {test_losses[0]:.2f}\nFinal: {test_final:.2f}\nImprovement: {test_improvement:.1f}%",
                 transform=axes[1].transAxes, 
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor=COLORS['secondary'], boxstyle='round,pad=0.5'),
                 ha='left', va='top', fontsize=10)
    
    # 优化图例位置，避免与文本框重叠
    for ax in axes:
        ax.legend(frameon=True, fancybox=True, framealpha=0.9, 
                 loc='upper right', fontsize=10)  # 移到右下角
        # 移除上边框和右边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # 添加训练进度信息
    fig.suptitle(f'Training Progress (Epoch {epoch+1})', fontsize=16, fontweight='bold', y=0.98)
    
    # 添加数据集信息小标题
    #plt.figtext(0.5, 0.01, f"Model: {graph_type}", ha="center", fontsize=10, 
    #           bbox={"facecolor":"whitesmoke", "alpha":0.8, "pad":5, "boxstyle":"round"})
    
    # 调整子图间距，确保不重叠
    plt.subplots_adjust(wspace=0.25)
    
    # 存储大小优化
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_name = os.path.join(save_path, file_name)
    plt.savefig(save_name, dpi=300)
    plt.close()

def plot_predict_subplot(train_target, train_output, test_target, test_output, graph_type, epoch, r2_train, mae_train, r2_test, mae_test, save_path, file_name):
    """
    绘制训练和测试预测对比图（双子图版本），Nature发表级别，根据数据量动态优化显示方式
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    import os
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 清理和重置绘图设置
    plt.close('all')
    plt.style.use('default')
    font_family = set_font()
    # 设置Nature期刊级别的绘图参数
    plt.rcParams.update({
        'font.size': 11,
        'font.family': font_family,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # Nature期刊级别的配色方案
    colors = {
        'training': '#1f77b4',     # Nature蓝 - 训练集
        'test': '#ff7f0e',         # Nature橙 - 测试集
        'perfect': '#2C3E50',      # 深色 - 完美预测线
        'grid': '#7f8c8d',         # 网格颜色
        'text': '#2C3E50'          # 文本颜色
    }
    
    # 创建具有共享样式的子图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    
    # 计算全局范围，使两个图使用相同的轴范围
    all_min = min(train_target.min(), test_target.min(), train_output.min(), test_output.min())
    all_max = max(train_target.max(), test_target.max(), train_output.max(), test_output.max())
    # 稍微扩展范围以便于美观
    range_pad = (all_max - all_min) * 0.05
    plot_min = all_min - range_pad
    plot_max = all_max + range_pad
    
    # 创建完美预测线的数据点
    line_x = np.linspace(plot_min, plot_max, 100)
    line_y = line_x  # 完美预测线 y=x
    
    # 判断数据点数量，选择合适的可视化方式
    train_size = len(train_target)
    test_size = len(test_target)
    
    # 阈值：少于100个点使用散点图，多于100个点使用hexbin
    scatter_threshold = 100
    
    # === 训练集可视化 (左侧) ===
    # 先绘制完美预测线
    axes[0].plot(line_x, line_y, 
                color=colors['perfect'], 
                linestyle='--', 
                linewidth=2.0, 
                alpha=0.8,
                label='Perfect Prediction',
                zorder=1)
    
    if train_size < scatter_threshold:
        # 小数据集：使用精美的散点图
        scatter_train = axes[0].scatter(train_target, train_output, 
                                       s=80,  # 较大的散点
                                       c=colors['training'], 
                                       alpha=0.8,
                                       edgecolors='white',
                                       linewidths=1.5,
                                       zorder=5)
        
        # 为每个点添加轻微的数值标注（可选，对于非常少的点）
        if False:  # train_size <= 20: 数字标签已禁用
            for i in range(len(train_target)):
                axes[0].annotate(f'{i+1}', 
                               (train_target[i], train_output[i]),
                               xytext=(3, 3), 
                               textcoords='offset points',
                               fontsize=8, 
                               alpha=0.7,
                               color=colors['training'])
    else:
        # 大数据集：使用hexbin
        hexbin_train = axes[0].hexbin(train_target, train_output, 
                                     gridsize=50, 
                                     cmap='Blues', 
                                     mincnt=1, 
                                     bins='log',
                                     extent=[plot_min, plot_max, plot_min, plot_max],
                                     alpha=0.8,
                                     zorder=5)
        
        # 添加颜色条
        cbar_train = fig.colorbar(hexbin_train, ax=axes[0], shrink=0.8)
        cbar_train.set_label(r'$\log_{10}(N)$', rotation=270, labelpad=15, fontsize=10)
        cbar_train.ax.tick_params(labelsize=9)
    
    # 计算训练集统计信息
    rmse_train = np.sqrt(np.mean((train_output - train_target) ** 2))
    max_error_train = np.max(np.abs(train_output - train_target))
    
    stats_text_train = (
        f"Training Set Statistics:\n"
        f"• R² = {r2_train:.3f}\n"
        f"• MAE = {mae_train:.3f} meV/Å²\n"
        f"• RMSE = {rmse_train:.3f} meV/Å²\n"
        f"• Max Error = {max_error_train:.3f} meV/Å²\n"
        f"• Points = {len(train_target)}"
    )
    
    axes[0].text(0.02, 0.98, stats_text_train, 
                transform=axes[0].transAxes, 
                bbox=dict(boxstyle='round,pad=0.4',
                         facecolor='#E3F2FD',  # 淡蓝色背景
                         edgecolor=colors['training'],
                         alpha=0.95,
                         linewidth=1.0),
                verticalalignment='top', 
                fontsize=9, 
                family='monospace',
                color=colors['text'])
    
    # 设置训练集图的标题和标签
    axes[0].set_xlabel('True Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[0].set_ylabel('Predicted Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[0].set_title('Training Set Performance', 
                     fontsize=14, 
                     fontweight='medium',
                     color=colors['text'],
                     pad=15)
    
    # === 测试集可视化 (右侧) ===
    # 先绘制完美预测线
    axes[1].plot(line_x, line_y, 
                color=colors['perfect'], 
                linestyle='--', 
                linewidth=2.0, 
                alpha=0.8,
                label='Perfect Prediction',
                zorder=1)
    
    if test_size < scatter_threshold:
        # 小数据集：使用精美的散点图
        scatter_test = axes[1].scatter(test_target, test_output, 
                                      s=80,  # 较大的散点
                                      c=colors['test'], 
                                      alpha=0.8,
                                      edgecolors='white',
                                      linewidths=1.5,
                                      zorder=5)
        
        # 为每个点添加轻微的数值标注（可选，对于非常少的点）
        if False:  # test_size <= 20: 数字标签已禁用
            for i in range(len(test_target)):
                axes[1].annotate(f'{i+1}', 
                               (test_target[i], test_output[i]),
                               xytext=(3, 3), 
                               textcoords='offset points',
                               fontsize=8, 
                               alpha=0.7,
                               color=colors['test'])
    else:
        # 大数据集：使用hexbin
        hexbin_test = axes[1].hexbin(test_target, test_output, 
                                    gridsize=50, 
                                    cmap='Oranges', 
                                    mincnt=1, 
                                    bins='log',
                                    extent=[plot_min, plot_max, plot_min, plot_max],
                                    alpha=0.8,
                                    zorder=5)
        
        # 添加颜色条
        cbar_test = fig.colorbar(hexbin_test, ax=axes[1], shrink=0.8)
        cbar_test.set_label(r'$\log_{10}(N)$', rotation=270, labelpad=15, fontsize=10)
        cbar_test.ax.tick_params(labelsize=9)
    
    # 计算测试集统计信息
    rmse_test = np.sqrt(np.mean((test_output - test_target) ** 2))
    max_error_test = np.max(np.abs(test_output - test_target))
    
    stats_text_test = (
        f"Test Set Statistics:\n"
        f"• R² = {r2_test:.3f}\n"
        f"• MAE = {mae_test:.3f} meV/Å²\n"
        f"• RMSE = {rmse_test:.3f} meV/Å²\n"
        f"• Max Error = {max_error_test:.3f} meV/Å²\n"
        f"• Points = {len(test_target)}"
    )
    
    axes[1].text(0.02, 0.98, stats_text_test, 
                transform=axes[1].transAxes, 
                bbox=dict(boxstyle='round,pad=0.4',
                         facecolor='#FFF3E0',  # 淡橙色背景
                         edgecolor=colors['test'],
                         alpha=0.95,
                         linewidth=1.0),
                verticalalignment='top', 
                fontsize=9, 
                family='monospace',
                color=colors['text'])
    
    # 设置测试集图的标题和标签
    axes[1].set_xlabel('True Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[1].set_ylabel('Predicted Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[1].set_title('Test Set Performance', 
                     fontsize=14, 
                     fontweight='medium',
                     color=colors['text'],
                     pad=15)
    
    # === 通用样式设置 ===
    for ax in axes:
        # 设置相同的轴范围
        ax.set_xlim(plot_min, plot_max)
        ax.set_ylim(plot_min, plot_max)
        ax.set_aspect('equal', adjustable='box')
        
        # 优化坐标轴刻度
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        
        # 优化刻度样式
        ax.tick_params(which='major', 
                      length=5, 
                      width=1.0, 
                      direction='in',
                      top=False, 
                      right=False)
        ax.tick_params(which='minor', 
                      length=3, 
                      width=0.6, 
                      direction='in',
                      top=False, 
                      right=False)
        
        # 添加精细的网格线
        ax.grid(True, 
               linestyle='-', 
               alpha=0.15, 
               color=colors['grid'],
               linewidth=0.5,
               zorder=0)
        ax.set_axisbelow(True)
        
        # 美化边框
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        ax.spines['left'].set_color('#34495e')
        ax.spines['bottom'].set_color('#34495e')
        
        # 添加图例（仅在使用散点图时）
        if (train_size < scatter_threshold and ax == axes[0]) or (test_size < scatter_threshold and ax == axes[1]):
            legend = ax.legend(frameon=True, 
                             fancybox=True, 
                             framealpha=0.95,
                             edgecolor='#bdc3c7',
                             facecolor='white',
                             loc='lower right',
                             fontsize=10)
            legend.get_frame().set_linewidth(0.8)
    
    # 添加总标题和数据量信息
    data_info = f"Training: {train_size} points, Test: {test_size} points"
    fig.suptitle(f'{graph_type} Model Performance - Epoch {epoch+1}\n{data_info}', 
                fontsize=16, 
                fontweight='medium',
                y=0.98,
                color=colors['text'])
    
    # 优化布局
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    
    # 保存高质量图像
    save_name = os.path.join(save_path, file_name)
    plt.savefig(save_name, 
               dpi=300, 
               bbox_inches='tight',
               facecolor='white',
               edgecolor='none',
               format='png')
    plt.close(fig)
    
    #print(f"✅ Nature级别预测对比图已保存 (训练集: {train_size}点, 测试集: {test_size}点): {save_name}")

def plot_loss_predict_merge(train_losses, test_losses, graph_type, epoch, save_path, file_name):
    """
    绘制训练和测试损失合并曲线，学术发表级别
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    start_epoch=3
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
    
    # 创建主轴和双轴
    epochs = np.arange(1, epoch+2)
    
    # 主曲线 - 训练损失
    if len(epochs) > start_epoch:
        plot_epochs = epochs[start_epoch-1:]
        plot_losses = train_losses[start_epoch-1:]
        line1, = ax.plot(plot_epochs, plot_losses, 
                         color=COLORS['primary'], linewidth=2.5, 
                         marker='o', markersize=6, markevery=max(1, len(plot_epochs)//10),
                         label='Training Loss')
    else:       
        line1, = ax.plot(epochs, train_losses, 
                     color=COLORS['primary'], linewidth=2.5, 
                     marker='o', markersize=6, markevery=max(1, len(epochs)//10),
                     label='Training Loss')
    
    # 次曲线 - 测试损失
    if len(epochs) > start_epoch:
        plot_epochs = epochs[start_epoch-1:]
        plot_losses = test_losses[start_epoch-1:]
        line2, = ax.plot(plot_epochs, plot_losses, 
                         color=COLORS['secondary'], linewidth=2.5, 
                         marker='s', markersize=6, markevery=max(1, len(plot_epochs)//10),
                         label='Test Loss')
    else:
        line2, = ax.plot(epochs, test_losses, 
                     color=COLORS['secondary'], linewidth=2.5, 
                     marker='s', markersize=6, markevery=max(1, len(epochs)//10),
                     label='Test Loss')
    
    # 计算一些统计信息
    train_min = min(train_losses)
    train_min_epoch = train_losses.index(train_min) + 1
    
    test_min = min(test_losses)
    test_min_epoch = test_losses.index(test_min) + 1
    
    # 标出最小值点
    ax.scatter(train_min_epoch, train_min, color=COLORS['primary'], 
               s=120, zorder=5, edgecolor='white', linewidth=1.5)
    ax.scatter(test_min_epoch, test_min, color=COLORS['secondary'], 
               s=120, zorder=5, edgecolor='white', linewidth=1.5)
    
    # 添加标注文本
    #ax.annotate(f"Min: {train_min:.4f}", 
    #            xy=(train_min_epoch, train_min), xytext=(-10, -30),
    #            textcoords='offset points', ha='center', va='bottom',
    #            bbox=dict(boxstyle='round,pad=0.5', fc='white', alpha=0.8),
    #            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))
    
    #ax.annotate(f"Min: {test_min:.4f}", 
    #            xy=(test_min_epoch, test_min), xytext=(10, -30),
    #            textcoords='offset points', ha='center', va='bottom',
    #            bbox=dict(boxstyle='round,pad=0.5', fc='white', alpha=0.8),
    #            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=-0.2'))
    
    # 添加收敛性分析文本
    train_conv = (train_losses[0] - train_losses[-1]) / train_losses[0] * 100
    test_conv = (test_losses[0] - test_losses[-1]) / test_losses[0] * 100
    
    convergence_text = (
        f"Training improvement: {train_conv:.1f}%\n"
        f"Test improvement: {test_conv:.1f}%\n"
        f"Gap: {abs(train_losses[-1] - test_losses[-1]):.4f}"
    )
    
    # 设置轴标签和标题
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Loss (MSE)', fontweight='bold')
    ax.set_title(f'Training and Test Loss ({graph_type})', fontweight='bold', pad=10)
    
    # 设置y轴格式为普通数字
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    # 设置x轴为整数
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # 添加网格和图例 - 修改位置到左上角
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(frameon=True, fancybox=True, framealpha=0.9, 
              loc='upper right', fontsize=12)
    
    # 添加信息文本框
    ax.text(0.5, 0.01, convergence_text,
            transform=fig.transFigure,
            bbox=dict(facecolor='whitesmoke', edgecolor='gray', 
                     alpha=0.9, boxstyle='round,pad=0.5'),
            ha='center', va='bottom', fontsize=10)
    
    # 美化边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # 添加总标题
    ax.set_title(f'Training Progress - Epoch {epoch+1}', fontsize=16, fontweight='bold', pad=20)
    
    # 存储大小优化
    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    save_name = os.path.join(save_path, file_name)
    plt.savefig(save_name, dpi=300)
    plt.close()

def plot_predict_merge(train_target, train_output, test_target, test_output, graph_type, r2_train, mae_train, r2_test, mae_test, save_path, file_name):
    """
    绘制训练和测试预测合并对比图，Nature发表级别设计
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    import os
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 清理和重置绘图设置
    plt.close('all')
    plt.style.use('default')
    font_family = set_font()
    # 设置Nature期刊级别的绘图参数
    plt.rcParams.update({
        'font.size': 11,
        'font.family': font_family,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # Nature期刊级别的配色方案
    colors = {
        'training': '#1f77b4',     # Nature蓝 - 训练集
        'test': '#ff7f0e',         # Nature橙 - 测试集
        'perfect': '#2C3E50',      # 深色 - 完美预测线
        'grid': '#7f8c8d',         # 网格颜色
        'text': '#2C3E50'          # 文本颜色
    }
    
    # 创建具有共享样式的子图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    
    # 计算全局范围，使两个图使用相同的轴范围
    all_min = min(train_target.min(), test_target.min(), train_output.min(), test_output.min())
    all_max = max(train_target.max(), test_target.max(), train_output.max(), test_output.max())
    # 稍微扩展范围以便于美观
    range_pad = (all_max - all_min) * 0.05
    plot_min = all_min - range_pad
    plot_max = all_max + range_pad
    
    # 创建完美预测线的数据点
    line_x = np.linspace(plot_min, plot_max, 100)
    line_y = line_x  # 完美预测线 y=x
    
    # 判断数据点数量，选择合适的可视化方式
    train_size = len(train_target)
    test_size = len(test_target)
    
    # 阈值：少于100个点使用散点图，多于100个点使用hexbin
    scatter_threshold = 100
    
    # === 训练集可视化 (左侧) ===
    # 先绘制完美预测线
    axes[0].plot(line_x, line_y, 
                color=colors['perfect'], 
                linestyle='--', 
                linewidth=2.0, 
                alpha=0.8,
                label='Perfect Prediction',
                zorder=1)
    
    if train_size < scatter_threshold:
        # 小数据集：使用精美的散点图
        scatter_train = axes[0].scatter(train_target, train_output, 
                                       s=80,  # 较大的散点
                                       c=colors['training'], 
                                       alpha=0.8,
                                       edgecolors='white',
                                       linewidths=1.5,
                                       zorder=5)
        
        # 为每个点添加轻微的数值标注（可选，对于非常少的点）
        if False:  # train_size <= 20: 数字标签已禁用
            for i in range(len(train_target)):
                axes[0].annotate(f'{i+1}', 
                               (train_target[i], train_output[i]),
                               xytext=(3, 3), 
                               textcoords='offset points',
                               fontsize=8, 
                               alpha=0.7,
                               color=colors['training'])
    else:
        # 大数据集：使用hexbin
        hexbin_train = axes[0].hexbin(train_target, train_output, 
                                     gridsize=50, 
                                     cmap='Blues', 
                                     mincnt=1, 
                                     bins='log',
                                     extent=[plot_min, plot_max, plot_min, plot_max],
                                     alpha=0.8,
                                     zorder=5)
        
        # 添加颜色条
        cbar_train = fig.colorbar(hexbin_train, ax=axes[0], shrink=0.8)
        cbar_train.set_label(r'$\log_{10}(N)$', rotation=270, labelpad=15, fontsize=10)
        cbar_train.ax.tick_params(labelsize=9)
    
    # 计算训练集统计信息
    rmse_train = np.sqrt(np.mean((train_output - train_target) ** 2))
    max_error_train = np.max(np.abs(train_output - train_target))
    
    stats_text_train = (
        f"Training Set Statistics:\n"
        f"• R² = {r2_train:.3f}\n"
        f"• MAE = {mae_train:.3f} meV/Å²\n"
        f"• RMSE = {rmse_train:.3f} meV/Å²\n"
        f"• Max Error = {max_error_train:.3f} meV/Å²\n"
        f"• Points = {len(train_target)}"
    )
    
    axes[0].text(0.02, 0.98, stats_text_train, 
                transform=axes[0].transAxes, 
                bbox=dict(boxstyle='round,pad=0.4',
                         facecolor='#E3F2FD',  # 淡蓝色背景
                         edgecolor=colors['training'],
                         alpha=0.95,
                         linewidth=1.0),
                verticalalignment='top', 
                fontsize=9, 
                family='monospace',
                color=colors['text'])
    
    # 设置训练集图的标题和标签
    axes[0].set_xlabel('True Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[0].set_ylabel('Predicted Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[0].set_title('Training Set Performance', 
                     fontsize=14, 
                     fontweight='medium',
                     color=colors['text'],
                     pad=15)
    
    # === 测试集可视化 (右侧) ===
    # 先绘制完美预测线
    axes[1].plot(line_x, line_y, 
                color=colors['perfect'], 
                linestyle='--', 
                linewidth=2.0, 
                alpha=0.8,
                label='Perfect Prediction',
                zorder=1)
    
    if test_size < scatter_threshold:
        # 小数据集：使用精美的散点图
        scatter_test = axes[1].scatter(test_target, test_output, 
                                      s=80,  # 较大的散点
                                      c=colors['test'], 
                                      alpha=0.8,
                                      edgecolors='white',
                                      linewidths=1.5,
                                      zorder=5)
        
        # 为每个点添加轻微的数值标注（可选，对于非常少的点）
        if False:  # test_size <= 20: 数字标签已禁用
            for i in range(len(test_target)):
                axes[1].annotate(f'{i+1}', 
                               (test_target[i], test_output[i]),
                               xytext=(3, 3), 
                               textcoords='offset points',
                               fontsize=8, 
                               alpha=0.7,
                               color=colors['test'])
    else:
        # 大数据集：使用hexbin
        hexbin_test = axes[1].hexbin(test_target, test_output, 
                                    gridsize=50, 
                                    cmap='Oranges', 
                                    mincnt=1, 
                                    bins='log',
                                    extent=[plot_min, plot_max, plot_min, plot_max],
                                    alpha=0.8,
                                    zorder=5)
        
        # 添加颜色条
        cbar_test = fig.colorbar(hexbin_test, ax=axes[1], shrink=0.8)
        cbar_test.set_label(r'$\log_{10}(N)$', rotation=270, labelpad=15, fontsize=10)
        cbar_test.ax.tick_params(labelsize=9)
    
    # 计算测试集统计信息
    rmse_test = np.sqrt(np.mean((test_output - test_target) ** 2))
    max_error_test = np.max(np.abs(test_output - test_target))
    
    stats_text_test = (
        f"Test Set Statistics:\n"
        f"• R² = {r2_test:.3f}\n"
        f"• MAE = {mae_test:.3f} meV/Å²\n"
        f"• RMSE = {rmse_test:.3f} meV/Å²\n"
        f"• Max Error = {max_error_test:.3f} meV/Å²\n"
        f"• Points = {len(test_target)}"
    )
    
    axes[1].text(0.02, 0.98, stats_text_test, 
                transform=axes[1].transAxes, 
                bbox=dict(boxstyle='round,pad=0.4',
                         facecolor='#FFF3E0',  # 淡橙色背景
                         edgecolor=colors['test'],
                         alpha=0.95,
                         linewidth=1.0),
                verticalalignment='top', 
                fontsize=9, 
                family='monospace',
                color=colors['text'])
    
    # 设置测试集图的标题和标签
    axes[1].set_xlabel('True Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[1].set_ylabel('Predicted Energy (meV/Å²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    axes[1].set_title('Test Set Performance', 
                     fontsize=14, 
                     fontweight='medium',
                     color=colors['text'],
                     pad=15)
    
    # === 通用样式设置 ===
    for ax in axes:
        # 设置相同的轴范围
        ax.set_xlim(plot_min, plot_max)
        ax.set_ylim(plot_min, plot_max)
        ax.set_aspect('equal', adjustable='box')
        
        # 优化坐标轴刻度
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        
        # 优化刻度样式
        ax.tick_params(which='major', 
                      length=5, 
                      width=1.0, 
                      direction='in',
                      top=False, 
                      right=False)
        ax.tick_params(which='minor', 
                      length=3, 
                      width=0.6, 
                      direction='in',
                      top=False, 
                      right=False)
        
        # 添加精细的网格线
        ax.grid(True, 
               linestyle='-', 
               alpha=0.15, 
               color=colors['grid'],
               linewidth=0.5,
               zorder=0)
        ax.set_axisbelow(True)
        
        # 美化边框
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        ax.spines['left'].set_color('#34495e')
        ax.spines['bottom'].set_color('#34495e')
        
        # 添加图例（仅在使用散点图时）
        if (train_size < scatter_threshold and ax == axes[0]) or (test_size < scatter_threshold and ax == axes[1]):
            legend = ax.legend(frameon=True, 
                             fancybox=True, 
                             framealpha=0.95,
                             edgecolor='#bdc3c7',
                             facecolor='white',
                             loc='lower right',
                             fontsize=10)
            legend.get_frame().set_linewidth(0.8)
    
    # 添加总标题和数据量信息
    data_info = f"Training: {train_size} points, Test: {test_size} points"
    fig.suptitle(f'{graph_type} Model Performance - Epoch {epoch+1}\n{data_info}', 
                fontsize=16, 
                fontweight='medium',
                y=0.98,
                color=colors['text'])
    
    # 优化布局
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    
    # 保存高质量图像
    save_name = os.path.join(save_path, file_name)
    plt.savefig(save_name, 
               dpi=300, 
               bbox_inches='tight',
               facecolor='white',
               edgecolor='none',
               format='png')
    plt.close(fig)
    
    #print(f"✅ Nature级别预测对比图已保存 (训练集: {train_size}点, 测试集: {test_size}点): {save_name}")

def plot_eps(df: pd.DataFrame, info: str, epoch: int, all_dz: bool = False, 
           save_path: str = None, file_name: str = None, print_info: bool = False,
           specific_dz: float = None, equilibrium_dz: float = None, use_minimum_dz: bool = True,
           save_data: bool = False):
    """
    绘制能量势能面图 (EPS)，仅包含预测值
    
    参数:
        df: pd.DataFrame, 数据框，包含列 ['info','dx','dy','dz','predict']
        info: str, 材料信息
        epoch: int, 当前训练轮数
        all_dz: bool, 是否绘制所有dz层 (默认False，只绘制特定dz层)
        save_path: str, 图表保存路径
        file_name: str, 图表文件名
        print_info: bool, 是否打印详细信息
        specific_dz: float, 指定要绘制的dz值，如果为None则使用第一个可用值
        equilibrium_dz: float, 平衡距离，用于计算最大最小值位置距离
        use_minimum_dz: bool, 是否通过dz最小值的eps计算最大最小值位置距离
        save_data: bool, 是否保存插值网格数据和原始数据(用于重新绘制)
    
    返回:
        all_dz=False时：(势垒预测值, 最大最小值位置距离)
        all_dz=True时：(包含所有dz的势垒预测值字典, 最大最小值位置距离)
        最大最小值位置距离总是基于平衡距离(equilibrium_dz)计算
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import ConvexHull
    from matplotlib.path import Path
    import os
    import json
    
    # 初始化最大最小值位置距离
    max_min_distance = None
    
    # 计算平衡距离下的最大最小值位置距离（无论是否all_dz都要计算）
    if equilibrium_dz is not None:
        # 获取该材料的所有数据
        df_material = df[df['info'] == info]
        if len(df_material) > 0:
            # 找到最接近平衡距离的dz值
            available_dz = df_material['dz'].unique()
            if use_minimum_dz:
                dz_min=2.0
                closest_dz_idx = np.argmin(np.abs(available_dz - dz_min))
                target_dz = available_dz[closest_dz_idx]
            else:
                closest_dz_idx = np.argmin(np.abs(available_dz - equilibrium_dz))
                target_dz = available_dz[closest_dz_idx]
                #print(f"🎯 计算平衡距离下的EPS最大最小值位置距离...")
                #print(f"   请求的平衡距离: {equilibrium_dz:.3f} Å")
                #print(f"   实际使用的最接近dz: {target_dz:.3f} Å")
            
            # 获取该dz下的数据
            df_equilibrium = df_material[df_material['dz'] == target_dz]
            
            if len(df_equilibrium) >= 4:  # 确保有足够的数据点进行插值
                try:
                    # 创建插值网格
                    dx_min, dx_max = df_equilibrium['dx'].min(), df_equilibrium['dx'].max()
                    dy_min, dy_max = df_equilibrium['dy'].min(), df_equilibrium['dy'].max()
                    
                    x_grid = np.linspace(dx_min, dx_max, 200)
                    y_grid = np.linspace(dy_min, dy_max, 200)
                    X, Y = np.meshgrid(x_grid, y_grid)
                    
                    # 进行插值
                    points = np.column_stack((df_equilibrium['dx'], df_equilibrium['dy']))
                    values = df_equilibrium['predict'].values
                    
                    zi_equilibrium = griddata(points, values, (X, Y), method='cubic')
                    
                    # 处理NaN值
                    mask = np.isnan(zi_equilibrium)
                    if np.any(mask):
                        zi_nearest = griddata(points, values, (X, Y), method='nearest')
                        zi_equilibrium[mask] = zi_nearest[mask]
                    
                    # 平滑处理
                    zi_equilibrium = gaussian_filter(zi_equilibrium, sigma=0.7)
                    
                    # 找到最大值和最小值的位置
                    max_idx = np.unravel_index(np.nanargmax(zi_equilibrium), zi_equilibrium.shape)
                    min_idx = np.unravel_index(np.nanargmin(zi_equilibrium), zi_equilibrium.shape)
                    
                    # 计算实际坐标
                    max_x = X[max_idx]
                    max_y = Y[max_idx]
                    min_x = X[min_idx]
                    min_y = Y[min_idx]
                    
                    # 计算位置距离
                    max_min_distance = np.sqrt((max_x - min_x)**2 + (max_y - min_y)**2)
                    # 新方法：通过原胞x_min,y_min,x_max,y_max计算
                    #max_min_distance = np.sqrt((dx_max - dx_min)**2 + (dy_max - dy_min)**2)
                    max_energy = zi_equilibrium[max_idx]
                    min_energy = zi_equilibrium[min_idx]
                    
                    #print(f"✅ 位置距离计算成功:")
                    #print(f"   最大值位置: ({max_x:.3f}, {max_y:.3f}) Å, 能量: {max_energy:.3f} meV/Å²")
                    #print(f"   最小值位置: ({min_x:.3f}, {min_y:.3f}) Å, 能量: {min_energy:.3f} meV/Å²")
                    #print(f"   位置距离: {max_min_distance:.3f} Å")
                    
                except Exception as e:
                    print(f"⚠️ 计算平衡距离下的位置距离失败: {str(e)}")
                    max_min_distance = None
            else:
                print(f"⚠️ 平衡距离 {target_dz:.3f} Å 处数据点不足 ({len(df_equilibrium)} < 4)")
        else:
            print(f"⚠️ 未找到材料 {info} 的数据")
    else:
        print(f"⚠️ 未提供平衡距离，跳过位置距离计算")
    
    if all_dz:
        # 获取该材料的所有dz值
        material_dz_values = df[df['info'] == info]['dz'].unique()
        if len(material_dz_values) == 0:
            print(f"警告: 材料 {info} 没有找到任何数据，跳过EPS图绘制")
            return None, max_min_distance
        
        # 对dz值进行排序，以便按顺序处理
        material_dz_values = np.sort(material_dz_values)
        #print(f"材料 {info} 的可用dz值: {material_dz_values}")
        
        # 初始化存储所有dz的势垒值
        barrier_predict_dict = {}
        
        # 遍历所有dz绘图
        for dz_value in material_dz_values:
            # 检查该层是否有足够的数据点
            dz_data = df[(df['info'] == info) & (df['dz'] == dz_value)]
            if len(dz_data) < 4:  # 需要至少4个点才能进行有效插值
                print(f"警告: 材料 {info} 在dz={dz_value}时数据点不足，跳过EPS图绘制")
                continue
                
            # 创建特定dz的文件名
            if file_name:
                current_file_name = f"{file_name.split('.')[0]}_dz_{dz_value:.2f}.{file_name.split('.')[-1]}"
            else:
                current_file_name = f"eps_{info}_dz_{dz_value:.2f}.png"
            
            try:
                barrier_predict, _ = plot_eps(
                    df, info, epoch, all_dz=False, 
                    save_path=save_path, file_name=current_file_name,
                    specific_dz=dz_value, equilibrium_dz=None,
                    save_data=save_data)
                
                if barrier_predict is not None:
                    barrier_predict_dict[dz_value] = barrier_predict
                    if print_info:
                        print(f"EPS图绘制成功: {info}, dz={dz_value:.2f}, 势垒: {barrier_predict:.2f} meV/Å²")
            except Exception as e:
                print(f"EPS图绘制失败: {info}, dz={dz_value:.2f} - 错误: {str(e)}")
        
        # 保存所有dz的汇总数据
        if save_data and save_path is not None:
            summary = {
                'material': info,
                'epoch': epoch,
                'equilibrium_dz': float(equilibrium_dz) if equilibrium_dz is not None else None,
                'max_min_distance': float(max_min_distance) if max_min_distance is not None else None,
                'barrier_predict': {f"{k:.4f}": float(v) for k, v in barrier_predict_dict.items()},
            }
            summary_path = os.path.join(save_path, f'eps_{info}_summary.json')
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"📊 材料 {info} 的EPS汇总数据已保存: {summary_path}")

        print(f'材料 {info} 所有可用dz层的EPS图绘制完成!')
        return barrier_predict_dict, max_min_distance
    
    # 单dz模式处理
    df_info = df[df['info'] == info]
    if len(df_info) == 0:
        print(f"警告: 未找到材料 {info} 的数据")
        return None, max_min_distance
        
    dz_values = np.sort(df_info['dz'].unique())
    if len(dz_values) == 0:
        print(f"警告: 材料 {info} 没有dz数据")
        return None, max_min_distance
    
    # 选择使用的dz值
    if specific_dz is not None:
        # 查找最接近指定值的dz
        closest_idx = np.argmin(np.abs(dz_values - specific_dz))
        dz = dz_values[closest_idx]
        if abs(dz - specific_dz) > 1e-3:  # 检查是否找到非常接近的dz值
            print(f"警告: 未找到精确匹配的dz={specific_dz}，使用最接近的值 dz={dz:.2f}")
    else:
        # 如果未指定dz值，则使用第一个值
        dz = dz_values[0]
    
    #print(f"为材料 {info} 绘制dz={dz:.2f}的EPS图")
    
    # 获取当前材料和层间距的数据
    df_info_dz = df[(df['info'] == info) & (df['dz'] == dz)]
    
    # 检查数据点是否足够
    if len(df_info_dz) < 4:
        print(f"警告: 材料 {info} 在dz={dz}时数据点不足，跳过EPS图绘制")
        return None, max_min_distance
    
    # 分析原胞形状
    dx_min, dx_max = df_info_dz['dx'].min(), df_info_dz['dx'].max()
    dy_min, dy_max = df_info_dz['dy'].min(), df_info_dz['dy'].max()
    
    # 确定晶格向量 - 从数据点分布确定二维材料的原胞形状
    dx_unique = sorted(df_info_dz['dx'].unique())
    dy_unique = sorted(df_info_dz['dy'].unique())
    
    # 计算平均间距
    if len(dx_unique) > 1:
        dx_spacing = np.mean(np.diff(dx_unique))
    else:
        dx_spacing = 1.0
        
    if len(dy_unique) > 1:
        dy_spacing = np.mean(np.diff(dy_unique))
    else:
        dy_spacing = 1.0
    
    # 进行网格化插值
    try:
        # 创建更密集的网格以获得高质量插值
        x_grid = np.linspace(dx_min, dx_max, 300)
        y_grid = np.linspace(dy_min, dy_max, 300)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # 对预测值进行插值
        points = np.column_stack((df_info_dz['dx'], df_info_dz['dy']))
        values_predict = df_info_dz['predict'].values
        
        # 使用Cubic方法进行初始插值
        zi_predict_raw = griddata(points, values_predict, (X, Y), method='cubic')
        
        # 对缺失值使用更简单的方法填充
        mask = np.isnan(zi_predict_raw)
        if np.any(mask):
            zi_nearest = griddata(points, values_predict, (X, Y), method='nearest')
            zi_predict_raw[mask] = zi_nearest[mask]
        
        # 平滑处理，使用适当的sigma确保保留细节但减少噪点
        zi_predict = gaussian_filter(zi_predict_raw, sigma=0.7)
        
        # 计算势垒高度
        barrier_predict = np.nanmax(zi_predict) - np.nanmin(zi_predict)
    except Exception as e:
        print(f"EPS插值失败 - 材料: {info}, dz: {dz} - 错误: {str(e)}")
        return None, max_min_distance
    
    # 检查是否需要绘图（如果没有提供save_path或file_name，则只计算势垒不绘图）
    if save_path is None or file_name is None:
        return barrier_predict, max_min_distance
    
    # 确保保存路径存在
    if save_path and not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 清理和重置绘图设置，避免之前绘图的设置影响
    plt.close('all')  # 关闭所有图形
    plt.style.use('default')  # 重置为默认样式
    font_family = set_font()
    # 设置绘图风格为SCI标准出版级别
    plt.rcParams.update({
        'font.size': 11,             # SCI标准字体大小
        'font.family': font_family,      # SCI常用字体
        'axes.labelsize': 11,        # 标签字体大小
        'axes.titlesize': 12,        # 标题字体大小
        'xtick.labelsize': 10,       # 刻度标签大小
        'ytick.labelsize': 10,
        'axes.linewidth': 0.8,       # 轴线宽度
        'xtick.major.width': 0.8,    # 刻度线宽度
        'ytick.major.width': 0.8,
        'axes.grid': False,          # 关闭网格线
        'figure.facecolor': 'white', # 白色背景
        'savefig.bbox': 'tight',     # 紧凑布局
        'savefig.pad_inches': 0.05,  # 边距
        'savefig.dpi': 300,          # 分辨率
        'figure.figsize': (6, 5),    # 图像大小适合SCI单栏宽度
        'text.usetex': False         # 不使用LaTeX渲染（除非特别需要）
    })
    
    # 创建图表 - 使用合适的高宽比
    fig = plt.figure(figsize=(7, 6), dpi=300, facecolor='white')
    
    # 使用合理的子图布局，给colorbar留出空间
    gs = plt.GridSpec(1, 2, width_ratios=[20, 1], figure=fig)
    ax = fig.add_subplot(gs[0, 0])   # 主图
    cax = fig.add_subplot(gs[0, 1])  # colorbar轴
    
    # 使用符合SCI标准的颜色映射
    cmap = 'viridis'  # 科学可视化常用，色盲友好
    
    # 为数据确定适当的颜色范围
    vmin = np.nanmin(zi_predict)
    vmax = np.nanmax(zi_predict)
    
    # 基于原胞形状创建适当的掩码
    if len(points) > 3:  # 至少需要3个点来定义凸包
        try:
            hull = ConvexHull(points)
            hull_points = points[hull.vertices]
            
            # 创建多边形掩码
            polygon_path = Path(hull_points)
            mask_polygon = polygon_path.contains_points(np.vstack((X.flatten(), Y.flatten())).T)
            mask_polygon = mask_polygon.reshape(X.shape)
            
            # 应用掩码 - 将掩码外的区域设为NaN
            zi_predict_masked = np.copy(zi_predict)
            zi_predict_masked[~mask_polygon] = np.nan
            
            # 使用掩码后的数据
            zi_predict = zi_predict_masked
            
        except Exception as e:
            print(f"创建原胞形状掩码失败: {str(e)} - 使用默认矩形")
    
    # 绘制势能面图
    im = ax.imshow(
        zi_predict, # 绘制数据
        extent=[dx_min, dx_max, dy_min, dy_max], # 设置图像的显示范围
        origin='lower', # 设置图像的坐标原点
        cmap=cmap, # 设置颜色映射
        aspect='equal', # 设置图像的宽高比
        vmin=vmin, # 设置颜色映射的最小值
        vmax=vmax, # 设置颜色映射的最大值
        interpolation='bicubic'  # 使用高质量插值算法
    )
    
    # 在图上标记原始数据点位置（可选，取消注释以激活）
    # ax.scatter(df_info_dz['dx'], df_info_dz['dy'], c='red', s=5, alpha=0.5)
    
    # 添加颜色条
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('Energy (meV/Å²)', fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    
    # 设置图表标题
    title_text = f'Potential Energy Surface: {info}\nPredicted Barrier: {barrier_predict:.2f} meV/Å²'
    if max_min_distance is not None:
        title_text += f'\nMax-Min Distance: {max_min_distance:.2f} Å'
    ax.set_title(title_text, fontsize=12, pad=10)
    
    # 设置坐标轴标签
    ax.set_xlabel('Δx (Å)', fontsize=11)
    ax.set_ylabel('Δy (Å)', fontsize=11)
    
    # 设置轴范围以确保美观
    ax.set_xlim(dx_min, dx_max)
    ax.set_ylim(dy_min, dy_max)
    
    # 调整轴线风格符合SCI标准
    ax.spines['top'].set_visible(False)     # 去除顶部边框
    ax.spines['right'].set_visible(False)   # 去除右侧边框
    ax.spines['left'].set_linewidth(0.8)    # 减小左侧轴线宽度
    ax.spines['bottom'].set_linewidth(0.8)  # 减小底部轴线宽度
    ax.tick_params(axis='both', which='major', labelsize=9, width=0.8, length=3)  # 主刻度线
    ax.tick_params(axis='both', which='minor', width=0.5, length=1.5)            # 副刻度线
    
    # 添加层间距和轮次信息
    info_text = f'd = {dz:.2f} Å'
    if epoch is not None:
        info_text += f', Epoch {epoch+1}'
    
    # 添加信息文本，位置适当
    ax.text(0.02, 0.98, info_text, 
            transform=ax.transAxes, fontsize=9, verticalalignment='top', 
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    # 优化布局
    plt.tight_layout()
    
    # 保存图像
    save_path = os.path.normpath(save_path)
    plt.savefig(os.path.join(save_path, file_name), dpi=300, bbox_inches='tight')
    plt.close(fig)  # 明确关闭当前图形
    
    # 保存绘图数据（用于重新绘制）
    if save_data and save_path is not None:
        data_file_name = file_name.rsplit('.', 1)[0] + '_data.npz'
        raw_data = df_info_dz[['dx', 'dy', 'predict']].to_dict(orient='list')
        np.savez_compressed(
            os.path.join(save_path, data_file_name),
            X=X, Y=Y,
            zi_predict=zi_predict,
            raw_dx=np.array(raw_data['dx']),
            raw_dy=np.array(raw_data['dy']),
            raw_predict=np.array(raw_data['predict']),
            barrier_predict=np.array([barrier_predict]),
            dz=np.array([dz]),
            info=np.array([info]),
        )
        if print_info:
            print(f"📊 EPS数据已保存: {os.path.join(save_path, data_file_name)}")

    if print_info:
        print(f"EPS图已保存: {os.path.join(save_path, file_name)}")
        
    return barrier_predict, max_min_distance

def plot_barrierz(df: pd.DataFrame, equilibrium_dz: float, info: str, epoch: int, save_path: str, file_name: str, dz_offset: float = 0.1):
    """
    绘制势垒图，显示不同层间距下的势垒高度，Nature发表级别设计
    
    参数:
        df: pd.DataFrame, 数据框，包含列 ['info','dx','dy','dz','predict']
        equilibrium_dz: float, 平衡层间距
        info: str, 材料信息
        epoch: int, 当前训练轮数
        save_path: str, 保存路径
        file_name: str, 文件名
        dz_offset: float, 用于计算摩擦系数的距离偏移量，默认0.1Å
    
    返回:
        barrier_info: dict, 势垒信息
        dz_array: array, 层间距数组
        pre_barrier_array: array, 预测势垒数组
        equilibrium_barrier: float, 平衡位置处的势垒值
        offset_barrier: float, 偏移位置(equilibrium_dz - dz_offset)处的势垒值
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    from scipy.interpolate import interp1d
    from scipy.optimize import curve_fit
    import os
    
    # 清理和重置绘图设置
    plt.close('all')
    plt.style.use('default')
    font_family = set_font()
    # 设置Nature期刊级别的绘图参数
    plt.rcParams.update({
        'font.size': 11,
        'font.family': font_family,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # Nature期刊级别的配色方案
    colors = {
        'primary': '#1f77b4',      # Nature蓝
        'accent': '#ff7f0e',       # Nature橙
        'highlight': '#d62728',    # Nature红
        'success': '#2ca02c',      # Nature绿
        'purple': '#9467bd',       # 紫色
        'dark': '#2C3E50',         # 深色
        'light_gray': '#ecf0f1'    # 浅灰
    }
    
    # 创建高质量图表
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300, facecolor='white')
    
    # 初始化数据列表
    pre_barrier_list = []
    dz_list = []
    material_energy_list = []
    
    # 获取当前材料的所有dz值
    material_dz_values = df[df['info'] == info]['dz'].unique()
    
    # 对每个dz计算势垒高度
    for dz in material_dz_values:
        # 获取当前材料和dz的数据
        df_info_dz = df[(df['info'] == info) & (df['dz'] == dz)]
        
        # 检查数据点是否足够
        if len(df_info_dz) < 3:  # 需要至少3个点才能计算有意义的势垒
            continue
        
        try:
            # 计算预测势垒高度
            barrier_predict = np.nanmax(df_info_dz['predict']) - np.nanmin(df_info_dz['predict'])
            # 计算平均能量
            material_energy = (np.nanmax(df_info_dz['predict'])+ np.nanmin(df_info_dz['predict']))/2
            # 如果计算结果是NaN或无穷大，跳过
            if np.isnan(barrier_predict) or np.isinf(barrier_predict):
                continue

            dz_list.append(dz)
            pre_barrier_list.append(barrier_predict)
            material_energy_list.append(material_energy)
        except Exception as e:
            print(f"势垒计算失败 - 材料: {info}, dz: {dz} - 错误: {str(e)}")
            continue
    
    # 检查是否有足够的数据点
    if len(dz_list) < 2:
        print(f"警告: 材料 {info} 没有足够的数据点用于势垒图")
        return None, None, None, None, None
    
    # 转换为numpy数组并按dz排序
    dz_array = np.array(dz_list)
    pre_barrier_array = np.array(pre_barrier_list)
    material_energy_array = np.array(material_energy_list)
    # 排序
    sort_idx = np.argsort(dz_array) # 按dz排序
    dz_array = dz_array[sort_idx]
    pre_barrier_array = pre_barrier_array[sort_idx]
    material_energy_array = material_energy_array[sort_idx]
    
    # 定义指数衰减函数进行拟合
    def exp_decay(x, a, b, c):
        return a * np.exp(-b * x) + c
    
    # 使用曲线拟合
    try:
        popt, pcov = curve_fit(exp_decay, dz_array, pre_barrier_array, 
                               p0=[max(pre_barrier_array), 1.0, min(pre_barrier_array)],
                               bounds=([0, 0, 0], [np.inf, np.inf, np.inf]))
        
        # 创建更密集的x值用于绘制平滑曲线
        dz_fine = np.linspace(np.min(dz_array), np.max(dz_array), 100)
        barrier_fit = exp_decay(dz_fine, *popt)
        
        # 拟合曲线的R²值计算
        residuals = pre_barrier_array - exp_decay(dz_array, *popt)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((pre_barrier_array - np.mean(pre_barrier_array))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # 绘制拟合曲线
        fit_line = ax.plot(dz_fine, barrier_fit, 
                           color=colors['primary'], 
                           linewidth=2.5, 
                           alpha=0.9,
                           zorder=5,
                           label=f'Fitted Curve (R² = {r_squared:.3f})')
        
        #print(f"✅ 势垒曲线拟合成功: R² = {r_squared:.3f}")
        #print(f"   拟合参数: a = {popt[0]:.3f}, b = {popt[1]:.3f}, c = {popt[2]:.3f}")
    except Exception as e:
        print(f"⚠️ 势垒曲线拟合失败: {str(e)}")
        # 如果拟合失败，仍绘制原始数据点连接线
        fit_line = ax.plot(dz_array, pre_barrier_array, 
                          color=colors['primary'], 
                          linewidth=2.5, 
                          alpha=0.9,
                          zorder=5,
                          label='Energy Barrier')
        dz_fine = dz_array
        barrier_fit = pre_barrier_array
        popt = None
    
    # 绘制数据点 - 使用精美的散点
    scatter = ax.scatter(dz_array, pre_barrier_array, 
                        s=60, 
                        c=colors['primary'], 
                        edgecolors='white',
                        linewidths=1.5,
                        alpha=0.95,
                        zorder=10)
    
    # 找到势垒最小值(使用拟合曲线如果可用)
    if popt is not None:
        # 从拟合曲线找到最小值
        min_idx = np.argmin(barrier_fit)
        min_dz = dz_fine[min_idx]
        min_barrier = barrier_fit[min_idx]
    else:
        # 从原始数据找到最小值
        min_idx = np.argmin(pre_barrier_array)
        min_dz = dz_array[min_idx]
        min_barrier = pre_barrier_array[min_idx]
    
    # 标记势垒最小值点
    min_scatter = ax.scatter([min_dz], [min_barrier], 
                            s=120, 
                            c=colors['accent'], 
                            edgecolors='white',
                            linewidths=2.0,
                            marker='*',
                            alpha=1.0,
                            zorder=15,
                            label=f'Minimum at {min_dz:.2f} Å')
    
    # =============================================================================
    # 计算平衡位置处的势垒值（通过拟合函数）
    # =============================================================================
    equilibrium_barrier = None
    equilibrium_energy = None
    if equilibrium_dz is not None:
        try:
            # 检查平衡距离是否在数据范围内
            if np.min(dz_array) <= equilibrium_dz <= np.max(dz_array):
                if popt is not None:
                    # 使用拟合函数计算平衡位置的势垒值
                    equilibrium_barrier = float(exp_decay(equilibrium_dz, *popt))
                    # 使用插值计算能量值
                    f_interp_energy = interp1d(dz_array, material_energy_array, kind='cubic')
                    equilibrium_energy = float(f_interp_energy(equilibrium_dz))
                else:
                    # 使用三次样条插值计算平衡位置的势垒值
                    f_interp = interp1d(dz_array, pre_barrier_array, kind='cubic')
                    f_interp_energy = interp1d(dz_array, material_energy_array, kind='cubic')
                    equilibrium_barrier = float(f_interp(equilibrium_dz))
                    equilibrium_energy = float(f_interp_energy(equilibrium_dz))
                
                # 标记平衡位置点
                eq_scatter = ax.scatter([equilibrium_dz], [equilibrium_barrier], 
                                       s=100, 
                                       c=colors['highlight'], 
                                       edgecolors='white',
                                       linewidths=2.0,
                                       marker='D',
                                       alpha=1.0,
                                       zorder=16,
                                       label=f'Equilibrium at {equilibrium_dz:.2f} Å')
                
                # 添加垂直线标示平衡位置
                ax.axvline(x=equilibrium_dz, 
                          color=colors['highlight'], 
                          linestyle='--', 
                          linewidth=1.5, 
                          alpha=0.7,
                          zorder=3)
                
                #print(f"✅ 平衡位置势垒计算成功: {equilibrium_dz:.3f} Å, 势垒: {equilibrium_barrier:.3f} meV/Å²")
            else:
                print(f"⚠️ 平衡距离 {equilibrium_dz:.2f} Å 超出数据范围 [{np.min(dz_array):.2f}, {np.max(dz_array):.2f}] Å")
                # 尝试外推
                try:
                    if popt is not None:
                        # 使用拟合函数外推
                        equilibrium_barrier = float(exp_decay(equilibrium_dz, *popt))
                        print(f"🔄 使用拟合函数外推计算平衡位置势垒: {equilibrium_barrier:.3f} meV/Å²")
                    else:
                        # 使用线性外推
                        f_interp = interp1d(dz_array, pre_barrier_array, kind='linear', 
                                          fill_value='extrapolate', bounds_error=False)
                        equilibrium_barrier = float(f_interp(equilibrium_dz))
                        print(f"🔄 使用线性外推计算平衡位置势垒: {equilibrium_barrier:.3f} meV/Å²")
                    
                    # 能量外推使用线性方法
                    f_interp_energy = interp1d(dz_array, material_energy_array, kind='linear', 
                                          fill_value='extrapolate', bounds_error=False)
                    equilibrium_energy = float(f_interp_energy(equilibrium_dz))
                except Exception as e:
                    print(f"⚠️ 外推计算平衡位置势垒失败: {str(e)}")
        except Exception as e:
            print(f"⚠️ 计算平衡位置势垒失败: {str(e)}")
    
    # =============================================================================
    # 计算偏移位置处的势垒值（用于摩擦系数计算）
    # =============================================================================
    offset_barrier = None
    offset_energy = None
    delta_energy = None
    if equilibrium_dz is not None:
        offset_position = equilibrium_dz - dz_offset
        
        #print(f"🧮 计算摩擦系数势垒参数 (偏移量: {dz_offset:.2f} Å)...")
        #print(f"   平衡位置: {equilibrium_dz:.3f} Å")
        #print(f"   偏移位置: {offset_position:.3f} Å")
        
        try:
            # 检查偏移位置是否在数据范围内
            if np.min(dz_array) <= offset_position <= np.max(dz_array):
                if popt is not None:
                    # 使用拟合函数计算偏移位置的势垒值
                    offset_barrier = float(exp_decay(offset_position, *popt))
                    # 使用插值计算能量值
                    f_interp_energy = interp1d(dz_array, material_energy_array, kind='cubic')
                    offset_energy = float(f_interp_energy(offset_position))
                else:
                    # 使用三次样条插值计算偏移位置的势垒值
                    f_interp = interp1d(dz_array, pre_barrier_array, kind='cubic')
                    f_interp_energy = interp1d(dz_array, material_energy_array, kind='cubic')
                    offset_barrier = float(f_interp(offset_position))
                    offset_energy = float(f_interp_energy(offset_position))
                
                #print(f"✅ 偏移位置势垒计算成功:")
                #print(f"   偏移位置势垒: {offset_barrier:.3f} meV/Å²")
                if equilibrium_barrier is not None and equilibrium_energy is not None:
                    barrier_diff = offset_barrier - equilibrium_barrier
                    delta_energy = abs(offset_energy - equilibrium_energy)
                    #print(f"   势垒差值: {barrier_diff:.3f} meV/Å²")
                    #print(f"   能量差值: {delta_energy:.3f} meV/Å²")
                    
            else:
                print(f"⚠️ 偏移位置 {offset_position:.3f} Å 超出数据范围 [{np.min(dz_array):.2f}, {np.max(dz_array):.2f}] Å")
                # 尝试外推
                try:
                    if popt is not None:
                        # 使用拟合函数外推
                        offset_barrier = float(exp_decay(offset_position, *popt))
                        print(f"🔄 使用拟合函数外推计算偏移位置势垒: {offset_barrier:.3f} meV/Å²")
                    else:
                        # 使用线性外推
                        f_interp = interp1d(dz_array, pre_barrier_array, kind='linear', 
                                          fill_value='extrapolate', bounds_error=False)
                        offset_barrier = float(f_interp(offset_position))
                        print(f"🔄 使用线性外推计算偏移位置势垒: {offset_barrier:.3f} meV/Å²")
                    
                    # 能量外推使用线性方法
                    f_interp_energy = interp1d(dz_array, material_energy_array, kind='linear', 
                                          fill_value='extrapolate', bounds_error=False)
                    offset_energy = float(f_interp_energy(offset_position))
                    
                    if equilibrium_energy is not None:
                        delta_energy = abs(offset_energy - equilibrium_energy)
                except Exception as e:
                    print(f"⚠️ 外推计算偏移位置势垒失败: {str(e)}")
                    offset_barrier = None
                    offset_energy = None
        except Exception as e:
            print(f"⚠️ 计算偏移位置势垒失败: {str(e)}")
            offset_barrier = None
            offset_energy = None
    else:
        print(f"⚠️ 未提供平衡距离，跳过偏移位置势垒计算")
    
    # =============================================================================
    # 绘图美化部分
    # =============================================================================
    # 添加优雅的阴影区域，突出数据趋势
    if popt is not None:
        ax.fill_between(dz_fine, barrier_fit, 
                       np.min(barrier_fit), 
                       alpha=0.1, 
                       color=colors['primary'],
                       zorder=1)
    else:
        ax.fill_between(dz_array, pre_barrier_array, 
                       np.min(pre_barrier_array), 
                       alpha=0.1, 
                       color=colors['primary'],
                       zorder=1)
    
    # 设置坐标轴样式
    ax.set_xlabel('Interlayer Distance (Å)', 
                 fontsize=12, 
                 fontweight='medium',
                 color='#2C3E50')
    ax.set_ylabel('Energy Barrier (meV/Å²)', 
                 fontsize=12, 
                 fontweight='medium',
                 color='#2C3E50')
    
    # 设置标题
    title_text = f'{info}'
    if equilibrium_barrier is not None and offset_barrier is not None:
        barrier_diff = abs(offset_barrier - equilibrium_barrier)
        #title_text += f' (ΔBarrier: {barrier_diff:.2f} meV/Å²)'
    ax.set_title(title_text, 
                fontsize=14, 
                fontweight='medium',
                pad=15,
                color='#2C3E50')
    
    # 优化坐标轴范围和刻度
    # X轴范围稍微扩展，留出边距
    x_range = np.max(dz_array) - np.min(dz_array)
    ax.set_xlim(np.min(dz_array) - x_range*0.05, 
               np.max(dz_array) + x_range*0.05)
    
    # Y轴范围优化，突出数据变化
    y_min = min(np.min(pre_barrier_array), np.min(barrier_fit) if popt is not None else np.inf)
    y_max = max(np.max(pre_barrier_array), np.max(barrier_fit) if popt is not None else -np.inf)
    y_range = y_max - y_min
    ax.set_ylim(max(0, y_min - y_range*0.1), 
               y_max + y_range*0.25)
    
    # 设置精美的刻度
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    
    # 优化刻度样式
    ax.tick_params(which='major', 
                  length=5, 
                  width=1.0, 
                  direction='in',
                  top=False, 
                  right=False)
    ax.tick_params(which='minor', 
                  length=3, 
                  width=0.6, 
                  direction='in',
                  top=False, 
                  right=False)
    
    # 添加精细的网格线
    ax.grid(True, 
           linestyle='-', 
           alpha=0.15, 
           color='#7f8c8d',
           linewidth=0.5,
           zorder=0)
    ax.set_axisbelow(True)
    
    # 优化图例
    legend = ax.legend(frameon=True, 
                      fancybox=True, 
                      framealpha=0.95,
                      edgecolor='#bdc3c7',
                      facecolor='white',
                      loc='upper right',
                      fontsize=9)
    legend.get_frame().set_linewidth(0.8)
    
    # 添加轻微的边框阴影效果
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    ax.spines['left'].set_color('#34495e')
    ax.spines['bottom'].set_color('#34495e')
    
    # 确保保存路径存在
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 优化布局
    plt.tight_layout()
    
    # 保存高质量图像
    save_path = os.path.normpath(save_path)
    plt.savefig(os.path.join(save_path, file_name), 
               dpi=300, 
               bbox_inches='tight',
               facecolor='white',
               edgecolor='none',
               format='png')
    plt.close(fig)
    

    # 创建返回信息
    barrier_info = {
        'min_barrier': pre_barrier_array.min(),
        'min_barrier_dz': min_dz,
        'max_barrier': pre_barrier_array.max(),
        'mean_barrier': pre_barrier_array.mean(),
        'equilibrium_barrier': equilibrium_barrier,
        'equilibrium_energy': equilibrium_energy,
        'equilibrium_dz': equilibrium_dz,
        'offset_barrier': offset_barrier,
        'offset_energy': offset_energy,
        'offset_position': equilibrium_dz - dz_offset if equilibrium_dz is not None else None,
        'barrier_difference': abs(offset_barrier - equilibrium_barrier) if (offset_barrier is not None and equilibrium_barrier is not None) else None,
        'delta_energy': delta_energy,
    }
    """
    result_msg = f"✅ Nature级别势垒图已保存: {info}"
    if equilibrium_barrier is not None:
        result_msg += f", 平衡位置势垒: {equilibrium_barrier:.2f} meV/Å²"
    if offset_barrier is not None:
        result_msg += f", 偏移位置势垒: {offset_barrier:.2f} meV/Å²"
    if equilibrium_energy is not None:
        result_msg += f", 平衡位置能量: {equilibrium_energy:.2f} meV/Å²"
    if offset_energy is not None:
        result_msg += f", 偏移位置能量: {offset_energy:.2f} meV/Å²"
    if delta_energy is not None:
        result_msg += f", 能量差值: {delta_energy:.2f} meV/Å²"
    print(result_msg)
    """
    return barrier_info, dz_array, pre_barrier_array, equilibrium_barrier, offset_barrier, equilibrium_energy, offset_energy, delta_energy

def plot_Ez(df: pd.DataFrame, info: str, epoch: int, save_path: str, file_name: str, dz_offset: float = 0.1):
    """
    绘制E-Z图 (能量-层间距关系图)，仅包含预测值，Nature发表级别设计
    
    参数:
        df: pd.DataFrame, 数据框，包含列 ['info','dx','dy','dz','predict']
        info: str, 材料信息
        epoch: int, 当前训练轮数
        save_path: str, 保存路径
        file_name: str, 文件名
        dz_offset: float, 用于计算压力的距离偏移量，默认0.1Å
    
    返回:
        dz_array: array, 层间距列表
        pred_Ez_array: array, 能量列表
        equilibrium_dz: float, 平衡层间距
        equilibrium_energy: float, 平衡能量
        delta_N: float, 用于摩擦系数计算的压力 (meV/Å³)
        delta_E: float, 能量差值 (meV/Å²)
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    from scipy.optimize import curve_fit, minimize_scalar
    from scipy.interpolate import interp1d
    import warnings
    import os
    
    # 清理和重置绘图设置
    plt.close('all')
    plt.style.use('default')
    font_family = set_font()
    # 设置Nature期刊级别的绘图参数
    plt.rcParams.update({
        'font.size': 11,
        'font.family': font_family,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # Nature期刊级别的配色方案
    colors = {
        'primary': '#1f77b4',      # Nature蓝
        'accent': '#ff7f0e',       # Nature橙
        'highlight': '#d62728',    # Nature红
        'success': '#2ca02c',      # Nature绿
        'dark': '#2C3E50',         # 深色
        'light_gray': '#ecf0f1'    # 浅灰
    }
    
    # 定义拟合函数
    def morse_potential(r, D, a, r0, E0):
        """Morse势函数: E(r) = D[1 - exp(-a(r-r0))]^2 + E0"""
        return D * (1 - np.exp(-a * (r - r0)))**2 + E0
    
    def lennard_jones_potential(r, epsilon, sigma, E0):
        """Lennard-Jones势函数: E(r) = 4ε[(σ/r)^12 - (σ/r)^6] + E0"""
        return 4 * epsilon * ((sigma/r)**12 - (sigma/r)**6) + E0
    
    def quadratic_potential(r, a, r0, E0):
        """二次势函数: E(r) = a(r-r0)^2 + E0"""
        return a * (r - r0)**2 + E0
    
    def cubic_potential(r, a, b, r0, E0):
        """三次势函数: E(r) = a(r-r0)^2 + b(r-r0)^3 + E0"""
        return a * (r - r0)**2 + b * (r - r0)**3 + E0
    
    # 获取当前材料的数据 (dx=0, dy=0，即平移量为零的点)
    df_info = df[df['info'] == info]
    df_info = df_info[(df_info['dx'] == 0) & (df_info['dy'] == 0)]
    # 检查数据点是否足够
    if len(df_info) < 3:
        print(f"警告: 材料 {info} 的E-Z数据点不足，跳过E-Z图绘制")
        return None, None, None, None
    
    # 按dz值排序
    df_info = df_info.sort_values('dz')
    
    # 提取数据
    all_dz_values = df_info['dz'].values
    all_predict_values = df_info['predict'].values
    
    # 全部数据用于绘图和返回
    dz_values = all_dz_values
    predict_values = all_predict_values

    # 筛选 2.0~4.0 范围内的数据点仅用于拟合
    fit_mask = (all_dz_values >= 2.0) & (all_dz_values <= 4.0)
    dz_fit = all_dz_values[fit_mask]
    predict_fit = all_predict_values[fit_mask]

    if len(dz_fit) < 3:
        print(f"警告: 材料 {info} 在2.0~4.0范围内的数据点不足，使用所有数据点进行拟合")
        dz_fit = all_dz_values
        predict_fit = all_predict_values
    
    # 先找到拟合范围内数据的最小值点作为初始估计和备选方案
    min_idx = np.argmin(predict_fit)
    equilibrium_dz_simple = dz_fit[min_idx]
    min_energy_simple = predict_fit[min_idx]
    
    # 科学拟合求解平衡距离
    equilibrium_dz = equilibrium_dz_simple  # 默认值
    min_energy = min_energy_simple
    fit_method = "Minimum Value"
    fit_quality = 0.0
    best_fit_params = None
    fitted_curve = None
    
    # 拟合质量阈值
    R2_THRESHOLD = 0.9
    
    #print(f"🔬 Start scientific fitting to solve the equilibrium distance of {info}...")
    
    # 方法1: Morse势拟合
    try:
        # 初始参数估计
        D_init = np.max(predict_fit) - np.min(predict_fit)  # 势阱深度
        a_init = 1.0  # 势阱宽度参数
        r0_init = equilibrium_dz_simple  # 平衡距离
        E0_init = np.min(predict_fit)  # 能量零点
        
        # 设置参数边界
        bounds = ([0.1*D_init, 0.1, np.min(dz_fit), np.min(predict_fit)-D_init],
                 [10*D_init, 10.0, np.max(dz_fit), np.max(predict_fit)])
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt_morse, pcov_morse = curve_fit(
                morse_potential, dz_fit, predict_fit,
                p0=[D_init, a_init, r0_init, E0_init],
                bounds=bounds,
                maxfev=5000
            )
        
        # 计算拟合质量
        y_pred_morse = morse_potential(dz_fit, *popt_morse)
        ss_res = np.sum((predict_fit - y_pred_morse) ** 2)
        ss_tot = np.sum((predict_fit - np.mean(predict_fit)) ** 2)
        r2_morse = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        if r2_morse > R2_THRESHOLD:
            equilibrium_dz = popt_morse[2]  # r0参数
            min_energy = morse_potential(equilibrium_dz, *popt_morse)
            fit_method = f"Morse Potential (R²={r2_morse:.3f})"
            fit_quality = r2_morse
            best_fit_params = popt_morse
            fitted_curve = lambda x: morse_potential(x, *popt_morse)
            #print(f"✅ Morse Potential fitting successful: R²={r2_morse:.3f}, equilibrium distance={equilibrium_dz:.3f}Å")
    except Exception as e:
        print(f"⚠️ Morse Potential fitting failed: {str(e)}")
    
    # 方法2: Lennard-Jones势拟合（如果Morse拟合失败或质量不佳）
    if fit_quality < R2_THRESHOLD:
        try:
            # 初始参数估计
            epsilon_init = (np.max(predict_fit) - np.min(predict_fit)) / 4
            sigma_init = equilibrium_dz_simple * 0.9  # LJ势的σ约为r0的0.9倍
            E0_init = np.min(predict_fit)
            
            # 设置参数边界
            bounds = ([0.01*epsilon_init, 0.5*sigma_init, np.min(predict_fit)-epsilon_init],
                     [100*epsilon_init, 2.0*sigma_init, np.max(predict_fit)])
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt_lj, pcov_lj = curve_fit(
                    lennard_jones_potential, dz_fit, predict_fit,
                    p0=[epsilon_init, sigma_init, E0_init],
                    bounds=bounds,
                    maxfev=5000
                )
            
            # 计算拟合质量
            y_pred_lj = lennard_jones_potential(dz_fit, *popt_lj)
            ss_res = np.sum((predict_fit - y_pred_lj) ** 2)
            ss_tot = np.sum((predict_fit - np.mean(predict_fit)) ** 2)
            r2_lj = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            if r2_lj > max(R2_THRESHOLD, fit_quality):
                # LJ势的平衡距离是σ * 2^(1/6)
                equilibrium_dz = popt_lj[1] * (2)**(1/6)
                min_energy = lennard_jones_potential(equilibrium_dz, *popt_lj)
                fit_method = f"LJ Potential (R²={r2_lj:.3f})"
                fit_quality = r2_lj
                best_fit_params = popt_lj
                fitted_curve = lambda x: lennard_jones_potential(x, *popt_lj)
                #print(f"✅ LJ Potential fitting successful: R²={r2_lj:.3f}, equilibrium distance={equilibrium_dz:.3f}Å")
        except Exception as e:
            print(f"⚠️ LJ Potential fitting failed: {str(e)}")
    
    # 方法3: 二次多项式拟合（如果物理势拟合都失败）
    if fit_quality < R2_THRESHOLD:
        try:
            # 使用最小值点附近的数据进行局部拟合
            center_idx = min_idx
            # 选择最小值点周围的数据点（至少3个点）
            range_size = max(1, len(dz_fit) // 4)
            start_idx = max(0, center_idx - range_size)
            end_idx = min(len(dz_fit), center_idx + range_size + 1)
            
            dz_local = dz_fit[start_idx:end_idx]
            predict_local = predict_fit[start_idx:end_idx]
            
            if len(dz_local) >= 3:
                # 初始参数估计
                a_init = 1.0
                r0_init = equilibrium_dz_simple
                E0_init = np.min(predict_local)
                
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    popt_quad, pcov_quad = curve_fit(
                        quadratic_potential, dz_local, predict_local,
                        p0=[a_init, r0_init, E0_init],
                        maxfev=5000
                    )
                
                # 计算拟合质量（使用局部数据）
                y_pred_quad = quadratic_potential(dz_local, *popt_quad)
                ss_res = np.sum((predict_local - y_pred_quad) ** 2)
                ss_tot = np.sum((predict_local - np.mean(predict_local)) ** 2)
                r2_quad = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                
                if r2_quad > max(R2_THRESHOLD * 0.8, fit_quality):  # 对局部拟合降低要求
                    equilibrium_dz = popt_quad[1]  # r0参数
                    min_energy = quadratic_potential(equilibrium_dz, *popt_quad)
                    fit_method = f"Quadratic Polynomial (R²={r2_quad:.3f})"
                    fit_quality = r2_quad
                    best_fit_params = popt_quad
                    fitted_curve = lambda x: quadratic_potential(x, *popt_quad)
                    #print(f"✅ Quadratic Polynomial fitting successful: R²={r2_quad:.3f}, equilibrium distance={equilibrium_dz:.3f}Å")
        except Exception as e:
            print(f"⚠️ Quadratic Polynomial fitting failed: {str(e)}")
    
    # 方法4: 样条插值精确求解最小值（如果所有拟合都失败）
    if fit_quality < R2_THRESHOLD * 0.8:
        try:
            if len(dz_fit) >= 4:  # 至少需要4个点进行三次样条插值
                # 使用三次样条插值
                spline_func = interp1d(dz_fit, predict_fit, kind='cubic', 
                                     bounds_error=False, fill_value='extrapolate')
                
                # 在拟合范围内寻找最小值
                result = minimize_scalar(spline_func, 
                                       bounds=(np.min(dz_fit), np.max(dz_fit)), 
                                       method='bounded')
                
                if result.success:
                    equilibrium_dz = result.x
                    min_energy = result.fun
                    fit_method = f"Spline Interpolation"
                    fit_quality = 0.9  # 假定插值质量较好
                    fitted_curve = spline_func
                    #print(f"✅ Spline Interpolation successful: equilibrium distance={equilibrium_dz:.3f}Å")
        except Exception as e:
            print(f"⚠️ Spline Interpolation failed: {str(e)}")
    
    # 最后的安全检查：确保平衡距离在拟合数据范围内
    if equilibrium_dz < np.min(dz_fit) or equilibrium_dz > np.max(dz_fit):
        print(f"⚠️ The equilibrium distance obtained from fitting exceeds the data range, falling back to the simple minimum value method")
        equilibrium_dz = equilibrium_dz_simple
        min_energy = min_energy_simple
        fit_method = "Simple Minimum Value (Fallback)"
        fitted_curve = None
    
    #print(f"🎯 The final selected method: {fit_method}")
    #print(f"📍 Equilibrium Distance: {equilibrium_dz:.3f} Å, Minimum Energy: {min_energy:.3f} meV/Å²")
    
    # =============================================================================
    # 计算摩擦系数所需的压力参数 delta_N
    # =============================================================================
    #print(f"🧮 计算摩擦系数压力参数 (偏移量: {dz_offset:.2f} Å)...")
    
    # 计算偏移位置
    offset_position = equilibrium_dz - dz_offset
    
    # 初始化delta_N
    delta_N = None
    offset_energy = None
    delta_energy = None
    # 首先检查偏移位置是否在数据范围内
    if offset_position >= np.min(dz_values) and offset_position <= np.max(dz_values):
        #print(f"📍 偏移位置 {offset_position:.3f} Å 在数据范围内")
        
        # 方法1: 如果有拟合曲线，优先使用拟合曲线计算
        if fitted_curve is not None and fit_quality > 0.7:
            try:
                offset_energy = fitted_curve(offset_position)
                delta_energy = offset_energy - min_energy
                delta_N = (offset_energy - min_energy) / dz_offset
                #print(f"✅ 使用拟合曲线计算: E({offset_position:.3f}Å) = {offset_energy:.3f} meV/Å²")
            except Exception as e:
                print(f"⚠️ 拟合曲线计算失败: {str(e)}")
        
        # 方法2: 如果拟合曲线不可用，使用插值
        if delta_N is None:
            try:
                # 使用线性插值
                interp_func = interp1d(dz_values, predict_values, kind='linear', 
                                     bounds_error=False, fill_value='extrapolate')
                offset_energy = interp_func(offset_position)
                delta_energy = offset_energy - min_energy
                delta_N = delta_energy / dz_offset 
                #print(f"✅ 使用线性插值计算: E({offset_position:.3f}Å) = {offset_energy:.3f} meV/Å²")
            except Exception as e:
                print(f"⚠️ 线性插值计算失败: {str(e)}")
    
    else:
        print(f"⚠️ 偏移位置 {offset_position:.3f} Å 超出数据范围 [{np.min(dz_values):.3f}, {np.max(dz_values):.3f}]")
        
        # 方法3: 如果偏移位置超出数据范围，但有好的拟合曲线，可以外推
        if fitted_curve is not None and fit_quality > 0.8:
            try:
                offset_energy = fitted_curve(offset_position)
                delta_energy = offset_energy - min_energy
                delta_N = delta_energy / dz_offset
                #print(f"✅ 使用拟合曲线外推计算: E({offset_position:.3f}Å) = {offset_energy:.3f} meV/Å²")
            except Exception as e:
                print(f"⚠️ 拟合曲线外推计算失败: {str(e)}")
    
    # 方法4: 最后的备选方案 - 使用最近邻点估算
    if delta_N is None:
        try:
            # 找到最接近偏移位置的数据点
            closest_idx = np.argmin(np.abs(dz_values - offset_position))
            closest_dz = dz_values[closest_idx]
            closest_energy = predict_values[closest_idx]
            
            # 简单线性估算
            if closest_dz != equilibrium_dz:
                slope = (closest_energy - min_energy) / (closest_dz - equilibrium_dz)
                offset_energy = min_energy + slope * (offset_position - equilibrium_dz)
                delta_energy = offset_energy - min_energy
                delta_N = delta_energy / dz_offset
                #print(f"✅ 使用最近邻点线性估算: E({offset_position:.3f}Å) ≈ {offset_energy:.3f} meV/Å²")
            else:
                # 如果最近点就是平衡点，使用其他点估算斜率
                if len(dz_values) > 1:
                    # 找第二近的点
                    distances = np.abs(dz_values - offset_position)
                    second_closest_idx = np.argsort(distances)[1]
                    second_dz = dz_values[second_closest_idx]
                    second_energy = predict_values[second_closest_idx]
                    
                    slope = (second_energy - min_energy) / (second_dz - equilibrium_dz)
                    offset_energy = min_energy + slope * (offset_position - equilibrium_dz)
                    delta_energy = offset_energy - min_energy
                    delta_N = delta_energy / dz_offset
                    #print(f"✅ 使用第二近邻点估算: E({offset_position:.3f}Å) ≈ {offset_energy:.3f} meV/Å²")
        except Exception as e:
            print(f"⚠️ 最近邻点估算失败: {str(e)}")
    
    # 最终检查
    """
    if delta_N is not None:
        print(f"🎯 压力计算成功:")
        print(f"   平衡位置能量: {min_energy:.3f} meV/Å²")
        print(f"   偏移位置能量: {offset_energy:.3f} meV/Å²")
        print(f"   能量差: {delta_energy:.3f} meV/Å²")
        print(f"   距离差: {dz_offset:.3f} Å")
        print(f"   计算得到的压力 delta_N: {delta_N:.3f} meV/Å³")
    else:
        print(f"❌ 压力计算失败，设置 delta_N = 0")
        delta_N = 0.0
    """
    # =============================================================================
    # 绘图部分保持不变
    # =============================================================================
    
    # 创建高质量图表
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300, facecolor='white')
    
    # 绘制原始数据点 - 使用精美的散点
    scatter = ax.scatter(dz_values, predict_values, 
                        s=60, 
                        c=colors['primary'], 
                        edgecolors='white',
                        linewidths=1.5,
                        alpha=0.95,
                        zorder=10,
                        label='Predicted Data')
    
    # 绘制拟合曲线（如果有）
    if fitted_curve is not None and fit_quality > 0.7:
        dz_fine = np.linspace(np.min(dz_values), np.max(dz_values), 200)
        try:
            predict_fine = fitted_curve(dz_fine)
            ax.plot(dz_fine, predict_fine, 
                   color=colors['accent'], 
                   linewidth=2.0, 
                   alpha=0.8,
                   zorder=5,
                   linestyle='-',
                   label=f'Fitted Curve (R²={fit_quality:.3f})')
        except:
            # 如果拟合曲线绘制失败，则绘制简单连线
            ax.plot(dz_values, predict_values, 
                   color=colors['primary'], 
                   linewidth=2.5, 
                   alpha=0.9,
                   zorder=5,
                   label='Data Connection')
    else:
        # 绘制简单的数据连线
        ax.plot(dz_values, predict_values, 
               color=colors['primary'], 
               linewidth=2.5, 
               alpha=0.9,
               zorder=5,
               label='Data Connection')
    
    # 特别标注平衡点
    min_scatter = ax.scatter([equilibrium_dz], [min_energy], 
                            s=120, 
                            c=colors['highlight'], 
                            edgecolors='white',
                            linewidths=2.0,
                            marker='*',
                            alpha=1.0,
                            zorder=15,
                            label=f'Equilibrium Point: {equilibrium_dz:.2f} Å')
    # 添加垂直线标示平衡位置
    ax.axvline(x=equilibrium_dz, 
              color=colors['highlight'], 
              linestyle='--', 
              linewidth=1.5, 
              alpha=0.7,
              zorder=3)
    
    # 设置坐标轴样式
    ax.set_xlabel('Interlayer Distance (Å)', 
                 fontsize=12, 
                 fontweight='medium',
                 color='#2C3E50')
    ax.set_ylabel('Energy (meV/Å²)', 
                 fontsize=12, 
                 fontweight='medium',
                 color='#2C3E50')
    

    # 优化坐标轴范围和刻度
    # X轴范围稍微扩展，留出边距
    x_range = np.max(dz_values) - np.min(dz_values)
    ax.set_xlim(np.min(dz_values) - x_range*0.05, 
               np.max(dz_values) + x_range*0.05)
    
    # Y轴范围优化，突出数据变化
    y_range = np.max(predict_values) - np.min(predict_values)
    ax.set_ylim(np.min(predict_values) - y_range*0.15, 
               np.max(predict_values) + y_range*0.25)
    
    # 设置精美的刻度
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    
    # 优化刻度样式
    ax.tick_params(which='major', 
                  length=5, 
                  width=1.0, 
                  direction='in',
                  top=False, 
                  right=False)
    ax.tick_params(which='minor', 
                  length=3, 
                  width=0.6, 
                  direction='in',
                  top=False, 
                  right=False)
    
    # 添加精细的网格线
    ax.grid(True, 
           linestyle='-', 
           alpha=0.15, 
           color='#7f8c8d',
           linewidth=0.5,
           zorder=0)
    ax.set_axisbelow(True)
    
    # 优化图例
    legend = ax.legend(frameon=True, 
                      fancybox=True, 
                      framealpha=0.95,
                      edgecolor='#bdc3c7',
                      facecolor='white',
                      loc='upper right',
                      fontsize=10)
    legend.get_frame().set_linewidth(0.8)
    
    # 确保保存路径存在
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 优化布局
    plt.tight_layout()
    
    # 保存高质量图像
    save_path = os.path.normpath(save_path)
    plt.savefig(os.path.join(save_path, file_name), 
               dpi=300, 
               bbox_inches='tight',
               facecolor='white',
               edgecolor='none',
               format='png')
    plt.close(fig)
    
    #print(f"✅ Nature-level E-Z plot saved: {info}, equilibrium distance: {equilibrium_dz:.2f} Å")
    
    return dz_values, predict_values, equilibrium_dz, min_energy, delta_N, delta_energy

def plot_equilibrium_barrier_scatter(df: pd.DataFrame, save_path: str, file_name: str, log: bool = False):
    """
    绘制平衡势垒散点图，x轴为R²分数，y轴为预测势垒，Nature发表级别设计
    平衡距离用颜色表示，点的大小根据数据质量调整。
    添加超润滑潜力评估线：R²>0.8 且 势垒<10 meV/Å²
    
    参数:
        df: pd.DataFrame, 数据框，包含列 ['info','r2_test','equilibrium_dz','equilibrium_energy','equilibrium_barrier','offset_dz','offset_energy','offset_barrier','max_min_distance','delta_energy','delta_N','friction_coefficient','super_lubricity_descriptor']
        save_path: str, 图表保存路径
        file_name: str, 图表文件名
        log: bool, 是否对y轴使用对数分布，默认False 
    
    返回:
        fig: matplotlib.figure.Figure, 图表对象
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    from matplotlib.colors import LinearSegmentedColormap
    import os
    #定义阈值方便修改
    quality_threshold = 0.9
    barrier_threshold = 10
    
    # 清理和重置绘图设置
    plt.close('all')
    plt.style.use('default')
    font_family = set_font()
    # 设置Nature期刊级别的绘图参数
    plt.rcParams.update({
        'font.size': 11,
        'font.family': font_family,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # Nature期刊级别的配色方案 - 增强对比度
    colors = {
        'superlubricity': '#FF6B35',  # 鲜艳橙红色 - 超润滑潜力区域
        'superlubricity_star': '#FF1744',  # 鲜艳红色 - 超润滑候选者星标
        'high_quality': '#1f77b4',   # 蓝色 - 高质量预测
        'medium_quality': '#FFD700',  # 金色 - 中等质量预测  
        'low_quality': '#DC143C',     # 深红色 - 低质量预测
        'reference_line': '#E74C3C',  # 红色 - 参考线
        'text': '#2C3E50',            # 文本颜色
        'grid': '#7f8c8d'             # 网格颜色
    }
    
    # 创建具有侧边栏的图表布局 - 调整比例，给标注留更少空间
    fig = plt.figure(figsize=(14, 7), dpi=300, facecolor='white')
    
    # 创建网格布局：主图和侧边栏
    gs = plt.GridSpec(1, 2, width_ratios=[10, 4], figure=fig)
    ax_main = fig.add_subplot(gs[0, 0])     # 主散点图
    ax_annotation = fig.add_subplot(gs[0, 1])  # 标注区域
    
    # 检查数据是否含有必要的列
    required_cols = ['info', 'r2_test', 'equilibrium_dz', 'equilibrium_barrier']
    for col in required_cols:
        if col not in df.columns:
            print(f"错误: 输入数据缺少必要的列: {col}")
            return None
    
    # 检查数据是否足够
    if len(df) < 1:
        print("错误: 输入数据为空")
        return None
    
    # 提取数据并过滤掉NaN值
    valid_mask = ~(df['equilibrium_dz'].isna() | df['equilibrium_barrier'].isna() | df['r2_test'].isna())
    df_valid = df[valid_mask].copy()
    
    if len(df_valid) == 0:
        print("错误: 所有数据都包含NaN值")
        return None
    
    # 提取绘图数据
    x = df_valid['r2_test'].values        # x轴：R²分数
    y = df_valid['equilibrium_barrier'].values  # y轴：预测势垒
    equilibrium_dz_values = df_valid['equilibrium_dz'].values  # 颜色映射：平衡距离
    labels = df_valid['info'].values
    
    # 处理对数坐标的数据预处理
    if log:
        # 为了避免对数坐标的问题，将0或负值设置为一个很小的正值
        y_min_positive = 0.01  # 最小正值
        y = np.where(y <= 0, y_min_positive, y)
        
        # 更新superlubricity筛选条件以适应对数坐标 - 阈值改为0.8
        superlubricity_mask = (x >= quality_threshold) & (y >= y_min_positive) & (y <= barrier_threshold)
    else:
        # 非对数坐标的原始筛选条件 - 阈值改为0.8
        superlubricity_mask = (x >= quality_threshold) & (y >= 0) & (y <= barrier_threshold)
    
    # 计算预测成功率（R² > 0.8）
    high_quality_mask = x > quality_threshold
    success_rate = np.sum(high_quality_mask) / len(x) * 100
    
    # 识别具有超润滑潜力的材料
    superlubricity_materials = df_valid[superlubricity_mask]
    
    # 根据R²值计算散点大小
    min_size, max_size = 80, 150
    sizes = min_size + (max_size - min_size) * np.clip(x, 0, 1)
    
    # 创建自定义颜色映射 - 使用更柔和的颜色用于普通材料点
    custom_colors = ['#7FB3D3', '#95A5A6', '#BDC3C7', '#D5DBDB']
    custom_cmap = LinearSegmentedColormap.from_list('distance', custom_colors, N=256)
    
    # 设置颜色条范围
    vmin_distance = max(1.5, np.min(equilibrium_dz_values) - 0.2)
    vmax_distance = min(6.0, np.max(equilibrium_dz_values) + 0.2)
    
    # 分层绘制：先绘制普通点，再绘制超润滑候选点
    # 1. 绘制非超润滑候选的普通点 - 使用更淡的颜色
    normal_mask = ~superlubricity_mask
    if np.any(normal_mask):
        scatter_normal = ax_main.scatter(x[normal_mask], y[normal_mask], 
                                       s=sizes[normal_mask], 
                                       c=equilibrium_dz_values[normal_mask], 
                                       cmap=custom_cmap,
                                       alpha=0.6,  # 降低透明度，使普通点更淡
                                       edgecolors='white',
                                       linewidths=1.0,  # 减小边框宽度
                                       vmin=vmin_distance, 
                                       vmax=vmax_distance,
                                       zorder=10,
                                       label='Regular Materials')
    
    # 2. 绘制超润滑候选材料 - 使用鲜艳的颜色和五角星
    superlubricity_info = []
    if len(superlubricity_materials) > 0:
        x_super = superlubricity_materials['r2_test'].values
        y_super = superlubricity_materials['equilibrium_barrier'].values
        dz_super = superlubricity_materials['equilibrium_dz'].values
        
        # 使用鲜艳的固定颜色五角星标记超润滑候选材料
        scatter_super = ax_main.scatter(x_super, y_super, 
                                      s=250,  # 五角星更大一些 
                                      c=colors['superlubricity_star'],  # 使用鲜艳的固定颜色
                                      marker='*',  # 五角星
                                      alpha=1.0,  # 完全不透明
                                      edgecolors='white',
                                      linewidths=3.0,  # 更粗的白色边框
                                      zorder=30,
                                      label=f'Superlubricity Candidates ({len(superlubricity_materials)})')
        
        # 收集超润滑材料信息用于右侧标注
        for idx, (_, row) in enumerate(superlubricity_materials.iterrows()):
            superlubricity_info.append({
                'Material': row['info'],
                'R²': row['r2_test'],
                'Barrier': row['equilibrium_barrier'],
                'Distance': row['equilibrium_dz']
            })
    
    # 设置y轴缩放类型
    if log:
        ax_main.set_yscale('log')
        y_label = 'Energy Barrier at Equilibrium (meV/Å²) [Log Scale]'
        # 预先计算对数坐标的y轴范围，供后面使用
        y_min_plot = max(0.01, np.min(y) * 0.5)
        y_max_plot = max(np.max(y) * 2, 20)
    else:
        y_label = 'Energy Barrier at Equilibrium (meV/Å²)'
    
    # 添加参考线标识超润滑潜力区域 - 阈值改为0.8
    ax_main.axhline(y=barrier_threshold, color=colors['reference_line'], linestyle='--', 
                   linewidth=2.0, alpha=0.8, label=f'Barrier Threshold: {barrier_threshold} meV/Å²', zorder=5)
    ax_main.axvline(x=quality_threshold, color=colors['reference_line'], linestyle='--', 
                   linewidth=2.0, alpha=0.8, label=f'Quality Threshold: R²={quality_threshold}', zorder=5)
    
    # 添加超润滑潜力区域的背景色 - 使用更鲜艳的颜色和更高的透明度
    if log:
        # 对数坐标下的背景区域设置
        log_y_min = np.log10(y_min_plot)
        log_y_max = np.log10(y_max_plot)
        log_y_10 = np.log10(10)
        
        # 阴影区域应该从图表底部到10 meV/Å²
        # ymin_relative = 0 (图表底部)
        # ymax_relative对应10 meV/Å²的相对位置
        ymin_relative = 0  # 从图表底部开始
        ymax_relative = max(0, min(1, (log_y_10 - log_y_min) / (log_y_max - log_y_min)))
        
        # 只有当10 meV/Å²在可视范围内时才显示阴影 - 阈值改为0.8，使用更鲜艳的颜色
        if log_y_10 >= log_y_min and log_y_10 <= log_y_max:
            ax_main.axvspan(quality_threshold, 1.0, ymin=ymin_relative, ymax=ymax_relative, 
                           alpha=0.15, color=colors['superlubricity'], zorder=1)
    else:
        # 线性坐标下的背景区域设置 - 阈值改为0.8，使用更鲜艳的颜色
        y_max_bg = max(y.max(), 15)
        ax_main.axvspan(quality_threshold, 1.0, ymin=0/y_max_bg, ymax=barrier_threshold/y_max_bg, 
                       alpha=0.15, color=colors['superlubricity'], zorder=1)
    
    # 创建颜色条 - 调整位置和大小
    cbar = plt.colorbar(scatter_normal if np.any(normal_mask) else scatter_super, 
                       ax=ax_main, shrink=0.8, aspect=30, pad=0.02)
    cbar.set_label('Equilibrium Distance (Å)', fontsize=11, fontweight='medium')
    cbar.ax.tick_params(labelsize=9)
    
    # 设置主图坐标轴样式
    ax_main.set_xlabel('Model Quality (R²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    ax_main.set_ylabel(y_label, 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    
    # 设置标题 - 更新阈值说明
    title_text = f'Superlubricity Potential Assessment\nPrediction Success Rate (R² > {quality_threshold}): {success_rate:.1f}% ({np.sum(high_quality_mask)}/{len(x)})'
    ax_main.set_title(title_text, 
                     fontsize=14, 
                     fontweight='medium',
                     pad=15,
                     color=colors['text'])
    
    # 优化坐标轴范围
    ax_main.set_xlim(0, 1.02)  # x轴从0开始到1
    
    if log:
        # 对数坐标的y轴范围设置
        ax_main.set_ylim(y_min_plot, y_max_plot)
    else:
        # 线性坐标的y轴范围设置
        y_range = np.max(y) - np.min(y)
        ax_main.set_ylim(0, max(np.max(y) + y_range*0.1, 15))
    
    # 设置刻度
    ax_main.set_xticks(np.arange(0, 1.1, 0.1))  # x轴刻度：0, 0.1, 0.2, ..., 1.0
    ax_main.xaxis.set_minor_locator(AutoMinorLocator(2))
    
    if log:
        # 对数坐标不需要手动设置y轴刻度，matplotlib会自动处理
        pass
    else:
        # 线性坐标的y轴刻度设置
        ax_main.yaxis.set_major_locator(MaxNLocator(nbins=8, prune='both'))
        ax_main.yaxis.set_minor_locator(AutoMinorLocator(2))
    
    # 添加网格线
    ax_main.grid(True, 
                linestyle='-', 
                alpha=0.15, 
                color=colors['grid'],
                linewidth=0.5,
                zorder=0)
    ax_main.set_axisbelow(True)
    
    # 美化边框
    ax_main.spines['left'].set_linewidth(1.2)
    ax_main.spines['bottom'].set_linewidth(1.2)
    ax_main.spines['left'].set_color('#34495e')
    ax_main.spines['bottom'].set_color('#34495e')
    
    # 添加图例
    legend = ax_main.legend(frameon=True, 
                           fancybox=True, 
                           framealpha=0.95,
                           edgecolor='#bdc3c7',
                           facecolor='white',
                           loc='upper left',
                           fontsize=10)
    legend.get_frame().set_linewidth(0.8)
    
    # 右侧标注区域 - 简洁的文本列表
    ax_annotation.axis('off')  # 关闭坐标轴
    
    # 添加总体统计信息到主图左上角 - 更新阈值说明
    stats_text = (
        f"Total: {len(df_valid)} materials\n"
        f"High Quality (R²>{quality_threshold}): {np.sum(high_quality_mask)}\n"
        f"Candidates: {len(superlubricity_info)}"
    )
    
    ax_main.text(0.02, 0.80, stats_text,
                transform=ax_main.transAxes,
                fontsize=10,
                verticalalignment='top',
                horizontalalignment='left',
                bbox=dict(boxstyle='round,pad=0.4',
                         facecolor='white',
                         edgecolor=colors['superlubricity'],
                         alpha=0.95,
                         linewidth=1.2),
                color=colors['text'],
                zorder=40)
    
    # 右侧显示超润滑候选材料的简洁列表
    if superlubricity_info:
        # 标题
        ax_annotation.text(0.05, 0.95, 'Superlubricity Candidates', 
                          transform=ax_annotation.transAxes,
                          fontsize=14,
                          fontweight='bold',
                          ha='left',
                          va='top',
                          color=colors['text'])
        
        # 添加说明 - 更新阈值说明
        if log:
            criteria_text = f"Selection: R² ≥ {quality_threshold}, Barrier: 0-{barrier_threshold} meV/Å²"
        else:
            criteria_text = f"Selection: R² ≥ {quality_threshold}, Barrier: 0-{barrier_threshold} meV/Å²"
        
        ax_annotation.text(0.05, 0.88, criteria_text,
                          transform=ax_annotation.transAxes,
                          fontsize=10,
                          ha='left',
                          va='top',
                          color=colors['text'],
                          style='italic')
        
        # 材料列表 - 简洁格式，使用鲜艳颜色
        y_start = 0.78
        for i, item in enumerate(superlubricity_info):
            material_name = item['Material']
            # 截断过长的材料名称
            if len(material_name) > 20:
                material_name = material_name[:17] + '...'
            
            # 材料信息 - 使用紧凑格式和鲜艳颜色
            material_text = f"★ {material_name}\n   R²={item['R²']:.3f}, B={item['Barrier']:.1f} meV/Å²"
            
            ax_annotation.text(0.05, y_start - i*0.12, material_text,
                              transform=ax_annotation.transAxes,
                              fontsize=10,
                              ha='left',
                              va='top',
                              color=colors['superlubricity_star'],  # 使用鲜艳颜色
                              fontweight='bold')  # 加粗字体
            
            # 如果材料太多，避免超出显示区域
            if y_start - (i+1)*0.12 < 0.1:
                remaining = len(superlubricity_info) - i - 1
                if remaining > 0:
                    ax_annotation.text(0.05, y_start - (i+1)*0.12, f"... and {remaining} more",
                                      transform=ax_annotation.transAxes,
                                      fontsize=9,
                                      ha='left',
                                      va='top',
                                      color=colors['text'],
                                      style='italic')
                break
    else:
        # 如果没有符合条件的材料
        ax_annotation.text(0.5, 0.5, 'No superlubricity\ncandidates found',
                          transform=ax_annotation.transAxes,
                          fontsize=12,
                          ha='center',
                          va='center',
                          color=colors['text'],
                          bbox=dict(boxstyle='round,pad=0.5',
                                   facecolor='#ffebee',
                                   edgecolor='#e57373',
                                   alpha=0.9,
                                   linewidth=1.0))
    
    # 优化布局
    plt.tight_layout()
    
    # 保存高质量图像
    plt.savefig(os.path.join(save_path, file_name), 
               dpi=300, 
               bbox_inches='tight',
               facecolor='white',
               edgecolor='none',
               format='png')
    plt.close(fig)
    """
    #print(f"✅ Nature级别平衡势垒散点图已生成，包含{len(df_valid)}个材料数据点")
    print(f"📊 预测成功率 (R²>{quality_threshold}): {success_rate:.1f}% ({np.sum(high_quality_mask)}/{len(x)})")
    print(f"🎯 超润滑候选材料: {len(superlubricity_info)}个")
    if superlubricity_info:
        print("🔬 超润滑候选材料列表:")
        for item in superlubricity_info:
            print(f"   ★ {item['Material']} (R²={item['R²']:.3f}, 势垒={item['Barrier']:.2f} meV/Å²)")
    """    
    return fig

def plot_friction_coefficient(df_friction_coefficient, save_path, file_name, scale_mode='auto',custom_info_select=None):
    """
    绘制摩擦系数散点图，x轴为R²分数，y轴为摩擦系数，Nature发表级别设计
    平衡距离用颜色表示，点的大小根据数据质量调整。
    添加超润滑潜力评估线：R²>0.9 且 摩擦系数<0.01
    
    参数:
        df_friction_coefficient: pd.DataFrame, 数据框，包含列 ['info','r2_test','equilibrium_dz','equilibrium_energy','equilibrium_barrier','offset_dz','offset_energy','offset_barrier','max_min_distance','delta_energy','delta_N','friction_coefficient','super_lubricity_descriptor']
        save_path: str, 图表保存路径
        file_name: str, 图表文件名
        scale_mode: str, 坐标轴缩放模式选择：
            - 'log': 对数坐标，适合大范围数据
            - 'linear': 线性坐标（原始模式）
        custom_info_select: list, 自定义材料
    
    返回:
        fig: matplotlib.figure.Figure, 图表对象
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator, LogLocator, LogFormatter, FuncFormatter, SymmetricalLogLocator
    from matplotlib.colors import LinearSegmentedColormap
    import os
    
    #定义阈值方便修改
    quality_threshold = 0.90
    friction_threshold = 0.11
    
    # 清理和重置绘图设置
    plt.close('all')
    plt.style.use('default')
    font_family = set_font()
    # 设置Nature期刊级别的绘图参数
    plt.rcParams.update({
        'font.size': 11,
        'font.family': font_family,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # Nature期刊级别的配色方案 - 增强对比度
    colors = {
        'superlubricity': '#FF6B35',  # 鲜艳橙红色 - 超润滑潜力区域
        'superlubricity_star': '#FF1744',  # 鲜艳红色 - 超润滑候选者星标
        'high_quality': '#1f77b4',   # 蓝色 - 高质量预测
        'medium_quality': '#FFD700',  # 金色 - 中等质量预测  
        'low_quality': '#DC143C',     # 深红色 - 低质量预测
        'reference_line': '#E74C3C',  # 红色 - 参考线
        'text': '#2C3E50',            # 文本颜色
        'grid': '#7f8c8d'             # 网格颜色
    }
    
    # 检查数据是否含有必要的列
    required_cols = ['info', 'r2_test', 'equilibrium_dz', 'friction_coefficient']
    for col in required_cols:
        if col not in df_friction_coefficient.columns:
            print(f"错误: 输入数据缺少必要的列: {col}")
            return None
    
    # 检查数据是否足够
    if len(df_friction_coefficient) < 1:
        print("错误: 输入数据为空")
        return None
    
    # 提取数据并过滤掉NaN值
    valid_mask = ~(df_friction_coefficient['equilibrium_dz'].isna() | 
                   df_friction_coefficient['friction_coefficient'].isna() | 
                   df_friction_coefficient['r2_test'].isna())
    # 过滤摩擦系数为负数的行
    valid_mask &= df_friction_coefficient['friction_coefficient'] > 0
    df_valid = df_friction_coefficient[valid_mask].copy()
    
    if len(df_valid) == 0:
        print("错误: 所有数据都包含NaN值")
        return None
    
    # 提取绘图数据
    x = df_valid['r2_test'].values        # x轴：R²分数
    y = df_valid['friction_coefficient'].values  # y轴：摩擦系数
    equilibrium_dz_values = df_valid['equilibrium_dz'].values  # 颜色映射：平衡距离

    fig = plt.figure(figsize=(10, 7), dpi=300, facecolor='white')
    ax_main = fig.add_subplot(111)     # 主散点图
    
    # 处理不同坐标模式的数据预处理
    y_processed = y.copy()
    
    if scale_mode in ['log']:
        # 对数和symlog模式：处理0或负值
        y_min_positive = 1e-6  # 最小正值
        y_processed = np.where(y_processed <= 0, y_min_positive, y_processed)
        superlubricity_mask = (x >= quality_threshold) & (y_processed >= y_min_positive) & (y_processed <= friction_threshold)
    else:
        # 线性和双图模式：原始筛选条件
        superlubricity_mask = (x >= quality_threshold) & (y_processed >= 0) & (y_processed <= friction_threshold)
    
    # 计算预测成功率（R² > 0.9）
    high_quality_mask = x > quality_threshold
    success_rate = np.sum(high_quality_mask) / len(x) * 100
    
    # 识别具有超润滑潜力的材料
    superlubricity_materials = df_valid[superlubricity_mask]
    
    # 新增：识别自定义材料
    custom_materials_mask = np.zeros(len(df_valid), dtype=bool)
    custom_materials_info = []
    
    if custom_info_select is not None and len(custom_info_select) > 0:
        for custom_name in custom_info_select:
            # 找到所有以custom_name开头的材料
            custom_mask = df_valid['info'].str.startswith(custom_name, na=False)
            custom_materials_mask |= custom_mask
            
            # 记录匹配的材料信息
            matched_materials = df_valid[custom_mask]
            for _, row in matched_materials.iterrows():
                custom_materials_info.append({
                    'Material': row['info'],
                    'Base_Name': custom_name,
                    'R²': row['r2_test'],
                    'Friction': row['friction_coefficient'],
                    'Distance': row['equilibrium_dz'],
                    'x_pos': row['r2_test'],
                    'y_pos': row['friction_coefficient']
                })
    
    # 根据R²值计算散点大小
    min_size, max_size = 80, 150
    sizes = min_size + (max_size - min_size) * np.clip(x, 0, 1)
    
    # 创建自定义颜色映射
    custom_colors = ['#7FB3D3', '#95A5A6', '#BDC3C7', '#D5DBDB']
    custom_cmap = LinearSegmentedColormap.from_list('distance', custom_colors, N=256)
    
    # 设置颜色条范围
    vmin_distance = max(1.5, np.min(equilibrium_dz_values) - 0.2)
    vmax_distance = min(6.0, np.max(equilibrium_dz_values) + 0.2)
    
    # 绘制主图的数据点
    def plot_scatter_data(ax, use_processed_y=True):
        y_plot = y_processed if use_processed_y else y
        
        # 分层绘制：先绘制普通点，再绘制超润滑候选点，最后绘制自定义材料点
        normal_mask = ~superlubricity_mask & ~custom_materials_mask
        scatter_objects = []
        
        if np.any(normal_mask):
            scatter_normal = ax.scatter(x[normal_mask], y_plot[normal_mask], 
                                       s=sizes[normal_mask], 
                                       c=equilibrium_dz_values[normal_mask], 
                                       cmap=custom_cmap,
                                       alpha=0.6,
                                       edgecolors='white',
                                       linewidths=1.0,
                                       vmin=vmin_distance, 
                                       vmax=vmax_distance,
                                       zorder=10,
                                       label='Regular Materials')
            scatter_objects.append(scatter_normal)
        
        # 绘制超润滑候选材料
        if len(superlubricity_materials) > 0:
            x_super = superlubricity_materials['r2_test'].values
            y_super = superlubricity_materials['friction_coefficient'].values
            if use_processed_y and scale_mode in ['log', 'symlog']:
                y_super = np.where(y_super <= 0, 1e-6, y_super)
            
            scatter_super = ax.scatter(x_super, y_super, 
                                      s=250, 
                                      c=colors['superlubricity_star'],
                                      marker='*',
                                      alpha=1.0,
                                      edgecolors='white',
                                      linewidths=3.0,
                                      zorder=30,
                                      label=f'Superlubricity Candidates ({len(superlubricity_materials)})')
            scatter_objects.append(scatter_super)
        
        # 新增：绘制自定义材料
        if len(custom_materials_info) > 0:
            x_custom = x[custom_materials_mask]
            y_custom = y_plot[custom_materials_mask]
            
            scatter_custom = ax.scatter(x_custom, y_custom,
                                      s=120,
                                      c='#1A237E',  # 深蓝色 (Nature风格)
                                      marker='o',   # 圆形，更符合Nature风格
                                      alpha=0.80,
                                      edgecolors='#FFD54F',  # 金色边框，增强对比度
                                      linewidths=1.0,
                                      zorder=25,
                                      label=f'Custom Materials ({len(custom_materials_info)})')
            scatter_objects.append(scatter_custom)
            
            # 添加材料名称注释
            for material in custom_materials_info:
                x_pos = material['x_pos']
                y_pos = material['y_pos'] if not use_processed_y else (
                    max(1e-6, material['y_pos']) if scale_mode in ['log', 'symlog'] and material['y_pos'] <= 0 
                    else material['y_pos']
                )
                
                # 简化材料名称用于注释
                material_name = material['Material']
                if len(material_name) > 15:
                    material_name = material_name[:12] + '...'
                
                # 添加Nature级别的精美文本注释，带箭头指向材料点
                ax.annotate(material_name,
                           xy=(x_pos, y_pos),
                           xytext=(-5, 10),  # 优化的文本偏移量，更符合Nature风格
                           textcoords='offset points',
                           fontsize=5,  # 更大的字体以提高可读性
                           fontweight='bold',
                           color='#212121',  # 深灰色文本，符合Nature杂志风格
                           bbox=dict(facecolor='white',
                                   edgecolor='#1976D2',  # 蓝色边框，符合Nature配色
                                   alpha=0.6,
                                   linewidth=0.5,
                                   boxstyle='round,pad=0.2'),
                           arrowprops=dict(arrowstyle='-|>',  # 更专业的箭头样式
                                         connectionstyle='arc3,rad=0.2',
                                         color='#1976D2',  # 匹配边框颜色
                                         linewidth=1.2,
                                         alpha=1.0),
                           ha='center',  # 水平居中对齐
                           va='center',  # 垂直居中对齐
                           zorder=40)  # 确保注释位于最上层
        
        return scatter_objects
    
    # 绘制主图
    scatter_objects = plot_scatter_data(ax_main)
    
    # 设置主图的坐标轴样式
    def setup_axis_scale(ax, y_plot_data, is_zoom=False):
        if scale_mode == 'log':
            ax.set_yscale('log')
            y_label = 'Friction Coefficient [Log Scale]'
            
            # 改进的对数坐标范围设置
            y_positive = y_plot_data[y_plot_data > 0]
            if len(y_positive) > 0:
                y_min_plot = max(1e-6, np.min(y_positive) * 0.5)
                y_max_plot = min(np.max(y_positive) * 2, 10)
            else:
                y_min_plot, y_max_plot = 1e-6, 10
            
            ax.set_ylim(y_min_plot, y_max_plot)
            
            # 改进的科学计数法格式化器
            def scientific_formatter(x, pos):
                if x == 0:
                    return '0'
                
                exp = int(np.floor(np.log10(abs(x))))
                
                if -3 <= exp <= 1:
                    if x < 0.001:
                        return f'{x:.1e}'
                    elif x < 0.01:
                        return f'{x:.4f}'.rstrip('0').rstrip('.')
                    elif x < 0.1:
                        return f'{x:.3f}'.rstrip('0').rstrip('.')
                    else:
                        return f'{x:.2f}'.rstrip('0').rstrip('.')
                
                mantissa = x / (10 ** exp)
                if abs(mantissa - 1.0) < 1e-10:
                    return f'10$^{{{exp}}}$'
                else:
                    return f'{mantissa:.1f}×10$^{{{exp}}}$'
            
            # 设置对数刻度
            major_ticks = []
            exp_start = max(-6, int(np.floor(np.log10(y_min_plot))))
            exp_end = min(2, int(np.ceil(np.log10(y_max_plot))))
            
            for exp in range(exp_start, exp_end + 1):
                tick_val = 10 ** exp
                if y_min_plot <= tick_val <= y_max_plot:
                    major_ticks.append(tick_val)
            
            if major_ticks:
                ax.set_yticks(major_ticks)
                ax.yaxis.set_major_formatter(FuncFormatter(scientific_formatter))
            
            ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
            
        else:  # linear模式
            y_label = 'Friction Coefficient'
            if is_zoom:
                # 放大图只显示小值区域
                ax.set_ylim(0, friction_threshold * 3)
            else:
                y_range = np.max(y_plot_data) - np.min(y_plot_data)
                ax.set_ylim(0, max(np.max(y_plot_data) + y_range*0.1, friction_threshold * 2))
            
            ax.yaxis.set_major_locator(MaxNLocator(nbins=8, prune='both'))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        
        return y_label
    
    # 设置主图坐标轴
    y_label = setup_axis_scale(ax_main, y_processed)
    
    # 添加参考线标识超润滑潜力区域
    ax_main.axhline(y=friction_threshold, color=colors['reference_line'], linestyle='--', 
                   linewidth=2.0, alpha=0.8, label=f'Friction Threshold: {friction_threshold}', zorder=5)
    ax_main.axvline(x=quality_threshold, color=colors['reference_line'], linestyle='--', 
                   linewidth=2.0, alpha=0.8, label=f'Quality Threshold: R²={quality_threshold}', zorder=5)
    
    # 添加超润滑潜力区域的背景色
    def add_background_region(ax, y_plot_data):
        if scale_mode == 'log':
            y_positive = y_plot_data[y_plot_data > 0]
            if len(y_positive) > 0:
                log_y_min = np.log10(max(1e-6, np.min(y_positive) * 0.5))
                log_y_max = np.log10(min(np.max(y_positive) * 2, 10))
                log_y_threshold = np.log10(friction_threshold)
                
                ymin_relative = 0
                ymax_relative = max(0, min(1, (log_y_threshold - log_y_min) / (log_y_max - log_y_min)))
                
                if log_y_threshold >= log_y_min and log_y_threshold <= log_y_max:
                    ax.axvspan(quality_threshold, 1.0, ymin=ymin_relative, ymax=ymax_relative, 
                             alpha=0.15, color=colors['superlubricity'], zorder=1)
        else:  # linear
            y_max_bg = max(np.max(y_plot_data), friction_threshold * 2)
            ax.axvspan(quality_threshold, 1.0, ymin=0/y_max_bg, ymax=friction_threshold/y_max_bg, 
                     alpha=0.15, color=colors['superlubricity'], zorder=1)
    
    add_background_region(ax_main, y_processed)
    
    # 创建颜色条
    if scatter_objects:
        cbar = plt.colorbar(scatter_objects[0], ax=ax_main, shrink=0.8, aspect=30, pad=0.02)
        cbar.set_label('Equilibrium Distance (Å)', fontsize=11, fontweight='medium')
        cbar.ax.tick_params(labelsize=9)
    
    # 设置主图坐标轴样式
    ax_main.set_xlabel('Model Quality (R²)', fontsize=12, fontweight='medium', color=colors['text'])
    ax_main.set_ylabel(y_label, fontsize=12, fontweight='medium', color=colors['text'])
    
    # 设置标题
    scale_info = {
        'log': 'Log Scale',
        'linear': 'Linear Scale'
    }
    title_text = f'Friction Coefficient Analysis ({scale_info.get(scale_mode, scale_mode)})\nPrediction Success Rate (R² > {quality_threshold}): {success_rate:.1f}% ({np.sum(high_quality_mask)}/{len(x)})'
    ax_main.set_title(title_text, fontsize=14, fontweight='medium', pad=15, color=colors['text'])
    
    # 优化坐标轴范围
    ax_main.set_xlim(0, 1.02)
    ax_main.set_xticks(np.arange(0, 1.1, 0.1))
    ax_main.xaxis.set_minor_locator(AutoMinorLocator(2))
    
    # 添加网格线
    ax_main.grid(True, linestyle='-', alpha=0.15, color=colors['grid'], linewidth=0.5, zorder=0)
    ax_main.set_axisbelow(True)
    
    # 美化边框
    ax_main.spines['left'].set_linewidth(1.2)
    ax_main.spines['bottom'].set_linewidth(1.2)
    ax_main.spines['left'].set_color('#34495e')
    ax_main.spines['bottom'].set_color('#34495e')
    
    # 添加图例
    legend = ax_main.legend(frameon=True, fancybox=True, framealpha=0.95,
                           edgecolor='#bdc3c7', facecolor='white',
                           loc='upper left', fontsize=10)
    legend.get_frame().set_linewidth(0.8)

    
    # 优化布局
    plt.tight_layout()
    
    # 保存高质量图像
    save_filename = f"{file_name.rsplit('.', 1)[0]}_{scale_mode}.png" if '.' in file_name else f"{file_name}_{scale_mode}.png"
    plt.savefig(os.path.join(save_path, save_filename), 
               dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none', format='png')
    plt.close(fig)
     
    
    return fig

def plot_superlubricity_descriptor(df, save_path, file_name, custom_info_select, log=False):
    """
    绘制超润滑材料描述符散点图，x轴为R²分数，y轴为超润滑材料描述符大小；Nature发表级别设计
    平衡距离用颜色表示，点的大小根据数据质量调整。
    自定义材料用浅色三角表示，超润滑材料用红色五角星表示。
    添加超润滑潜力评估线：R²>0.9 且 超润滑材料描述符<0.02
    
    参数:
        df: pd.DataFrame, 数据框，包含列 ['info','r2_test','equilibrium_dz','equilibrium_energy','equilibrium_barrier','offset_dz','offset_energy','offset_barrier','max_min_distance','delta_energy','delta_N','friction_coefficient','super_lubricity_descriptor']
        save_path: str, 图表保存路径
        file_name: str, 图表文件名
        custom_info_select: list, 自定义材料名称列表，用于标识特定材料
        log: bool, 是否对y轴使用对数分布，默认False
    
    返回:
        fig: matplotlib.figure.Figure, 图表对象
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    from matplotlib.colors import LinearSegmentedColormap
    import os
    
    # 定义阈值方便修改
    quality_threshold = 0.9
    descriptor_threshold = 0.02
    
    # 清理和重置绘图设置
    plt.close('all')
    plt.style.use('default')
    font_family = set_font()
    # 设置Nature期刊级别的绘图参数
    plt.rcParams.update({
        'font.size': 11,
        'font.family': font_family,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # Nature期刊级别的配色方案
    colors = {
        'superlubricity': '#FF6B35',  # 鲜艳橙红色 - 超润滑潜力区域
        'superlubricity_star': '#FF1744',  # 鲜艳红色 - 超润滑候选者星标
        'custom_material': '#9C27B0',  # 紫色 - 自定义材料
        'high_quality': '#1f77b4',   # 蓝色 - 高质量预测
        'medium_quality': '#FFD700',  # 金色 - 中等质量预测  
        'low_quality': '#DC143C',     # 深红色 - 低质量预测
        'reference_line': '#E74C3C',  # 红色 - 参考线
        'text': '#2C3E50',            # 文本颜色
        'grid': '#7f8c8d'             # 网格颜色
    }
    
    # 创建具有侧边栏的图表布局
    fig = plt.figure(figsize=(14, 7), dpi=300, facecolor='white')
    
    # 创建网格布局：主图和侧边栏
    gs = plt.GridSpec(1, 2, width_ratios=[10, 4], figure=fig)
    ax_main = fig.add_subplot(gs[0, 0])     # 主散点图
    ax_annotation = fig.add_subplot(gs[0, 1])  # 标注区域
    
    # 检查数据是否含有必要的列
    required_cols = ['info', 'r2_test', 'equilibrium_dz', 'super_lubricity_descriptor']
    for col in required_cols:
        if col not in df.columns:
            print(f"错误: 输入数据缺少必要的列: {col}")
            return None
    
    # 检查数据是否足够
    if len(df) < 1:
        print("错误: 输入数据为空")
        return None
    
    # 提取数据并过滤掉NaN值
    valid_mask = ~(df['equilibrium_dz'].isna() | df['super_lubricity_descriptor'].isna() | df['r2_test'].isna())
    df_valid = df[valid_mask].copy()
    
    if len(df_valid) == 0:
        print("错误: 所有数据都包含NaN值")
        return None
    
    # 提取绘图数据
    x = df_valid['r2_test'].values        # x轴：R²分数
    y = df_valid['super_lubricity_descriptor'].values  # y轴：超润滑材料描述符
    equilibrium_dz_values = df_valid['equilibrium_dz'].values  # 颜色映射：平衡距离
    labels = df_valid['info'].values
    
    # 处理对数坐标的数据预处理
    if log:
        # 为了避免对数坐标的问题，将0或负值设置为一个很小的正值
        y_min_positive = 1e-6  # 最小正值
        y = np.where(y <= 0, y_min_positive, y)
        
        # 更新superlubricity筛选条件以适应对数坐标
        superlubricity_mask = (x >= quality_threshold) & (y >= y_min_positive) & (y <= descriptor_threshold)
    else:
        # 非对数坐标的原始筛选条件
        superlubricity_mask = (x >= quality_threshold) & (y <= descriptor_threshold) & (y >= 0)
    
    # 计算预测成功率（R² > 0.9）
    high_quality_mask = x > quality_threshold
    success_rate = np.sum(high_quality_mask) / len(x) * 100
    
    # 识别具有超润滑潜力的材料
    superlubricity_materials = df_valid[superlubricity_mask]
    
    # 根据R²值计算散点大小
    min_size, max_size = 80, 150
    sizes = min_size + (max_size - min_size) * np.clip(x, 0, 1)
    
    # 创建自定义颜色映射
    custom_colors = ['#7FB3D3', '#95A5A6', '#BDC3C7', '#D5DBDB']
    custom_cmap = LinearSegmentedColormap.from_list('distance', custom_colors, N=256)
    
    # 设置颜色条范围
    vmin_distance = max(1.5, np.min(equilibrium_dz_values) - 0.2)
    vmax_distance = min(6.0, np.max(equilibrium_dz_values) + 0.2)
    
    # 识别自定义材料
    custom_materials_mask = np.zeros(len(df_valid), dtype=bool)
    custom_materials_info_list = []
    
    if custom_info_select is not None and len(custom_info_select) > 0:
        for custom_name in custom_info_select:
            # 找到所有以custom_name开头的材料
            custom_mask = df_valid['info'].str.startswith(custom_name, na=False)
            custom_materials_mask |= custom_mask 
            
            # 记录匹配的材料信息
            matched_materials = df_valid[custom_mask]
            for _, row in matched_materials.iterrows():
                custom_materials_info_list.append({
                    'Material': row['info'],
                    'Base_Name': custom_name,
                    'R²': row['r2_test'],
                    'Descriptor': row['super_lubricity_descriptor'],
                    'Distance': row['equilibrium_dz'],
                    'x_pos': row['r2_test'],
                    'y_pos': row['super_lubricity_descriptor']
                })
    
    # 分层绘制：先绘制普通点，再绘制自定义材料，最后绘制超润滑候选点
    # 1. 绘制非超润滑候选且非自定义材料的普通点
    normal_mask = ~superlubricity_mask & ~custom_materials_mask
    if np.any(normal_mask):
        scatter_normal = ax_main.scatter(x[normal_mask], y[normal_mask], 
                                       s=sizes[normal_mask], 
                                       c=equilibrium_dz_values[normal_mask], 
                                       cmap=custom_cmap,
                                       alpha=0.6,
                                       edgecolors='white',
                                       linewidths=1.0,
                                       vmin=vmin_distance, 
                                       vmax=vmax_distance,
                                       zorder=10,
                                       label='Regular Materials')
    
    # 2. 绘制自定义材料 - 使用浅色三角
    if np.any(custom_materials_mask):
        scatter_custom = ax_main.scatter(x[custom_materials_mask], y[custom_materials_mask], 
                                       s=sizes[custom_materials_mask] * 1.2,  # 稍大一些
                                       c=colors['custom_material'],
                                       marker='^',  # 三角形
                                       alpha=0.7,
                                       edgecolors='white',
                                       linewidths=2.0,
                                       zorder=20,
                                       label=f'Custom Materials ({np.sum(custom_materials_mask)})')
    
    # 3. 绘制超润滑候选材料 - 使用鲜艳的颜色和五角星
    superlubricity_info = []
    if len(superlubricity_materials) > 0:
        x_super = superlubricity_materials['r2_test'].values
        y_super = superlubricity_materials['super_lubricity_descriptor'].values
        dz_super = superlubricity_materials['equilibrium_dz'].values
        
        # 使用鲜艳的固定颜色五角星标记超润滑候选材料
        scatter_super = ax_main.scatter(x_super, y_super, 
                                      s=250,  # 五角星更大一些 
                                      c=colors['superlubricity_star'],
                                      marker='*',  # 五角星
                                      alpha=1.0,
                                      edgecolors='white',
                                      linewidths=3.0,
                                      zorder=30,
                                      label=f'Superlubricity Candidates ({len(superlubricity_materials)})')
        
        # 收集超润滑材料信息用于右侧标注
        for idx, (_, row) in enumerate(superlubricity_materials.iterrows()):
            superlubricity_info.append({
                'Material': row['info'],
                'R²': row['r2_test'],
                'Descriptor': row['super_lubricity_descriptor'],
                'Distance': row['equilibrium_dz']
            })
    
    # 添加参考线标识超润滑潜力区域
    ax_main.axhline(y=descriptor_threshold, color=colors['reference_line'], linestyle='--', 
                   linewidth=2.0, alpha=0.8, label=f'Descriptor Threshold: {descriptor_threshold}', zorder=5)
    ax_main.axvline(x=quality_threshold, color=colors['reference_line'], linestyle='--', 
                   linewidth=2.0, alpha=0.8, label=f'Quality Threshold: R²={quality_threshold}', zorder=5)
    
    # 添加超润滑潜力区域的背景色
    if log:
        # 对数坐标下的背景区域设置
        log_y_min = np.log10(max(y.min(), 1e-6))
        log_y_max = np.log10(y.max())
        log_y_threshold = np.log10(descriptor_threshold)
        
        # 只有当阈值在可视范围内时才显示阴影
        if log_y_threshold >= log_y_min and log_y_threshold <= log_y_max:
            ymin_relative = 0  # 从图表底部开始
            ymax_relative = max(0, min(1, (log_y_threshold - log_y_min) / (log_y_max - log_y_min)))
            ax_main.axvspan(quality_threshold, 1.0, ymin=ymin_relative, ymax=ymax_relative, 
                           alpha=0.15, color=colors['superlubricity'], zorder=1)
    else:
        # 线性坐标下的背景区域设置
        y_max_bg = max(y.max(), 0.05)
        ax_main.axvspan(quality_threshold, 1.0, ymin=0/y_max_bg, ymax=descriptor_threshold/y_max_bg, 
                       alpha=0.15, color=colors['superlubricity'], zorder=1)
    
    # 创建颜色条
    if np.any(normal_mask):
        cbar = plt.colorbar(scatter_normal, ax=ax_main, shrink=0.8, aspect=30, pad=0.02)
    elif np.any(custom_materials_mask):
        # 如果没有普通点，使用自定义材料点创建颜色条
        scatter_for_cbar = ax_main.scatter(x[custom_materials_mask], y[custom_materials_mask], 
                                         c=equilibrium_dz_values[custom_materials_mask], 
                                         cmap=custom_cmap, s=0, alpha=0,
                                         vmin=vmin_distance, vmax=vmax_distance)
        cbar = plt.colorbar(scatter_for_cbar, ax=ax_main, shrink=0.8, aspect=30, pad=0.02)
    else:
        # 如果只有超润滑候选材料，创建一个虚拟的颜色条
        scatter_for_cbar = ax_main.scatter([0], [0], c=[vmin_distance], 
                                         cmap=custom_cmap, s=0, alpha=0,
                                         vmin=vmin_distance, vmax=vmax_distance)
        cbar = plt.colorbar(scatter_for_cbar, ax=ax_main, shrink=0.8, aspect=30, pad=0.02)
    
    cbar.set_label('Equilibrium Distance (Å)', fontsize=11, fontweight='medium')
    cbar.ax.tick_params(labelsize=9)
    
    # 设置主图坐标轴样式
    ax_main.set_xlabel('Model Quality (R²)', 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    # 设置y轴标签，根据是否使用对数坐标调整
    if log:
        y_label = 'Superlubricity Descriptor [Log Scale]'
    else:
        y_label = 'Superlubricity Descriptor'
    
    ax_main.set_ylabel(y_label, 
                      fontsize=12, 
                      fontweight='medium',
                      color=colors['text'])
    
    # 设置标题
    title_text = f'Superlubricity Descriptor Analysis\nPrediction Success Rate (R² > {quality_threshold}): {success_rate:.1f}% ({np.sum(high_quality_mask)}/{len(x)})'
    ax_main.set_title(title_text, 
                     fontsize=14, 
                     fontweight='medium',
                     pad=15,
                     color=colors['text'])
    
    # 优化坐标轴范围
    ax_main.set_xlim(0, 1.02)
    
    # 设置y轴缩放类型和范围
    if log:
        ax_main.set_yscale('log')
        # 对数坐标的y轴范围设置
        y_min_plot = max(1e-6, np.min(y) * 0.5)
        y_max_plot = max(np.max(y) * 2, 0.1)
        ax_main.set_ylim(y_min_plot, y_max_plot)
    else:
        # 线性坐标的y轴范围设置
        y_range = np.max(y) - np.min(y)
        ax_main.set_ylim(max(0, np.min(y) - y_range*0.05), np.max(y) + y_range*0.1)
    
    # 设置刻度
    ax_main.set_xticks(np.arange(0, 1.1, 0.1))
    ax_main.xaxis.set_minor_locator(AutoMinorLocator(2))
    
    if log:
        # 对数坐标不需要手动设置y轴刻度，matplotlib会自动处理
        pass
    else:
        # 线性坐标的y轴刻度设置
        ax_main.yaxis.set_major_locator(MaxNLocator(nbins=8, prune='both'))
        ax_main.yaxis.set_minor_locator(AutoMinorLocator(2))
    
    # 添加网格线
    ax_main.grid(True, 
                linestyle='-', 
                alpha=0.15, 
                color=colors['grid'],
                linewidth=0.5,
                zorder=0)
    ax_main.set_axisbelow(True)
    
    # 美化边框
    ax_main.spines['left'].set_linewidth(1.2)
    ax_main.spines['bottom'].set_linewidth(1.2)
    ax_main.spines['left'].set_color('#34495e')
    ax_main.spines['bottom'].set_color('#34495e')
    
    # 添加图例
    legend = ax_main.legend(frameon=True, 
                           fancybox=True, 
                           framealpha=0.95,
                           edgecolor='#bdc3c7',
                           facecolor='white',
                           loc='upper right',
                           fontsize=10)
    legend.get_frame().set_linewidth(0.8)
    
    # 右侧标注区域
    ax_annotation.axis('off')
    
    # 添加总体统计信息到主图左上角
    stats_text = (
        f"Total: {len(df_valid)} materials\n"
        f"High Quality (R²>{quality_threshold}): {np.sum(high_quality_mask)}\n"
        f"Candidates: {len(superlubricity_info)}\n"
        f"Custom Materials: {np.sum(custom_materials_mask)}"
    )
    
    ax_main.text(0.02, 0.85, stats_text,
                transform=ax_main.transAxes,
                fontsize=10,
                verticalalignment='top',
                horizontalalignment='left',
                bbox=dict(boxstyle='round,pad=0.4',
                         facecolor='white',
                         edgecolor=colors['superlubricity'],
                         alpha=0.95,
                         linewidth=1.2),
                color=colors['text'],
                zorder=40)
    
    # 右侧显示超润滑候选材料和自定义材料的列表
    y_pos = 0.95
    
    # 超润滑候选材料
    if superlubricity_info:
        ax_annotation.text(0.05, y_pos, 'Superlubricity Candidates', 
                          transform=ax_annotation.transAxes,
                          fontsize=14,
                          fontweight='bold',
                          ha='left',
                          va='top',
                          color=colors['text'])
        y_pos -= 0.07
        
        if log:
            criteria_text = f"Selection: R² ≥ {quality_threshold}, Descriptor: 1e-6-{descriptor_threshold}"
        else:
            criteria_text = f"Selection: R² ≥ {quality_threshold}, Descriptor ≤ {descriptor_threshold}"
        ax_annotation.text(0.05, y_pos, criteria_text,
                          transform=ax_annotation.transAxes,
                          fontsize=10,
                          ha='left',
                          va='top',
                          color=colors['text'],
                          style='italic')
        y_pos -= 0.08
        
        for i, item in enumerate(superlubricity_info):
            if y_pos < 0.1:
                remaining = len(superlubricity_info) - i
                if remaining > 0:
                    ax_annotation.text(0.05, y_pos, f"... and {remaining} more",
                                      transform=ax_annotation.transAxes,
                                      fontsize=9,
                                      ha='left',
                                      va='top',
                                      color=colors['text'],
                                      style='italic')
                break
                
            material_name = item['Material']
            if len(material_name) > 20:
                material_name = material_name[:17] + '...'
            
            material_text = f"★ {material_name}\n   R²={item['R²']:.3f}, D={item['Descriptor']:.4f}"
            
            ax_annotation.text(0.05, y_pos, material_text,
                              transform=ax_annotation.transAxes,
                              fontsize=10,
                              ha='left',
                              va='top',
                              color=colors['superlubricity_star'],
                              fontweight='bold')
            y_pos -= 0.12
    
    # 自定义材料
    if custom_materials_info_list and y_pos > 0.2:
        y_pos -= 0.05
        ax_annotation.text(0.05, y_pos, 'Custom Materials', 
                          transform=ax_annotation.transAxes,
                          fontsize=14,
                          fontweight='bold',
                          ha='left',
                          va='top',
                          color=colors['text'])
        y_pos -= 0.08
        
        for i, item in enumerate(custom_materials_info_list):
            if y_pos < 0.1:
                remaining = len(custom_materials_info_list) - i
                if remaining > 0:
                    ax_annotation.text(0.05, y_pos, f"... and {remaining} more",
                                      transform=ax_annotation.transAxes,
                                      fontsize=9,
                                      ha='left',
                                      va='top',
                                      color=colors['text'],
                                      style='italic')
                break
                
            material_name = item['Material']
            if len(material_name) > 20:
                material_name = material_name[:17] + '...'
            
            material_text = f"♦ {material_name}\n   R²={item['R²']:.3f}, D={item.get('Descriptor', 'N/A')}"
            
            ax_annotation.text(0.05, y_pos, material_text,
                              transform=ax_annotation.transAxes,
                              fontsize=10,
                              ha='left',
                              va='top',
                              color=colors['custom_material'],
                              fontweight='bold')
            y_pos -= 0.12
    
    # 如果没有符合条件的材料
    if not superlubricity_info and not custom_materials_info_list:
        ax_annotation.text(0.5, 0.5, 'No special materials\nfound',
                          transform=ax_annotation.transAxes,
                          fontsize=12,
                          ha='center',
                          va='center',
                          color=colors['text'],
                          bbox=dict(boxstyle='round,pad=0.5',
                                   facecolor='#ffebee',
                                   edgecolor='#e57373',
                                   alpha=0.9,
                                   linewidth=1.0))
    
    # 优化布局
    plt.tight_layout()
    
    # 保存高质量图像
    plt.savefig(os.path.join(save_path, file_name), 
               dpi=300, 
               bbox_inches='tight',
               facecolor='white',
               edgecolor='none',
               format='png')
    plt.close(fig)
    """
    print(f"✅ Nature级别超润滑描述符散点图已生成，包含{len(df_valid)}个材料数据点")
    print(f"📊 预测成功率 (R²>{quality_threshold}): {success_rate:.1f}% ({np.sum(high_quality_mask)}/{len(x)})")
    print(f"🎯 超润滑候选材料: {len(superlubricity_info)}个")
    if superlubricity_info:
        print("🔬 超润滑候选材料列表:")
        for item in superlubricity_info:
            print(f"   ★ {item['Material']} (R²={item['R²']:.3f}, 描述符={item['Descriptor']:.4f})")
    
    # 输出自定义材料信息
    if custom_materials_info_list:
        print(f"🔍 自定义材料标记: {len(custom_materials_info_list)}个")
        print("📝 自定义材料列表:")
        for item in custom_materials_info_list:
            print(f"   ♦ {item['Material']} (基于: {item['Base_Name']}, R²={item['R²']:.3f}, 描述符={item['Descriptor']:.4f})")
    """    
    return fig
    
def plot_superlubrictiy_vs_friction(df, save_path, file_name):
    """
    绘制超润滑与摩擦系数的关系散点图，并有y=x直线作为参考线
    
    参数:
        df: 数据集，包含列 ['info','r2_test','equilibrium_dz','equilibrium_energy','equilibrium_barrier','offset_dz','offset_energy','offset_barrier','max_min_distance','delta_energy','delta_N','friction_coefficient','super_lubricity_descriptor']
            - info: 材料名称
            - r2_test: 测试集R²
            - equilibrium_dz: 平衡态z偏移
            - equilibrium_energy: 平衡态能量
            - equilibrium_barrier: 平衡态势垒
            - offset_dz: 偏移态z偏移
            - offset_energy: 偏移态能量
            - offset_barrier: 偏移态势垒
            - max_min_distance: 最大最小距离
            - delta_energy: 能量差
            - delta_N: 原子数差
            - friction_coefficient: 摩擦系数（x轴）
            - super_lubricity_descriptor: 超润滑描述符（y轴）
        save_path: 保存路径
        file_name: 保存文件名
    
    返回:
        fig: 图像对象
    """
    font_family = set_font()
    # 设置Nature风格的绘图参数
    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 10,
        'axes.linewidth': 1.2,
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        'axes.edgecolor': '#333333',
        'text.color': '#333333',
        'axes.labelcolor': '#333333',
        'xtick.color': '#333333',
        'ytick.color': '#333333'
    })
    
    # 定义优雅的配色方案
    colors = {
        'scatter_high': '#1f77b4',  # 蓝色 - 高质量预测点
        'scatter_medium': '#ff7f0e', # 橙色 - 中等质量预测点
        'scatter_low': '#d62728',    # 红色 - 低质量预测点
        'reference': '#2ecc71',      # 绿色 - 参考线
        'text': '#2c3e50',          # 深蓝灰色 - 文本
        'annotation': '#7f8c8d'      # 浅灰色 - 注释
    }
        
    # 创建图像对象，设置黄金比例尺寸
    fig = plt.figure(figsize=(10, 6.18), dpi=300, facecolor='white')
    ax = fig.add_subplot(111)
    
    # 数据预处理
    valid_mask = ~(df['friction_coefficient'].isna() | df['super_lubricity_descriptor'].isna() | df['r2_test'].isna())
    df_valid = df[valid_mask].copy()
    
    # 提取数据
    x = df_valid['friction_coefficient'].values
    y = df_valid['super_lubricity_descriptor'].values
    r2 = df_valid['r2_test'].values
    labels = df_valid['info'].values
    
    # 根据R²值分类数据点
    high_quality = r2 >= 0.9
    medium_quality = (r2 >= 0.7) & (r2 < 0.9)
    low_quality = r2 < 0.7
    
    # 设置散点大小
    sizes = {
        'high': 100,
        'medium': 80,
        'low': 60
    }
    
    # 绘制散点
    scatter_high = ax.scatter(x[high_quality], y[high_quality], 
                            s=sizes['high'], c=colors['scatter_high'], 
                            alpha=0.7, label=f'High Quality (R² ≥ 0.9)')
    
    scatter_medium = ax.scatter(x[medium_quality], y[medium_quality], 
                              s=sizes['medium'], c=colors['scatter_medium'], 
                              alpha=0.7, label=f'Medium Quality (0.7 ≤ R² < 0.9)')
    
    scatter_low = ax.scatter(x[low_quality], y[low_quality], 
                           s=sizes['low'], c=colors['scatter_low'], 
                           alpha=0.7, label=f'Low Quality (R² < 0.7)')
    
    # 添加参考线：如果数据点足够多，则进行一次拟合；否则不绘制参考线
    MIN_POINTS_FOR_FIT = 5  # 定义进行拟合的最小数据点数阈值
    if len(x) >= MIN_POINTS_FOR_FIT:
        # 执行拟合
        if len(x) > 1: # np.polyfit 需要至少两个点
            # 使用二次多项式拟合
            coeffs = np.polyfit(x, y, 2)
            
            # 创建拟合线的x值范围 (使用实际数据的最小和最大x值)
            fit_x_values = np.linspace(np.min(x), np.max(x), 100)
            # 计算拟合曲线的y值
            fit_y_values = coeffs[0] * fit_x_values**2 + coeffs[1] * fit_x_values + coeffs[2]
            
            ax.plot(fit_x_values, fit_y_values, '--', color=colors['reference'], alpha=0.8, 
                    label='趋势线 (Quadratic Fit)', zorder=1, linewidth=2)
        elif len(x) > 0: # 如果只有一个点，则无法拟合，可以考虑不画线或标记特殊情况
             print(f"ℹ️ 只有一个数据点 ({len(x)}个)，无法进行拟合。")
        else: # len(x) == 0
             print(f"ℹ️ 没有有效数据点 ({len(x)}个)，无法进行拟合。")
    else:
        print(f"ℹ️ 数据点不足 ({len(x)}个)，未绘制趋势线。阈值: {MIN_POINTS_FOR_FIT}个。")
    
    # 设置坐标轴标签和标题
    ax.set_xlabel('Friction Coefficient', fontsize=14, color=colors['text'])
    ax.set_ylabel('Superlubric Descriptor', fontsize=14, color=colors['text'])
    ax.set_title('Correlation between Friction Coefficient\nand Superlubric Descriptor', 
                 fontsize=16, color=colors['text'], pad=20)
    
    # 添加图例
    ax.legend(loc='upper left', frameon=True, fancybox=True, framealpha=0.9,
             edgecolor='none', fontsize=10)
    
    # 添加网格线
    ax.grid(True, linestyle='--', alpha=0.3, color=colors['annotation'])
    # 设置x y范围为0～4，0～20，并设置刻度为0.5
    ax.set_xlim(0, 4)   
    ax.set_ylim(0, 20)
    ax.set_xticks(np.arange(0, 4.5, 0.5)) # 设置x轴刻度为0.5
    ax.set_yticks(np.arange(0, 20.5, 1)) # 设置y轴刻度为1
    # 优化布局
    plt.tight_layout(pad=1.5)  # 增加边距以避免中文字符被截断
    
    # 保存图像
    plt.savefig(os.path.join(save_path, file_name), 
                dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close(fig)
    """
    # 打印统计信息
    print(f"\n✨ 图像生成完成: {file_name}")
    print(f"📊 数据点总数: {len(df_valid)}")
    print(f"🎯 高质量预测 (R² ≥ 0.9): {np.sum(high_quality)}个")
    print(f"📈 中等质量预测 (0.7 ≤ R² < 0.9): {np.sum(medium_quality)}个")
    print(f"📉 低质量预测 (R² < 0.7): {np.sum(low_quality)}个\n")
    """    
    return fig


def print_data_info_of_fine_tune(train_dataset,test_dataset,val_dataset,fine_tune_size,hidden_dim,num_layers,num_epochs,graph_type,feature_dim,edge_dim,dropout_rate,learning_rate):
    print("📊 ====== 模型训练配置信息 ====== 📊")
    print("🔢 训练集大小: ", len(train_dataset))
    print("🧪 测试集大小: ", len(test_dataset)) 
    print("🧪 预测集大小: ", len(val_dataset))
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

def data_loader(train_dataset: torch.utils.data.Dataset, test_dataset: torch.utils.data.Dataset,val_dataset: torch.utils.data.Dataset, batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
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
    if val_dataset:
        train_batch_size = min(batch_size, len(train_dataset))
        test_batch_size = min(batch_size, len(test_dataset))
        val_batch_size = min(batch_size, len(val_dataset))
    else:
        train_batch_size = min(batch_size, len(train_dataset))
        test_batch_size = min(batch_size, len(test_dataset))
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, drop_last=False)
    # 创建测试数据加载器
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False, drop_last=False)
    if val_dataset:
        val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, drop_last=False)
        return train_loader, test_loader, val_loader
    else:
        return train_loader, test_loader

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
        "plot_update_epoch": 5,         # 绘图更新频率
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
        
        # 添加梯度裁剪防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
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
    import uuid
    import datetime
    import platform
    # 检查是否用cuda
    # 检查是否为苹果设备，如果是则使用CPU
    if platform.system() == 'Darwin':
        device = torch.device('cpu')
        print("检测到苹果设备，使用CPU进行计算")
    else:
        device = check_device()
    print(f"✅ 当前使用的计算设备: {device}")
    # 随机种子
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # 设置唯一运行ID，确保文件不会冲突
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{str(uuid.uuid4())[:8]}"
    
    # 检查是否有现有的运行ID目录，提供续接计算选项
    pred_base_path = os.path.join('result', 'pred')
    existing_run_ids = []
    resume_calculation = False
    completed_materials = set()
    
    if os.path.exists(pred_base_path):
        existing_run_ids = [f for f in os.listdir(pred_base_path) if os.path.isdir(os.path.join(pred_base_path, f))]
        existing_run_ids.sort(reverse=True)  # 按时间倒序排列，最新的在前
    
    if existing_run_ids:
        if os.name == 'nt' or platform.system() == 'Darwin':
            # Windows和macOS：显示所有运行ID供用户选择
            print("✅ 发现现有的预测运行ID目录:")
            for i, existing_id in enumerate(existing_run_ids[:10], 1):  # 只显示最近10个
                print(f"{i}. {existing_id}")
            
            choice = input("是否要续接之前的计算？(输入序号续接，直接回车开始新计算):")
            if choice.strip():
                try:
                    idx = int(choice) - 1
                    if 0 <= idx < len(existing_run_ids):
                        run_id = existing_run_ids[idx]
                        resume_calculation = True
                        print(f"✅ 选择续接运行ID: {run_id}")
                        
                        # 读取已完成的材料列表
                        equilibrium_barrier_path = os.path.join(pred_base_path, run_id, 'global_plot','equilibrium_info.csv')
                        if os.path.exists(equilibrium_barrier_path):
                            completed_df = pd.read_csv(equilibrium_barrier_path)
                            completed_materials = set(completed_df['info'].tolist())
                            print(f"✅ 发现已完成的材料: {completed_materials}")
                        else:
                            print("⚠️ 未找到equilibrium_barrier.csv文件，将重新计算所有材料")
                    else:
                        print("⚠️ 无效输入，开始新计算")
                except (ValueError, IndexError):
                    print("⚠️ 无效输入，开始新计算")
        else:
            # Linux：询问是否续接最新的运行ID
            latest_run_id = existing_run_ids[0]
            print(f"✅ 发现现有的预测运行ID目录，最新的是: {latest_run_id}")
            
            choice = input("是否要续接最新的计算？(y/N):")
            if choice.lower() in ['y', 'yes']:
                run_id = latest_run_id
                resume_calculation = True
                print(f"✅ 续接运行ID: {run_id}")
                
                # 读取已完成的材料列表
                equilibrium_barrier_path = os.path.join(pred_base_path, run_id, 'global_plot','equilibrium_info.csv')
                if os.path.exists(equilibrium_barrier_path):
                    completed_df = pd.read_csv(equilibrium_barrier_path)
                    completed_materials = set(completed_df['info'].tolist())
                    print(f"✅ 发现已完成的材料: {completed_materials}")
                else:
                    print("⚠️ 未找到equilibrium_barrier.csv文件，将重新计算所有材料")
            else:
                print("🚀 开始新计算")
    
    base_path = os.path.join('result', 'pred', run_id)
    # 设置数据路径
    #fine_tune_data_file = os.path.join("data","pred_train_data_sample_0.5_2_5_0.1_100.pt")
    fine_tune_data_file = os.path.join("result","valid","val_grid_0.5_2_5_0.1.pt")
    load_pred_data_path = os.path.join("data","pred_data")
    print(f"✅ 使用微调数据集: {fine_tune_data_file}")


    #获取训练模型（最新ID）
    train_base_path = os.path.join('result', 'training')
    # 获取train_base_path下的所有文件夹
    train_run_ids = [f for f in os.listdir(train_base_path) if os.path.isdir(os.path.join(train_base_path, f))]
    # windows时让用户自行选择，如果回车表示最新一个，linux时直接使用最新一个
    if os.name == 'nt' or platform.system() == 'Darwin':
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

    # 创建各类图片保存的子文件夹
    loss_dir = os.path.join(base_path, 'loss')
    eps_dir = os.path.join(base_path, 'eps')
    Ez_dir = os.path.join(base_path, 'Ez')
    barrierz_dir = os.path.join(base_path, 'barrierz')
    model_dir = os.path.join(base_path, 'model')
    results_dir = os.path.join(base_path, 'results')    
    global_plot_dir = os.path.join(base_path, 'global_plot')

    # 创建子文件夹
    if not resume_calculation:
        # 如果是新计算，创建所有目录
        for dir_path in [base_path, loss_dir, eps_dir, Ez_dir, barrierz_dir, model_dir, results_dir, global_plot_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
        print(f"🚀 创建新的运行ID: {run_id}")
    else:
        # 如果是续接计算，确保必要的目录存在
        for dir_path in [loss_dir, eps_dir, Ez_dir, barrierz_dir, model_dir, results_dir, global_plot_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
        print(f"🚀 续接运行ID: {run_id}")

    # 创建带有运行ID的文件和目录名称
    if not os.path.exists(base_path):
        os.makedirs(base_path)
    print(f"🚀 加载训练模型ID: {train_run_id}")
    print(f"🚀 当前迁移学习运行ID: {run_id}")
    # 查找并加载预训练模型
    pretrained_model_path =os.path.join('result', 'training',train_run_id, 'model')    
    model_param_path = find_pretrained_model(pretrained_model_path)        
    # 提取需要的参数
    # 关键参数: 微调数据集大小
    fine_tune_size = params.get('fine_tune_size', 100)  # 默认值为100
    # 是否冻结前几层
    freeze_layers = params.get('freeze_layers', False)  # 默认值为False
    # 模型参数
    hidden_dim = params['hidden_dim'] # 隐藏层维度
    num_layers = len(hidden_dim) + 2 # 层数
    graph_type = params['graph_type'] # 图类型
    dropout_rate = params['dropout_rate']        # 丢弃率
    learning_rate = params['learning_rate']*0.06      # 学习率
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
    learning_rate_min = params['learning_rate_min']*0.000 # 最小学习率
    learning_update_epoch = params['learning_update_epoch']*20 # 学习率更新轮数
    plot_update_epoch = params['plot_update_epoch'] # 绘图更新轮数
    do_eps = params['do_eps'] # 是否绘制EPS图
    #do_eps = False
    do_barrierz = params['do_barrierz'] # 是否绘制势垒图
    do_Ez = params['do_Ez'] # 是否绘制E-Z图
    # 特征归一化
    param_file_path = os.path.join("normalize_param.txt")
    num_epochs = 500
    dz_offset = 0.6 # 层间距偏移量
    train_ratio = 0.5 # 训练集比例
    early_stopping_patience = 50 # 早停轮数
    n_runs = 5 # 多次训练的运行次数，默认5次
    # 读取微调的数据
    fine_tune_dataset_original = load_data(fine_tune_data_file, device)
    feature_dim, edge_dim = get_dim(fine_tune_dataset_original)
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

    # 获取微调数据集的info
    info_select = list(set([item.info for item in fine_tune_dataset_original]))
    # 排序
    info_select.sort()
    failed_info = []
    df_equilibrium_barrier = pd.DataFrame(columns=['info','r2_test','equilibrium_dz','equilibrium_energy','equilibrium_barrier','offset_dz','offset_energy','offset_barrier','max_min_distance','delta_energy','delta_N','friction_coefficient','super_lubricity_descriptor'])
    # 如果是续接计算，读取现有的equilibrium_barrier.csv文件
    if resume_calculation:
        equilibrium_barrier_path = os.path.join(global_plot_dir, 'equilibrium_info.csv')
        if os.path.exists(equilibrium_barrier_path):
            df_equilibrium_barrier = pd.read_csv(equilibrium_barrier_path)
            print(f"✅ 读取现有的equilibrium_barrier数据，共{len(df_equilibrium_barrier)}条记录")

    # 自定义材料顺序
    # custom_info_select = ['C_AA_0','BN_AA_0','BN_AA_180','MoS2_AA_0','MoS2_AA_180']
    custom_info_select = ['MoS2_AA_0','MoS2_AA_180']
    # 0.15，0.27，0.22
    #倒叙
    custom_info_select.reverse()
    #将info_select中，custom_info_select中的材料放到最前面
    for info in custom_info_select:
        if info in info_select:
            info_select.remove(info)
            info_select.insert(0, info)

    #删除了custom_info_select中的材料以外的材料
    info_select = [info for info in info_select if info in custom_info_select]
    print(f"✅ 删除除了custom_info_select中的材料以外的材料，剩余材料: {info_select}")

    # 如果info是一个列表，也就是多个材料，则需要for循环进行一个一个材料的微调
    for info in tqdm(info_select, desc="处理材料"):
        # 检查是否为续接计算且该材料已完成
        if resume_calculation and info in completed_materials:
            print(f"⏭️ 材料 {info} 已完成计算，跳过")
            continue
            
        # 筛选该材料进行微调
        fine_tune_dataset_selected = [item for item in fine_tune_dataset_original if item.info == info]

        # 获取预测数据集
        try:
            pred_dataset_original = load_data(os.path.join(load_pred_data_path, f'{info}.pt'), device)
            feature_dim, edge_dim = get_dim(pred_dataset_original)
        except Exception as e:
            print(f"❌ 无法加载预测数据集: {info}.pt, 错误: {e}")
            failed_info.append({'info': info, 'error': str(e)})
            continue

        #定义微调数量
        fine_tune_size = 20
        #只选择fine_tune_size个数据（随机）】
        # 防止 fine_tune_size 大于总数
        if fine_tune_size > len(fine_tune_dataset_selected):
            sampled_dataset = fine_tune_dataset_selected[:]  # 全部取
            print("❌ 由于微调数据集大小不足，全部取")
        else:
            sampled_dataset = random.sample(fine_tune_dataset_selected, fine_tune_size)
        fine_tune_dataset_selected = sampled_dataset
        # 计算数据集大小
        data_size = len(fine_tune_dataset_selected)
        # 如果数据量小于微调所需的80%，则跳过
        # 记录日志，无论数据集大小是否充足
        with open(os.path.join(base_path, 'log.txt'), 'a') as f:
            if data_size < fine_tune_size * 0.8:
                f.write(f"{info}: 数据量 {data_size}，微调所需 {fine_tune_size}，不足微调所需的80%\n")
                print(f"⚠️ {info} 数据集大小不足: {data_size}<{fine_tune_size * 0.8}，无法进行微调")
                failed_info.append({'info': info, 'data_size': data_size})
                continue
            else:
                f.write(f"{info}: 数据量 {data_size}，微调所需 {fine_tune_size}，数据充足，开始{n_runs}次独立训练\n")

        # ========== 多次训练提高鲁棒性 ==========
        print(f"🔄 开始对材料 {info} 进行 {n_runs} 次独立训练以提高鲁棒性")
        
        # 存储所有运行的结果
        all_run_predictions = []  # 存储每次运行的预测结果
        all_run_models = []       # 存储每次运行的最佳模型
        all_run_metrics = []      # 存储每次运行的评估指标
        all_train_losses = []     # 存储每次运行的训练损失
        all_test_losses = []      # 存储每次运行的测试损失
        
        # 归一化pred_dataset_original和fine_tune_dataset_selected一次(所有运行共享)
        val_dataset = pred_dataset_original
        if os.path.exists(param_file_path):
            normalize(train_dataset=val_dataset, test_dataset=None, device=device, param_file_path=param_file_path)
            normalize(train_dataset=fine_tune_dataset_selected, test_dataset=None, device=device, param_file_path=param_file_path)
        else:
            normalize(train_dataset=val_dataset, test_dataset=None, device=device)
            normalize(train_dataset=fine_tune_dataset_selected, test_dataset=None, device=device)
        
        for run_idx in range(n_runs):
            print(f"\n🎯 开始第 {run_idx + 1}/{n_runs} 次训练...")
            
            # 读取模型（每次运行重新初始化） - 使用map_location确保跨设备兼容性
            model.load_state_dict(torch.load(model_param_path, map_location=device))
            
            # 将模型设置为训练模式，启用 dropout 和 batch normalization 等训练时的特性
            model.train()

            
            # 每次运行使用不同的随机种子进行数据分割
            torch.manual_seed(run_idx)  # 确保可重现性但每次运行不同
            train_size = int(len(fine_tune_dataset_selected) * train_ratio)
            test_size = len(fine_tune_dataset_selected) - train_size
            train_dataset, test_dataset = torch.utils.data.random_split(
                fine_tune_dataset_selected, [train_size, test_size]
            )
            
            # 创建 DataLoader
            train_loader, test_loader, val_loader = data_loader(train_dataset, test_dataset, val_dataset, batch_size)
            
            # 损失函数和优化器
            criterion = nn.MSELoss().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=learning_rate_decay,
                patience=learning_update_epoch,
                min_lr=learning_rate_min
            )
            
            # 训练变量
            train_losses = []
            test_losses = []
            early_stopping_counter = 0
            best_test_loss = float('inf')
            
            # 计时
            start_time = time.time()
            
            # 训练循环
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
                
                # 更新学习率调度器
                scheduler.step(avg_test_loss)
                current_lr = optimizer.param_groups[0]['lr']
                
                # 打印结果（只显示关键信息）
                if epoch % 50 == 0 or epoch == num_epochs - 1:  # 每20轮打印一次
                    end_time = time.time()
                    print(f'  📊 运行{run_idx+1} - Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.6f}, Test Loss: {avg_test_loss:.6f}')
                    print(f'  📈 R²: 训练集: {r2_train:.4f}, 测试集: {r2_test:.4f}, 学习率: {current_lr:.6f}')
                
                # 早停检查
                if avg_test_loss < best_test_loss:
                    best_test_loss = avg_test_loss
                    early_stopping_counter = 0
                    # 保存最佳模型状态字典
                    best_model_state = model.state_dict().copy()
                else:
                    early_stopping_counter += 1
                    if early_stopping_counter >= early_stopping_patience:
                        print(f"  ⚠️ 运行{run_idx+1} 早停触发! {early_stopping_patience} 轮没有改善，共训练{epoch+1}轮")
                        break
            
            # 保存当前运行的结果
            all_train_losses.append(train_losses)
            all_test_losses.append(test_losses)
            all_run_models.append(best_model_state)
            
            # 使用最佳模型进行预测
            model.load_state_dict(best_model_state)
            model.eval()
            run_predictions = []
            
            with torch.no_grad():
                for batch in val_loader:
                    predict = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).squeeze()
                    for i in range(len(predict)):
                        predicted_value = predict[i].item()
                        info_val = batch.info[i]
                        dx = batch.dx[i].item()
                        dy = batch.dy[i].item()
                        dz = batch.dz[i].item()
                        run_predictions.append([info_val, dx, dy, dz, predicted_value])
            
            all_run_predictions.append(run_predictions)
            all_run_metrics.append({
                'r2_train': r2_train,
                'mae_train': mae_train,
                'rmse_train': rmse_train,
                'r2_test': r2_test,
                'mae_test': mae_test,
                'rmse_test': rmse_test,
                'normalized_error_rate_train': normalized_error_rate_train,
                'normalized_error_rate_test': normalized_error_rate_test,
                'best_test_loss': best_test_loss
            })
            
            print(f"  ✅ 运行{run_idx+1}完成! 最佳测试损失: {best_test_loss:.6f}")
        
        # ========== 计算多次运行的平均结果 ==========
        print(f"\n📊 计算 {n_runs} 次运行的平均结果...")
        
        # 计算平均指标
        avg_metrics = {}
        for key in all_run_metrics[0].keys():
            avg_metrics[key] = np.mean([metrics[key] for metrics in all_run_metrics])
            std_metrics = np.std([metrics[key] for metrics in all_run_metrics])
            print(f"  {key}: {avg_metrics[key]:.6f} ± {std_metrics:.6f}")
        
        # 计算平均预测结果
        # 首先将所有预测结果转换为DataFrame
        all_dfs = []
        for run_predictions in all_run_predictions:
            df_run = pd.DataFrame(run_predictions, columns=['info', 'dx', 'dy', 'dz', 'predict'])
            all_dfs.append(df_run)
        
        # 合并所有预测结果并计算平均值
        combined_df = pd.concat(all_dfs, ignore_index=True)
        # 按照 info, dx, dy, dz 分组计算平均预测值和标准差
        avg_predictions = combined_df.groupby(['info', 'dx', 'dy', 'dz']).agg({
            'predict': ['mean', 'std']
        }).reset_index()
        
        # 重命名列
        avg_predictions.columns = ['info', 'dx', 'dy', 'dz', 'predict_mean', 'predict_std']
        avg_predictions['predict'] = avg_predictions['predict_mean']  # 主要预测值
        
        # 选择最终使用的训练损失和测试损失（使用最佳运行的损失还是平均损失）
        choose_loss = 'best' #or 'best'
        # best
        best_run_idx = np.argmin([metrics['best_test_loss'] for metrics in all_run_metrics])
        if choose_loss == 'best':
            train_losses = all_train_losses[best_run_idx]
            test_losses = all_test_losses[best_run_idx]
        # avg
        elif choose_loss == 'avg':
            # 计算每个epoch的平均训练和测试损失
            train_losses = np.mean([losses for losses in all_train_losses], axis=0).tolist()
            test_losses = np.mean([losses for losses in all_test_losses], axis=0).tolist()
            # 计算标准差
            #train_losses_std = np.std([losses for losses in all_train_losses], axis=0)
            #test_losses_std = np.std([losses for losses in all_test_losses], axis=0)
            #print(f"训练损失标准差: {np.mean(train_losses_std):.6f}")
            #print(f"测试损失标准差: {np.mean(test_losses_std):.6f}")
            
        # 使用平均指标作为最终指标
        r2_train = avg_metrics['r2_train']
        mae_train = avg_metrics['mae_train']
        rmse_train = avg_metrics['rmse_train']
        r2_test = avg_metrics['r2_test']
        mae_test = avg_metrics['mae_test']
        rmse_test = avg_metrics['rmse_test']
        normalized_error_rate_train = avg_metrics['normalized_error_rate_train']
        normalized_error_rate_test = avg_metrics['normalized_error_rate_test']
        
        # 保存最佳模型
        best_model_path = os.path.join(base_path, 'model', f'best_model_{info}.pt')
        torch.save(all_run_models[best_run_idx], best_model_path)
        
        # 保存ensemble model
        #ensemble_dir = os.path.join(base_path, 'model', f'ensemble_{info}')
        #os.makedirs(ensemble_dir, exist_ok=True)
        #for i, model_state in enumerate(all_run_models):
        #   torch.save(model_state, os.path.join(ensemble_dir, f'model_run_{i}.pt'))
        
        print(f"✅ 材料 {info} 的 {n_runs} 次训练完成!")
        print(f"📈 平均测试R²: {r2_test:.4f}, 平均测试MAE: {mae_test:.4f}")
        print("----------------------------------")
        
        # ========== 绘图和结果保存 ==========
        # 使用最后一个epoch作为epoch参数
        final_epoch = len(train_losses) - 1
        
        # 绘制训练过程图（使用最佳运行的损失）
        file_name = f'loss_{info}.png'
        plot_loss_subplot(train_losses, test_losses, graph_type, final_epoch, save_path=loss_dir, file_name=file_name)
        file_name = f'loss_merge_{info}.png'
        plot_loss_predict_merge(train_losses, test_losses, graph_type, final_epoch, save_path=loss_dir, file_name=file_name)
        
        # 使用平均预测结果绘制预测图（这里需要重新获取训练数据的平均预测）
        # 为了简化，我们使用最佳运行的train_output和train_target
        best_model = all_run_models[best_run_idx]
        model.load_state_dict(best_model)
        model.eval()
        
        # 重新获取最佳模型在训练集和测试集上的预测
        with torch.no_grad():
            train_loader, test_loader, _ = data_loader(train_dataset, test_dataset, val_dataset, batch_size)
            
            # 训练集预测
            train_output_list, train_target_list = [], []
            for batch in train_loader:
                predict = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).squeeze()
                # 检查predict是否为0维张量
                if predict.ndim == 0:
                    predict = predict.unsqueeze(0)
                train_output_list.extend(predict.cpu().numpy())
                # 检查batch.y是否为0维张量
                y = batch.y.squeeze()
                if y.ndim == 0:
                    y = y.unsqueeze(0)
                train_target_list.extend(y.cpu().numpy())
            
            # 测试集预测
            test_output_list, test_target_list = [], []
            for batch in test_loader:
                predict = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).squeeze()
                # 检查predict是否为0维张量
                if predict.ndim == 0:
                    predict = predict.unsqueeze(0)
                test_output_list.extend(predict.cpu().numpy())
                # 检查batch.y是否为0维张量
                y = batch.y.squeeze()
                if y.ndim == 0:
                    y = y.unsqueeze(0)
                test_target_list.extend(y.cpu().numpy())
        train_output = np.array(train_output_list)
        train_target = np.array(train_target_list)
        test_output = np.array(test_output_list)
        test_target = np.array(test_target_list)
        
        file_name = f'predict_{info}.png'
        plot_predict_subplot(train_target, train_output, test_target, test_output, graph_type, 
                           final_epoch, r2_train, mae_train, r2_test, mae_test, save_path=loss_dir, file_name=file_name)
        
        file_name = f'predict_merge_{info}.png'
        plot_predict_merge(train_target, train_output, test_target, test_output, graph_type, 
                          r2_train, mae_train, r2_test, mae_test, save_path=loss_dir, file_name=file_name)
        
        # 保存平均预测结果到CSV
        results_path = os.path.join(base_path, 'results', f'results_{info}_ensemble.csv')
        avg_predictions[['info', 'dx', 'dy', 'dz', 'predict']].to_csv(results_path, index=False)
        
        # 同时保存包含标准差的详细结果
        detailed_results_path = os.path.join(base_path, 'results', f'results_{info}_detailed.csv')
        avg_predictions.to_csv(detailed_results_path, index=False)
        
        # 读取平均结果用于后续分析
        df = avg_predictions[['info', 'dx', 'dy', 'dz', 'predict']].copy()

        # 作E-Z图 - 使用平均预测结果
        if do_Ez:
            for info_val in df['info'].unique():
                file_name = f'E_dz_{info_val}.png'
                try:
                    dz_array_Ez, pred_Ez_array, equilibrium_dz, equilibrium_energy, delta_N, delta_E = plot_Ez(
                        df, info=info_val, epoch=final_epoch,
                        save_path=Ez_dir,
                        file_name=file_name,
                        dz_offset=dz_offset,
                    )
                    print(f"✅ 材料 {info_val} 的E-Z图绘制完成")
                except Exception as e:
                    print(f"⚠️ 材料 {info_val} 的E-Z图绘制失败: {str(e)}")
            print(f'✅ E-Z: ensemble结果绘制完成!')

        # 作势能面图 - 使用平均预测结果
        if do_barrierz:
            for info_val in df['info'].unique():
                file_name = f'barrier_z_{info_val}.png'
                try:
                    barrier_info, dz_array_barrierz, pred_barrier_array, equilibrium_barrier, offset_barrier, equilibrium_energy, offset_energy, delta_energy = plot_barrierz(
                        df, equilibrium_dz=equilibrium_dz, info=info_val, epoch=final_epoch,
                        save_path=barrierz_dir,
                        file_name=file_name,
                        dz_offset=dz_offset,
                    )
                    print(f"✅ 材料 {info_val} 的势垒图绘制完成")
                except Exception as e:
                    print(f"⚠️ 材料 {info_val} 的势垒图绘制失败: {str(e)}")
            print(f'✅ 势垒: ensemble结果绘制完成!')

        # 作EPS图 - 使用平均预测结果，绘制所有层间距
        if do_eps:
            for info_val in df['info'].unique():
                file_name = f'eps_{info_val}.png'
                try:
                    eps_barrier_dict, max_min_distance = plot_eps(
                        df, info=info_val, epoch=final_epoch,
                        save_path=eps_dir,
                        file_name=file_name,
                        all_dz=True,
                        save_data=True,
                        equilibrium_dz=equilibrium_dz
                    )
                    print(f"✅ 材料 {info_val} 的EPS图（所有dz）绘制完成")
                except Exception as e:
                    print(f"⚠️ 材料 {info_val} EPS图绘制失败: {str(e)}")
            print(f'✅ EPS: ensemble结果绘制完成!')
                    


        
        #计算法向力（方法一）
        delta_N=delta_E/dz_offset
        #计算法向力（方法二）0.5
        #delta_N=delta_energy/dz_offset
        # 计算摩擦系数（使用offset_barrier，偏大）
        friction_coefficient = ((offset_barrier)/max_min_distance)/delta_N

        # 计算超润滑材料描述符(平衡势垒/平衡能量)
        super_lubricity_descriptor = equilibrium_barrier/abs(equilibrium_energy)
        #获取如下数据作图： info,r2_test,equilibrium_dz,predict_barrier
        # 确保按照列的顺序排列
        df_new_row = pd.DataFrame({
            'info': [info],
            'r2_test': [r2_test],
            'equilibrium_dz': [equilibrium_dz],
            'equilibrium_energy': [equilibrium_energy],
            'equilibrium_barrier': [equilibrium_barrier],
            'offset_dz': [equilibrium_dz-dz_offset],
            'offset_energy': [offset_energy],
            'offset_barrier': [offset_barrier],
            'max_min_distance': [max_min_distance],
            'delta_energy': [delta_E],
            'delta_N': [delta_N],
            'friction_coefficient': [friction_coefficient],
            'super_lubricity_descriptor': [super_lubricity_descriptor]
        })
        # 使用列表确保列的顺序与原始 DataFrame 一致
        cols = ['info', 'r2_test', 'equilibrium_dz', 'equilibrium_energy', 'equilibrium_barrier', 'offset_dz', 'offset_energy', 'offset_barrier', 'max_min_distance', 'delta_energy', 'delta_N', 'friction_coefficient', 'super_lubricity_descriptor']
        df_new_row = df_new_row[cols]
        df_equilibrium_barrier = pd.concat([df_equilibrium_barrier, df_new_row], ignore_index=True)
        df_equilibrium_barrier.to_csv(os.path.join(global_plot_dir, 'equilibrium_info.csv'), index=False)
        print(f"✅ 材料 {info} 的摩擦系数计算完成: {friction_coefficient:.2f}")
        # 作图 - 生成超润滑与摩擦系数的关系散点图
        plot_superlubrictiy_vs_friction(df_equilibrium_barrier, save_path=global_plot_dir, file_name=f'superlubricity_vs_friction.png')
        # 作图 - 生成线性和对数两个版本的超润滑材料描述符散点图
        plot_superlubricity_descriptor(df_equilibrium_barrier, save_path=global_plot_dir, file_name=f'superlubricity_descriptor.png', custom_info_select=custom_info_select, log=False)
        plot_superlubricity_descriptor(df_equilibrium_barrier, save_path=global_plot_dir, file_name=f'superlubricity_descriptor_log.png', custom_info_select=custom_info_select, log=True)
        # 作图 - 生成线性和对数两个版本的势垒散点图
        plot_equilibrium_barrier_scatter(df_equilibrium_barrier, save_path=global_plot_dir, file_name=f'equilibrium_barrier.png', log=False)
        plot_equilibrium_barrier_scatter(df_equilibrium_barrier, save_path=global_plot_dir, file_name=f'equilibrium_barrier_log.png', log=True)
        # 作图 - 生成摩擦系数散点图
        try:    
            plot_friction_coefficient(df_equilibrium_barrier, save_path=global_plot_dir, file_name=f'friction_coefficient.png', scale_mode='log',custom_info_select=custom_info_select)
        except:
            print(f"⚠️ 材料 {info} 的摩擦系数,通过对数图绘制失败")

        try:
            plot_friction_coefficient(df_equilibrium_barrier, save_path=global_plot_dir, file_name=f'friction_coefficient.png', scale_mode='linear',custom_info_select=custom_info_select)
        except:
            print(f"⚠️ 材料 {info} 的摩擦系数,通过线性图绘制失败")


        # 保存最终模型 - 保存到原路径
        model_final_path = os.path.join(base_path, 'model', f'model_final_{info}.pt')
        torch.save(model.state_dict(), model_final_path)
        print("💾 迁移学习模型保存完成!")
        print("----------------------------------")

        #保存数据，方便后期修图
        save_data_path=os.path.join(base_path, 'loss')
        #csv：第一列是info，第二列是epoch，第三列是train_loss，第四列是test_loss
        columns = ['info','epoch', 'train_loss', 'test_loss']
        data = [[info, epoch+1, train_loss, test_loss] for epoch, train_loss, test_loss in zip(range(num_epochs), train_losses, test_losses)]
        df = pd.DataFrame(data, columns=columns)
        df.to_csv(os.path.join(save_data_path, f'loss_{info}.csv'), index=False)

        #Barrierz数据
        save_data_path=os.path.join(base_path, 'barrierz')
        #csv：第一列是info，第二列是dz，第三列是Barrierz_GNN
        columns = ['info','dz','Barrierz_GNN']
        try:
            data = [[info, dz, pred_barrier_array] for dz, pred_barrier_array in zip(dz_array_barrierz, pred_barrier_array)]
            df = pd.DataFrame(data, columns=columns)
            df.to_csv(os.path.join(save_data_path, f'barrierz_{info}.csv'), index=False)
            print(f"✅ 材料 {info} 的势垒数据保存完成")
        except Exception as e:
            print(f"⚠️ 材料 {info} 的势垒数据保存失败: {str(e)}")

        #Ez数据
        save_data_path=os.path.join(base_path, 'Ez')
        #csv：第一列是info，第二列是dz，第三列是Ez_GNN
        columns = ['info','dz','Ez_GNN']
        try:
            data = [[info, dz, pred_Ez_array] for dz, pred_Ez_array in zip(dz_array_Ez, pred_Ez_array)]
            df = pd.DataFrame(data, columns=columns)
            df.to_csv(os.path.join(save_data_path, f'Ez_{info}.csv'), index=False)
            print(f"✅ 材料 {info} 的E-Z数据保存完成")
        except Exception as e:
            print(f"⚠️ 材料 {info} 的E-Z数据保存失败: {str(e)}")
        
    #结束
    print("----------------------------------") 
    print("🎯 迁移学习完成!")
    if resume_calculation:
        print(f"📋 续接计算模式 - 运行ID: {run_id}")
        if completed_materials:
            print(f"⏭️ 跳过了 {len(completed_materials)} 个已完成的材料: {list(completed_materials)}")
    else:
        print(f"🆕 新建计算 - 运行ID: {run_id}")
    print("----------------------------------")
    if failed_info:
        print(f"⚠️ 以下材料迁移学习失败:")
        for item in failed_info:
            if 'error' in item:
                print(f"❗ {item['info']}: {item['error']}")
            else:
                print(f"❗ {item['info']} 数据集大小不足: {item.get('data_size', '未知')}<{fine_tune_size * 0.8}，无法进行微调")
    else:
        print("🎉 所有材料迁移学习成功!")

    # 保存运行总结信息
    summary_info = {
        'run_id': run_id,
        'is_resume': resume_calculation,
        'completed_materials': list(completed_materials) if completed_materials else [],
        'failed_materials': failed_info,
        'total_materials': len(info_select),
        'successful_materials': len(info_select) - len(failed_info) - len(completed_materials)
    }
    
    with open(os.path.join(base_path, 'run_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f"运行总结 - {run_id}\n")
        f.write("="*50 + "\n")
        f.write(f"计算模式: {'续接计算' if resume_calculation else '新建计算'}\n")
        f.write(f"总材料数: {summary_info['total_materials']}\n")
        f.write(f"成功计算: {summary_info['successful_materials']}\n")
        f.write(f"失败材料: {len(failed_info)}\n")
        if resume_calculation and completed_materials:
            f.write(f"跳过材料: {len(completed_materials)}\n")
            f.write(f"跳过的材料列表: {list(completed_materials)}\n")
        if failed_info:
            f.write(f"失败的材料列表:\n")
            for item in failed_info:
                if 'error' in item:
                    f.write(f"  - {item['info']}: {item['error']}\n")
                else:
                    f.write(f"  - {item['info']}: 数据集大小不足\n")




