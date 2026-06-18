import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from sklearn.metrics import r2_score
import torch
import seaborn as sns
from scipy.interpolate import griddata
from scipy.interpolate import make_interp_spline, CubicSpline
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull
from matplotlib.path import Path

# 设置支持中文和特殊符号显示
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei'] # 设置字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
plt.rcParams['mathtext.fontset'] = 'cm'  # 使用Computer Modern数学字体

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

# 使用统一的图表设置函数，避免重复代码和不一致性
def setup_matplotlib_settings(use_chinese=False):
    """
    统一设置Matplotlib的绘图参数，确保一致的图表风格和避免字体警告
    
    参数:
        use_chinese: 是否使用中文（默认False，使用全英文避免字体问题）
    """
    # 重置为默认样式
    plt.style.use('default')
    plt.close('all')
    
    # 字体设置
    if use_chinese:
        # 中文支持
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    else:
        # 纯英文模式，避免中文字体缺失警告
        plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
    
    # 通用设置
    plt.rcParams.update({
        'font.size': 12,
        'axes.linewidth': 0.8,       # 减小轴线宽度
        'axes.labelsize': 13,
        'axes.titlesize': 14,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'xtick.major.width': 0.8,    # 减小刻度线宽度
        'ytick.major.width': 0.8,
        'xtick.minor.width': 0.5,
        'ytick.minor.width': 0.5,
        'legend.fontsize': 11,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'figure.facecolor': 'white',  # 设置图形背景为白色
        'axes.grid': False,           # 默认关闭网格线
        'axes.unicode_minus': True,   # 正确显示负号
        'mathtext.fontset': 'cm'      # 使用Computer Modern数学字体
    })
    
    return plt.figure(figsize=(9, 7), dpi=300, facecolor='white')

def check_device(allow_mps=False):
    """
    检查并返回可用的计算设备，支持CUDA、MPS(苹果Mac)和CPU
    
    Args:
        allow_mps (bool): 是否允许使用MPS设备。默认False，因为MPS不支持float64等数据类型，
                          在科学计算场景下可能导致兼容性问题。对于Mac用户，推荐使用CPU。
    
    Returns:
        torch.device: 可用的计算设备对象
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("🚀 使用CUDA设备进行计算")
    elif allow_mps and hasattr(torch, 'mps') and torch.backends.mps.is_available():
        # 支持苹果Mac的Metal Performance Shaders (MPS)
        # 注意：MPS不支持float64，可能导致兼容性问题
        device = torch.device("mps")
        print("🍎 使用MPS设备进行计算（注意：MPS不支持float64）")
    else:
        device = torch.device("cpu")
        if hasattr(torch, 'mps') and torch.backends.mps.is_available() and not allow_mps:
            print("💻 检测到MPS设备，但为确保兼容性使用CPU（float64支持）")
        else:
            print("💻 使用CPU设备进行计算")
    
    return device
def get_dim(dataset):
    # 特征维度
    feature_dim = dataset[0].x.shape[1]
    # 边维度
    edge_dim = dataset[0].edge_attr.shape[1]
    return feature_dim,edge_dim

def load_data(load_data_pt:str,device:str):
    """
    加载数据

    Args:
        load_data_pt (str): 数据路径(示例：'data/merged_train.pt')
        device (str): 设备(示例：'cuda'或'cpu')

    Returns:
        dataset: 数据集 (torch.utils.data.Dataset)
    """
    print("\n" + "=" * 50)
    print("📂 【数据加载】".center(48))
    print("-" * 50)
    print("⏳ 正在读取数据文件...")
    # 显式设置weights_only=False，因为我们需要加载完整的图数据对象，而不仅仅是权重
    dataset = torch.load(load_data_pt, map_location=device, weights_only=False)
    print("✅ 数据读取完成!")
    print(f"📊 数据集大小: {len(dataset):,} 条")
    print("=" * 50 + "\n")
    return dataset

def check_path(model_name,type,run_id=None):
    #保存拟合图
    img_path = os.path.join('img', 'GNN', type, model_name, run_id)
    if not os.path.exists(img_path):
        os.makedirs(img_path)
    #保存拟合eps
    img_eps_path = os.path.join('img', 'GNN', type, model_name, 'eps', run_id)
    if not os.path.exists(img_eps_path):
        os.makedirs(img_eps_path)
    #保存拟合E-Z
    img_Ez_path = os.path.join('img', 'GNN', type, model_name, 'Ez', run_id)
    if not os.path.exists(img_Ez_path):
        os.makedirs(img_Ez_path)
    #保存势垒误差图 
    img_barrierz_path = os.path.join('img', 'GNN', type, model_name, 'barrierz', run_id)
    if not os.path.exists(img_barrierz_path):
        os.makedirs(img_barrierz_path)
    #保存模型
    model_path = os.path.join('model', 'GNN', type, model_name, run_id)
    if not os.path.exists(model_path):
        os.makedirs(model_path)

    return img_path,img_eps_path,img_Ez_path,model_path,img_barrierz_path

def print_graph_info(graph):
    print("Nodes:", graph.num_nodes)
    print("Node features shape:", graph.x.shape)
    print("Edge index shape:", graph.edge_index.shape)
    print("Target value:", graph.y)  # 应该是一个标量值

def print_batch_info(batch,out):
    print("batch.x.shape:", batch.x.shape)
    print("batch.edge_index.shape:", batch.edge_index.shape)
    print("batch.batch.shape:", batch.batch.shape)
    print("batch.y.shape:", batch.y.shape)
    print("out.shape:", out.shape)

def plot_loss_subplot(train_losses, test_losses, graph_type, epoch, save_path, file_name):
    """
    绘制训练和测试损失曲线（双子图版本），学术发表级别
    """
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
    
    # 训练损失曲线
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
    绘制训练和测试预测对比图（双子图版本），学术发表级别
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 创建具有共享样式的子图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')
    
    # 计算全局范围，使两个图使用相同的轴范围
    all_min = min(train_target.min(), test_target.min(), train_output.min(), test_output.min())
    all_max = max(train_target.max(), test_target.max(), train_output.max(), test_output.max())
    # 稍微扩展范围以便于美观
    range_pad = (all_max - all_min) * 0.05
    plot_min = all_min - range_pad
    plot_max = all_max + range_pad
    
    # 创建线性回归线的数据点
    line_x = np.linspace(plot_min, plot_max, 100)
    line_y = line_x  # 完美预测线 y=x
    
    # 训练集预测散点图 (左侧)
    hexbin = axes[0].hexbin(train_target, train_output, 
                          gridsize=50, cmap='Blues', 
                          mincnt=1, bins='log',
                          extent=[plot_min, plot_max, plot_min, plot_max])
    
    # 添加颜色条
    cbar = fig.colorbar(hexbin, ax=axes[0])
    cbar.set_label(r'$\log_{10}(N)$', rotation=270, labelpad=15)
    
    # 添加完美预测线 (y=x)
    axes[0].plot(line_x, line_y, 'k--', linewidth=1.5, label='Ideal Prediction (y=x)', alpha=0.7)
    
    # 添加统计信息文本框
    rmse_train = np.sqrt(np.mean((train_output - train_target) ** 2))
    # 计算最大误差
    max_error_train = np.max(np.abs(train_output - train_target))
    stats_text = (
        f"R²        = {r2_train:.2f}\n"
        f"MAE       = {mae_train:.2f} meV/Å²\n"
        f"RMSE      = {rmse_train:.2f} meV/Å²\n"
        f"Max Error = {max_error_train:.2f} meV/Å²\n"
        f"Points    = {len(train_target)}"
    )
    
    axes[0].text(0.05, 0.95, stats_text, 
                transform=axes[0].transAxes, 
                bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'),
                verticalalignment='top', fontsize=10, family='monospace')
    
    # 设置标题和标签
    axes[0].set_xlabel('True Energy (meV/Å²)', fontweight='bold')
    axes[0].set_ylabel('Predicted Energy (meV/Å²)', fontweight='bold')
    axes[0].set_title(f'Training Set Predictions', fontweight='bold')
    
    # 测试集预测散点图 (右侧)
    hexbin = axes[1].hexbin(test_target, test_output, 
                          gridsize=50, cmap='Oranges', 
                          mincnt=1, bins='log',
                          extent=[plot_min, plot_max, plot_min, plot_max])
    
    # 添加颜色条
    cbar = fig.colorbar(hexbin, ax=axes[1])
    cbar.set_label(r'$\log_{10}(N)$', rotation=270, labelpad=15)
    
    # 添加完美预测线 (y=x)
    axes[1].plot(line_x, line_y, 'k--', linewidth=1.5, label='Ideal Prediction (y=x)', alpha=0.7)
    
    # 添加统计信息文本框
    rmse_test = np.sqrt(np.mean((test_output - test_target) ** 2))
    # 计算最大误差
    max_error_test = np.max(np.abs(test_output - test_target))
    stats_text = (
        f"R²        = {r2_test:.2f}\n"
        f"MAE       = {mae_test:.2f} meV/Å²\n"
        f"RMSE      = {rmse_test:.2f} meV/Å²\n"
        f"Max Error = {max_error_test:.2f} meV/Å²\n"
        f"Points    = {len(test_target)}"
    )
    
    axes[1].text(0.05, 0.95, stats_text, 
                transform=axes[1].transAxes, 
                bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'),
                verticalalignment='top', fontsize=10, family='monospace')
    
    # 设置标题和标签
    axes[1].set_xlabel('True Energy (meV/Å²)', fontweight='bold')
    axes[1].set_ylabel('Predicted Energy (meV/Å²)', fontweight='bold')
    axes[1].set_title(f'Test Set Predictions', fontweight='bold')
    
    # 设置相同的轴范围
    for ax in axes:
        ax.set_xlim(plot_min, plot_max)
        ax.set_ylim(plot_min, plot_max)
        ax.set_aspect('equal')
        # 移除上边框和右边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, linestyle='--', alpha=0.3)
    
    # 添加总标题
    fig.suptitle(f'Model Predictions ({graph_type}) - Epoch {epoch+1}', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # 存储大小优化
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_name = os.path.join(save_path, file_name)
    plt.savefig(save_name, dpi=300)
    plt.close(fig)  # 明确关闭当前图形

def plot_loss_predict_merge(train_losses, test_losses, graph_type, epoch, save_path, file_name):
    """
    绘制训练和测试损失合并曲线，学术发表级别
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 7), facecolor='white')
    
    # 创建主轴和双轴
    epochs = np.arange(1, epoch+2)
    
    # 主曲线 - 训练损失
    line1, = ax.plot(epochs, train_losses, 
                     color=COLORS['primary'], linewidth=2.5, 
                     marker='o', markersize=6, markevery=max(1, len(epochs)//10),
                     label='Training Loss')
    
    # 次曲线 - 测试损失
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
    绘制训练和测试预测合并对比图，学术发表级别
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 9), facecolor='white')
    
    # 计算全局范围
    all_min = min(train_target.min(), test_target.min(), train_output.min(), test_output.min())
    all_max = max(train_target.max(), test_target.max(), train_output.max(), test_output.max())
    # 稍微扩展范围以便于美观
    range_pad = (all_max - all_min) * 0.05
    plot_min = all_min - range_pad
    plot_max = all_max + range_pad
    
    # 创建完美预测线
    line_x = np.linspace(plot_min, plot_max, 100)
    line_y = line_x  # y=x线
    
    # 使用密度散点图，避免过度重叠
    # 训练集 - 蓝色
    train_scatter = ax.scatter(train_target, train_output, 
                              alpha=0.4, s=25, c=COLORS['primary'], 
                              edgecolor='none', label='Training Set')
    
    # 测试集 - 橙色
    test_scatter = ax.scatter(test_target, test_output, 
                             alpha=0.6, s=35, c=COLORS['secondary'], 
                             edgecolor='white', linewidth=0.5, label='Test Set')
    
    # 添加完美预测线
    ax.plot(line_x, line_y, 'k--', linewidth=1.5, label='Ideal Prediction (y=x)', alpha=0.7)
    
    # 设置轴范围
    ax.set_xlim(plot_min, plot_max)
    ax.set_ylim(plot_min, plot_max)
    ax.set_aspect('equal')
    
    # 添加标题和标签
    ax.set_xlabel('True Energy (meV/Å²)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Predicted Energy (meV/Å²)', fontweight='bold', fontsize=14)
    ax.set_title(f'Model Performance: {graph_type}', fontweight='bold', fontsize=16, pad=10)
    
    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # 计算统计数据
    rmse_train = np.sqrt(np.mean((train_output - train_target) ** 2))
    rmse_test = np.sqrt(np.mean((test_output - test_target) ** 2))
    
    # 添加详细的统计信息表格 - 使用英文标签
    table_data = [
        ["", "Training", "Test"],
        ["Samples", f"{len(train_target)}", f"{len(test_target)}"],
        ["R²   ", f"{r2_train:.3f}", f"{r2_test:.3f}"],
        ["MAE  ", f"{mae_train:.3f}", f"{mae_test:.3f}"],
        ["RMSE ", f"{rmse_train:.3f}", f"{rmse_test:.3f}"]
    ]
    
    table = ax.table(
        cellText=table_data,
        cellLoc='center',
        loc='lower right',
        bbox=[0.58, 0.05, 0.4, 0.2]
    )
    table.auto_set_font_size(False)  # 关闭自动字体大小
    table.set_fontsize(11)  # 设置字体大小
    table.scale(1, 1.5)  # 设置表格缩放比例
    
    # 为表格单元格添加颜色和调整列宽
    for (i, j), cell in table.get_celld().items():
        if i == 0 or j == 0:  # 表头行或第一列
            cell.set_text_props(weight='bold', color='black', family='monospace')
            cell.set_facecolor('whitesmoke')
            if j == 0:  # 第一列需要更宽
                cell.set_width(0.14)
        elif j == 1:  # 训练集列
            cell.set_facecolor('#E1EFFE')
            cell.set_text_props(family='monospace')
        elif j == 2:  # 测试集列
            cell.set_facecolor('#FFF1E1')
            cell.set_text_props(family='monospace')
            
    # 整体调整表格列宽
    table.auto_set_column_width([0, 1, 2])  # 自动设置每列的宽度
    
    # 添加分析信息
    error_diff = abs(mae_test - mae_train)
    overfitting_index = (error_diff / mae_train) * 100
    
    analysis_text = (
        f"Performance Analysis:\n"
        f"• Error Difference: {error_diff:.3f} meV/Å²\n" # Error difference
        f"• Overfitting Index: {overfitting_index:.1f}%\n" # Overfitting index (higher means more severe)
        f"• Train-Test Gap: {abs(r2_train - r2_test):.3f}" # R² gap between train and test
    )
    
    # 添加分析文本框
    ax.text(1.02, 0.85, analysis_text,
            transform=ax.transAxes,
            bbox=dict(facecolor='white', edgecolor='gray', 
                     alpha=0.9, boxstyle='round,pad=0.5'),
            ha='left', va='top', fontsize=11)
    
    # 美化图例和边框 - 修改位置到左下角
    ax.legend(loc='upper left', frameon=True, fancybox=True, 
              framealpha=0.9, fontsize=12)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # 添加水印
    #fig.text(0.5, 0.01, f"Generated by GNN-Model", 
    #         ha='center', va='bottom', alpha=0.4, fontsize=8)
    
    # 存储大小优化
    plt.tight_layout()
    save_name = os.path.join(save_path, file_name)
    plt.savefig(save_name, dpi=300)
    plt.close()

def plot_eps_subplot(df, info, dz=None, epoch=None, save_path=None, file_name=None, all_dz=False,print_info=False):
    """
    绘制能量势能面图 (EPS)
    
    参数:
        df: 数据框
        info: 材料信息
        dz: 层间距 (当all_dz=True时此参数被忽略)
        epoch: 训练轮数
        save_path: 保存路径
        file_name: 文件名
        all_dz: 是否绘制所有dz (默认False，只绘制特定dz的图，为True时遍历该材料所有dz值)
    
    返回:
        all_dz=False时：(barrier_predict, barrier_true) - 预测势垒和真实势垒
        all_dz=True时：(barrier_predict_dict, barrier_true_dict) - 包含所有dz的势垒字典
    """
    if all_dz:
        # 获取该材料的所有dz值
        material_dz_values = df[df['info'] == info]['dz'].unique()
        if len(material_dz_values) == 0:
            print(f"警告: 材料 {info} 没有找到任何数据，跳过EPS图绘制")
            return None, None
        
        # 初始化存储所有dz的势垒值
        barrier_predict_dict = {}
        barrier_true_dict = {}
        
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
                # 递归调用自身函数绘制单个dz的图（传递all_dz=False确保不会无限递归）
                barrier_predict, barrier_true = plot_eps_subplot(
                    df, info, dz_value, epoch, save_path, current_file_name, all_dz=False)
                
                # 存储有效的势垒值
                if barrier_predict is not None and barrier_true is not None:
                    barrier_predict_dict[dz_value] = barrier_predict
                    barrier_true_dict[dz_value] = barrier_true
                    if print_info:
                        print(f"EPS图绘制成功: {info}, dz={dz_value:.2f}, 势垒: GNN={barrier_predict:.2f}, DFT={barrier_true:.2f}")
            except Exception as e:
                print(f"EPS图绘制失败: {info}, dz={dz_value:.2f} - 错误: {str(e)}")
        
        print(f'材料 {info} 所有可用dz层的EPS图绘制完成!')
        return barrier_predict_dict, barrier_true_dict
    
    # 单dz模式处理
    # 如果提供的dz为None，默认使用3.0
    if dz is None:
        dz = 3.0
        print(f"未指定dz，默认使用dz=3.0进行EPS图绘制")
    
    # 获取当前材料和层间距的数据
    df_info_dz = df[(df['info'] == info) & (df['dz'] == dz)]
    
    # 检查数据点是否足够
    if len(df_info_dz) < 4:  # 至少需要4个点才能进行有效插值
        print(f"警告: 材料 {info} 在dz={dz}时数据点不足，跳过EPS图绘制")
        return None, None
    
    # 分析原胞形状
    dx_min, dx_max = df_info_dz['dx'].min(), df_info_dz['dx'].max()
    dy_min, dy_max = df_info_dz['dy'].min(), df_info_dz['dy'].max()
    
    # 确定晶格向量 - 从数据点分布确定二维材料的原胞形状
    # 分析dx和dy的分布可以确定原胞是否为矩形、平行四边形或其他形状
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
        # 创建网格 - 为了获得更高质量的插值，使用比原始数据更密集的网格
        x_grid = np.linspace(dx_min, dx_max, 300)
        y_grid = np.linspace(dy_min, dy_max, 300)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # 对GNN预测值进行插值
        points = np.column_stack((df_info_dz['dx'], df_info_dz['dy']))
        values_predict = df_info_dz['predict'].values
        
        # 使用Cubic方法进行初始插值
        zi_predict_raw = griddata(points, values_predict, (X, Y), method='cubic')
        
        # 对缺失值使用更简单的方法填充
        mask = np.isnan(zi_predict_raw)
        if np.any(mask):
            zi_nearest = griddata(points, values_predict, (X, Y), method='nearest')
            zi_predict_raw[mask] = zi_nearest[mask]
        
        # 平滑处理，使用更小的sigma确保保留细节但减少噪点
        zi_predict = gaussian_filter(zi_predict_raw, sigma=0.7)
        
        # 对DFT真实值进行插值 - 使用相同的流程
        values_true = df_info_dz['true'].values
        zi_true_raw = griddata(points, values_true, (X, Y), method='cubic')
        
        mask = np.isnan(zi_true_raw)
        if np.any(mask):
            zi_nearest = griddata(points, values_true, (X, Y), method='nearest')
            zi_true_raw[mask] = zi_nearest[mask]
        
        zi_true = gaussian_filter(zi_true_raw, sigma=0.7)
        
        # 计算势垒
        barrier_predict = np.nanmax(zi_predict) - np.nanmin(zi_predict)
        barrier_true = np.nanmax(zi_true) - np.nanmin(zi_true)
    except Exception as e:
        print(f"EPS插值失败 - 材料: {info}, dz: {dz} - 错误: {str(e)}")
        return None, None
    
    # 检查是否需要绘图（如果没有提供save_path或file_name，则只计算势垒不绘图）
    if save_path is None or file_name is None:
        return barrier_predict, barrier_true
    
    # 清理和重置绘图设置，避免之前绘图的设置影响
    plt.close('all')  # 关闭所有图形
    plt.style.use('default')  # 重置为默认样式
    
    # 设置绘图风格为学术出版级别
    plt.rcParams.update({
        'font.size': 11,             # 降低默认字体大小，更符合学术风格
        'font.family': ['DejaVu Sans', 'sans-serif'],  # 使用系统自带的无衬线字体
        'axes.labelsize': 11,        # 减小标签字体
        'axes.titlesize': 12,        # 减小标题字体
        'xtick.labelsize': 10,       # 减小刻度标签
        'ytick.labelsize': 10,
        'axes.linewidth': 0.8,       # 减小轴线宽度
        'xtick.major.width': 0.8,    # 减小刻度线宽度
        'ytick.major.width': 0.8,
        'axes.grid': False,          # 关闭网格线
        'figure.facecolor': 'white', # 设置图形背景为白色
        'savefig.bbox': 'tight',     # 保存图形时使用紧凑布局
        'savefig.pad_inches': 0.05   # 设置保存时的边距
    })
    
    # 创建图表 - 使用合适的宽高比
    fig = plt.figure(figsize=(9, 4.5), dpi=300, facecolor='white')
    
    # 使用更合理的子图布局，给colorbar留出空间
    gs = plt.GridSpec(1, 5, width_ratios=[2, 0.15, 0.2, 2, 0.15], figure=fig)
    ax1 = fig.add_subplot(gs[0, 0])  # GNN subplot
    ax2 = fig.add_subplot(gs[0, 3])  # DFT subplot
    cax1 = fig.add_subplot(gs[0, 1]) # GNN colorbar axis
    cax2 = fig.add_subplot(gs[0, 4]) # DFT colorbar axis
    
    # 为GNN和DFT选择一样的协调的颜色映射
    cmap_gnn = 'viridis'
    cmap_dft = 'viridis'
    
    # 为每个图使用独立的色标范围
    vmin_gnn = np.nanmin(zi_predict)
    vmax_gnn = np.nanmax(zi_predict)
    vmin_dft = np.nanmin(zi_true)
    vmax_dft = np.nanmax(zi_true)
    
    # 基于原胞形状创建适当的掩码 (如果数据表明是平行四边形或其他非矩形形状)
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
            zi_true_masked = np.copy(zi_true)
            
            zi_predict_masked[~mask_polygon] = np.nan
            zi_true_masked[~mask_polygon] = np.nan
            
            # 使用掩码后的数据
            zi_predict = zi_predict_masked
            zi_true = zi_true_masked
            
        except Exception as e:
            print(f"创建原胞形状掩码失败: {str(e)} - 使用默认矩形")
    
    # 绘制GNN预测图
    im1 = ax1.imshow(
        zi_predict, 
        extent=[dx_min, dx_max, dy_min, dy_max],
        origin='lower', 
        cmap=cmap_gnn, 
        aspect='equal',
        vmin=vmin_gnn, 
        vmax=vmax_gnn,
        interpolation='bicubic'
    )
    
    # 绘制DFT真实图
    im2 = ax2.imshow(
        zi_true, 
        extent=[dx_min, dx_max, dy_min, dy_max],
        origin='lower', 
        cmap=cmap_dft, 
        aspect='equal',
        vmin=vmin_dft, 
        vmax=vmax_dft,
        interpolation='bicubic'
    )
    
    # 添加独立颜色条到右边，并且稍微小一点
    cbar1 = plt.colorbar(im1, cax=cax1)
    cbar2 = plt.colorbar(im2, cax=cax2)
    
    # 设置颜色条标签 - 使用正常字体而不是加粗，字体稍小
    cbar1.set_label('Energy (meV/Å²)', fontsize=9)
    cbar2.set_label('Energy (meV/Å²)', fontsize=9)
    cbar1.ax.tick_params(labelsize=8)
    cbar2.ax.tick_params(labelsize=8)
    
    # 设置图表标题 - 减少加粗，使用合适的字体大小
    ax1.set_title(f'Barrier(GNN): {barrier_predict:.2f} meV/Å²', fontsize=11)
    ax2.set_title(f'Barrier(DFT): {barrier_true:.2f} meV/Å²', fontsize=11)
    
    # 设置坐标轴标签
    ax1.set_xlabel('Δx (Å)', fontsize=10)
    ax1.set_ylabel('Δy (Å)', fontsize=10)
    ax2.set_xlabel('Δx (Å)', fontsize=10)
    ax2.set_ylabel('Δy (Å)', fontsize=10)
    
    # 移除上边框和右边框以符合学术风格，减小轴线粗细
    for ax in [ax1, ax2]:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(0.8)
        ax.spines['bottom'].set_linewidth(0.8)
        ax.tick_params(axis='both', which='major', labelsize=9, width=0.8, length=3)
        ax.tick_params(axis='both', which='minor', width=0.5, length=1.5)
    
    # 添加总标题 - 使用合适的字体大小
    if epoch is not None:
        plt.suptitle(f'{info}, d = {dz:.2f} Å (Epoch {epoch+1})', fontsize=12, y=0.98)
    else:
        plt.suptitle(f'{info}, d = {dz:.2f} Å', fontsize=12, y=0.98)
    
    # 优化布局
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # 保存图像
    save_path = os.path.normpath(save_path)
    plt.savefig(os.path.join(save_path, file_name), dpi=300, bbox_inches='tight')
    plt.close(fig)  # 明确关闭当前图形
        
    return barrier_predict, barrier_true

def plot_Ez_subplot(df, info, epoch, save_path, file_name, 
                   fit_type='morse',  # 新增参数：选择拟合函数类型
                   show_regions=False,
                   show_equilibrium=False,
                   visual_style='academic',
                   color_scheme=None,
                   force_ylim=None,
                   custom_text=None):
    """
    绘制能量-层间距关系图 (E-Z)，使用物理势能函数进行拟合
    """
    # 初始化变量
    dft_equilibrium_distance = float('nan')
    dft_binding_energy = float('nan')
    gnn_equilibrium_distance = float('nan')  # 添加这行初始化
    gnn_binding_energy = float('nan')
    
    # 清理和重置绘图设置，避免之前绘图的设置影响
    plt.close('all')  # 关闭所有图形
    plt.style.use('default')  # 重置为默认样式
    
    # 设置支持中文和特殊符号显示
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
    plt.rcParams['mathtext.fontset'] = 'cm'  # 使用Computer Modern数学字体
    
    # 设置全局绘图样式 - 学术发表级别
    plt.rcParams.update({
        'font.size': 12,
        'axes.linewidth': 0.8,       # 减小轴线宽度
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'xtick.major.width': 0.8,    # 减小刻度线宽度
        'ytick.major.width': 0.8,
        'legend.fontsize': 12,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'figure.facecolor': 'white', # 设置图形背景为白色
        'axes.grid': False           # 默认关闭网格线
    })
    
    # 获取当前材料的数据（dx=0, dy=0）
    df_info = df[df['info'] == info]
    df_info = df_info[(df_info['dx'] == 0) & (df_info['dy'] == 0)]
    
    # 检查数据点是否足够
    if len(df_info) < 3:  # 至少需要3个点才能绘制有意义的曲线
        print(f"警告: 材料 {info} 的E-Z数据点不足，跳过E-Z图绘制")
        return
    
    # 按dz值排序
    df_info = df_info.sort_values('dz')
    
    # 提取数据
    dz_values = df_info['dz'].values
    true_values = df_info['true'].values
    predict_values = df_info['predict'].values
    
    # 设置颜色方案
    if color_scheme is None:
        colors = COLORS.copy()  # 使用默认颜色
    else:
        colors = {**COLORS, **color_scheme}  # 合并自定义颜色
    
    # 计算统计指标
    try:
        r2 = r2_score(true_values, predict_values)
        mae = np.mean(np.abs(predict_values - true_values))
        rmse = np.sqrt(np.mean((predict_values - true_values) ** 2))
    except Exception as e:
        print(f"E-Z统计计算失败 - 材料: {info} - 错误: {str(e)}")
        r2, mae, rmse = float('nan'), float('nan'), float('nan')
    
    # 根据视觉风格设置图表样式
    if visual_style == 'academic':
        plt.style.use('default')
        fig = plt.figure(figsize=(11, 8), dpi=300, facecolor='white', 
                       constrained_layout=True)
        marker_size_dft = 100
        marker_size_gnn = 80
        line_width = 3.0
        highlight_size = 150
        text_fontsize = 12
        alpha_fill = 0.1
        text_pad = 1.1  # 文本位置
    elif visual_style == 'minimal':
        plt.style.use('seaborn-v0_8-whitegrid')
        fig = plt.figure(figsize=(10, 7), dpi=300, facecolor='white')
        marker_size_dft = 80
        marker_size_gnn = 60
        line_width = 2.0
        highlight_size = 120
        text_fontsize = 11
        alpha_fill = 0.08
        text_pad = 1.1
    elif visual_style == 'modern':
        plt.style.use('seaborn-v0_8-darkgrid')
        fig = plt.figure(figsize=(12, 9), dpi=300, facecolor='#f5f5f5')
        marker_size_dft = 120
        marker_size_gnn = 100
        line_width = 3.5
        highlight_size = 180
        text_fontsize = 13
        alpha_fill = 0.15
        text_pad = 1.1
    else:  # 默认学术风格
        plt.style.use('default')
        fig = plt.figure(figsize=(11, 8), dpi=300, facecolor='white', 
                       constrained_layout=True)
        marker_size_dft = 100
        marker_size_gnn = 80
        line_width = 3.0
        highlight_size = 150
        text_fontsize = 12
        alpha_fill = 0.1
        text_pad = 1.1
    
    # 重置为主绘图区域
    ax = plt.gca()
    
    # 设置网格样式 - 只有在需要网格时才设置
    if visual_style == 'academic' or visual_style == 'minimal':
        ax.grid(True, linestyle='--', alpha=0.2, linewidth=0.5)
    
    # 创建高密度点用于绘制平滑曲线
    dz_dense = np.linspace(dz_values.min() - 0.1, dz_values.max() + 0.1, 300)
    
    # 绘制DFT数据点
    # 使用点线图代替散点图
    line_dft = plt.plot(dz_values, true_values, '-o', color=colors['dft'], 
                       markersize=np.sqrt(marker_size_dft/3), label='DFT Data', 
                       alpha=0.9, markeredgecolor='white', markeredgewidth=1.5, 
                       linewidth=1.5, zorder=10)
    
    # 绘制GNN数据点
    #scatter_gnn = plt.scatter(dz_values, predict_values, s=marker_size_gnn, c=colors['gnn'], 
    #                         marker='s', label='GNN Data', alpha=0.9, 
    #                         edgecolor='white', linewidth=1.5, zorder=10)
    
    # 初始化变量
    dft_equilibrium_distance = float('nan')
    dft_binding_energy = float('nan')
    
    # 初始化变量
    dft_fitted_curve = None
    dft_params = None
    dft_r2 = None
    gnn_fitted_curve = None
    gnn_params = None
    gnn_r2 = None
    
    # 对DFT数据进行拟合
    try:
        dft_fitted_curve, dft_params, dft_r2 = fit_energy_curve(dz_values, true_values, fit_type)
        if dft_fitted_curve is not None:
            # 绘制DFT拟合曲线
    #    plt.plot(dz_values, dft_fitted_curve, '-', color=colors['dft'], 
    #            linewidth=line_width, alpha=0.8, zorder=9, 
    #            label=f'DFT {fit_type.title()} Fit')
            
            # 计算DFT平衡距离和结合能
            min_idx_dft = np.argmin(dft_fitted_curve)
            dft_equilibrium_distance = dz_values[min_idx_dft]
            dft_binding_energy = dft_fitted_curve[min_idx_dft]
    except Exception as e:
        print(f"DFT拟合失败 - 材料: {info} - 错误: {str(e)}")
        dft_equilibrium_distance = float('nan')
        dft_binding_energy = float('nan')
    
    # 对GNN数据进行拟合
    try:
        gnn_fitted_curve, gnn_params, gnn_r2 = fit_energy_curve(dz_values, predict_values, fit_type)
        if gnn_fitted_curve is not None:
            # 绘制GNN拟合曲线
            plt.scatter(dz_values, gnn_fitted_curve, s=marker_size_gnn, c=colors['gnn'], 
                    marker='s', alpha=0.8, zorder=7, 
                    label=f'GNN Data', edgecolor='white', linewidth=1.5)
                    #label=f'GNN {fit_type.title()} Fit')
            
            # 计算GNN平衡距离和结合能
            min_idx_gnn = np.argmin(gnn_fitted_curve)
            gnn_equilibrium_distance = dz_values[min_idx_gnn]
            gnn_binding_energy = gnn_fitted_curve[min_idx_gnn]
            #计算拟合得到的GNN data与DFT data的R2，MAE，RMSE
            r2_gnn_dft = r2_score(true_values, predict_values)
            mae_gnn_dft = np.mean(np.abs(predict_values - true_values))
            rmse_gnn_dft = np.sqrt(np.mean((predict_values - true_values) ** 2))
            #更新统计信息框
            stats_text = (
                #f"Model Performance:\n"
                f"R² (Raw) = {r2:.2f}\n"
                f"MAE      = {mae:.2f} meV/Å²\n"
                f"RMSE     = {rmse:.2f} meV/Å²"
            )
            ax.text(0.1, 0.98, stats_text, transform=ax.transAxes, fontsize=text_fontsize,
                   bbox=dict(facecolor='white', edgecolor='#BDC3C7', alpha=0.9, 
                            pad=0.7, boxstyle='round'),
                   verticalalignment='top', horizontalalignment='left', family='monospace')
    except Exception as e:
        print(f"GNN拟合失败 - 材料: {info} - 错误: {str(e)}")
        gnn_equilibrium_distance = float('nan')
        gnn_binding_energy = float('nan')
    
    # ------- 显示平衡点 -------
    if show_equilibrium:
        # 显示DFT平衡点
        if not np.isnan(dft_equilibrium_distance) and dft_fitted_curve is not None:
            plt.scatter([dft_equilibrium_distance], [dft_binding_energy], 
                       s=highlight_size, c='none', 
                       edgecolor=colors['dft'], linewidth=2.5, marker='o', zorder=15)
            
            # 标注DFT平衡点
            plt.annotate("DFT Equilibrium", 
                       xy=(dft_equilibrium_distance, dft_binding_energy), 
                       xytext=(dft_equilibrium_distance + 0.3, dft_binding_energy - 0.5),
                       arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2", 
                                      color=colors['dft'], lw=1.5),
                       fontsize=text_fontsize-1, color=colors['dft'])
            
        # 显示GNN平衡点
        if not np.isnan(gnn_equilibrium_distance) and gnn_fitted_curve is not None:
            plt.scatter([gnn_equilibrium_distance], [gnn_binding_energy], 
                       s=highlight_size, c='none', 
                       edgecolor=colors['gnn'], linewidth=2.5, marker='s', zorder=15)
            
            # 标注GNN平衡点
            plt.annotate("GNN Equilibrium", 
                       xy=(gnn_equilibrium_distance, gnn_binding_energy), 
                       xytext=(gnn_equilibrium_distance - 0.3, gnn_binding_energy - 0.5),
                       arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-.2", 
                                      color=colors['gnn'], lw=1.5),
                       fontsize=text_fontsize-1, color=colors['gnn'])
    
    # ------- 添加区域着色 -------
    if show_regions and dft_fitted_curve is not None and not np.isnan(dft_equilibrium_distance):
        try:
            repulsive_idx = np.where(dz_dense < dft_equilibrium_distance)[0]
            if len(repulsive_idx) > 0:
                plt.fill_between(dz_dense[repulsive_idx], dft_fitted_curve[repulsive_idx], 
                                0, alpha=alpha_fill, color='red', label='Repulsive Region')
                
            attractive_idx = np.where(dz_dense >= dft_equilibrium_distance)[0]
            if len(attractive_idx) > 0:
                plt.fill_between(dz_dense[attractive_idx], dft_fitted_curve[attractive_idx], 
                                0, alpha=alpha_fill, color='blue', label='Attractive Region')
        except Exception as e:
            print(f"区域着色失败 - 材料: {info} - 错误: {str(e)}")
    
    # ------- 添加注释和图例 -------
    # 计算平衡点差异
    if not np.isnan(dft_equilibrium_distance) and not np.isnan(gnn_equilibrium_distance):
        equil_distance_diff = abs(gnn_equilibrium_distance - dft_equilibrium_distance)
        equil_binding_diff = abs(gnn_binding_energy - dft_binding_energy)
    else:
        equil_distance_diff = float('nan')
        equil_binding_diff = float('nan')
    
    # 更新统计信息框
    dft_r2_str = f"{dft_r2:.2f}" if dft_r2 is not None else 'N/A'
    gnn_r2_str = f"{gnn_r2:.2f}" if gnn_r2 is not None else 'N/A'
    stats_text = (
        f"Model Performance:\n"
        f"R² (Raw)    = {r2:.2f}\n"
        f"MAE         = {mae:.2f} meV/Å²\n"
        f"RMSE        = {rmse:.2f} meV/Å²\n"
        f"Fit R² (DFT)= {dft_r2_str}\n"
        f"Fit R² (GNN)= {gnn_r2_str}"
    )
    
    ax.text(text_pad, 0.98, stats_text, transform=ax.transAxes, fontsize=text_fontsize,
           bbox=dict(facecolor='white', edgecolor='#BDC3C7', alpha=0.9, 
                    pad=0.7, boxstyle='round'),
           verticalalignment='top', horizontalalignment='left', family='monospace')
    
    # 更新平衡数据信息框
    dft_distance_str = f"{dft_equilibrium_distance:.2f}" if not np.isnan(dft_equilibrium_distance) else 'N/A'
    dft_binding_str = f"{dft_binding_energy:.2f}" if not np.isnan(dft_binding_energy) else 'N/A'
    gnn_distance_str = f"{gnn_equilibrium_distance:.2f}" if not np.isnan(gnn_equilibrium_distance) else 'N/A'
    gnn_binding_str = f"{gnn_binding_energy:.2f}" if not np.isnan(gnn_binding_energy) else 'N/A'
    diff_distance_str = f"{equil_distance_diff:.2f}" if not np.isnan(equil_distance_diff) else 'N/A'
    diff_binding_str = f"{equil_binding_diff:.2f}" if not np.isnan(equil_binding_diff) else 'N/A'
    
    equilibrium_text = (
        f"DFT Equilibrium ({fit_type.title()}):\n"                                  
        f"Distance = {dft_distance_str} Å\n"        
        f"Binding  = {dft_binding_str} meV/Å²\n"       
        #f"Parameters:\n  {str(dft_params).replace(', ', ',\n  ')}\n\n"       
        f"GNN Equilibrium ({fit_type.title()}):\n"                                  
        f"Distance = {gnn_distance_str} Å\n"        
        f"Binding  = {gnn_binding_str} meV/Å²\n"       
        #f"Parameters:\n  {str(gnn_params).replace(', ', ',\n  ')}\n\n"       
        f"Differences:\n"                                      
        f"Distance = {diff_distance_str} Å\n"             
        f"Binding  = {diff_binding_str} meV/Å²"         
    )
    
    ax.text(text_pad, 0.60, equilibrium_text, transform=ax.transAxes, fontsize=text_fontsize,
          bbox=dict(facecolor='white', edgecolor='#2C3E50', alpha=0.9, 
                   pad=0.7, boxstyle='round'),
          verticalalignment='top', horizontalalignment='left', family='monospace')
    
    # 添加自定义文本（如果提供）
    if custom_text:
        ax.text(text_pad, 0.20, custom_text, transform=ax.transAxes, fontsize=text_fontsize,
              bbox=dict(facecolor='white', edgecolor='#7f7f7f', alpha=0.9, 
                       pad=0.7, boxstyle='round'),
              verticalalignment='top', horizontalalignment='left', family='monospace')
    
    # ------- 图表美化 -------
    # 设置轴标签和标题
    plt.xlabel('Interlayer Distance (Å)', fontweight='bold', fontsize=15)
    plt.ylabel('Energy (meV/Å²)', fontweight='bold', fontsize=15)
    
    # 主标题使用材料名和模型信息
    fig.suptitle(f'{info}', fontweight='bold', fontsize=18)
    
    # 副标题包含训练轮次信息
    plt.title(f'Interlayer Potential Energy Surface (Epoch {epoch+1})', 
           fontsize=14, pad=12)
    
    # 设置y轴范围（如果指定）
    if force_ylim:
        plt.ylim(force_ylim)
    #比最大值高一定比例
    y_max = np.max(true_values)
    y_min = np.min(true_values)
    y_range = y_max - y_min
    y_range_high = y_range * 0.1
    plt.ylim(y_min - y_range_high, y_max + y_range_high)
    
    # 优化图例 - 使用双列布局
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles, labels, frameon=True, fancybox=True, 
              framealpha=0.95, ncol=2, fontsize=text_fontsize,
              loc='upper right')
    
    # 美化轴和次要刻度
    plt.minorticks_on()  # 添加次要刻度
    plt.tick_params(which='minor', length=3, width=0.8)
    plt.tick_params(which='major', length=6, width=0.8)
    
    # 移除上边框和右边框，设置底部和左侧边框线宽
    for spine in ['top', 'right']:
        plt.gca().spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        plt.gca().spines[spine].set_linewidth(0.8)
    
    
    # ------- 保存图表 -------
    # 确保路径存在
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    save_path = os.path.normpath(save_path)
    plt.savefig(os.path.join(save_path, file_name), bbox_inches='tight')
    plt.close(fig)  # 明确关闭当前图形

    # 返回平衡信息
    return {
        'dft_equilibrium_distance': dft_equilibrium_distance,
        'dft_binding_energy': dft_binding_energy,
        'gnn_equilibrium_distance': gnn_equilibrium_distance,
        'gnn_binding_energy': gnn_binding_energy,
        'equil_distance_diff': equil_distance_diff,
        'equil_binding_diff': equil_binding_diff,
    },dz_values,true_values,predict_values

def plot_barrierz_subplot(df, info, epoch, save_path, file_name, poly_degree=None):
    """
    绘制势垒高度-层间距关系图
    
    参数:
        df: 数据框
        info: 材料信息
        epoch: 训练轮数
        save_path: 保存路径
        file_name: 文件名
        poly_degree: 多项式拟合阶数参数(不再使用，保留为了向后兼容)
    """
    # 使用统一的绘图设置
    fig = setup_matplotlib_settings(use_chinese=False)
    ax = plt.gca()
    
    # 初始化数据列表
    pre_barrier_list = []
    true_barrier_list = []
    dz_list = []
    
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
            # 计算势垒高度
            barrier_predict = np.nanmax(df_info_dz['predict']) - np.nanmin(df_info_dz['predict'])
            barrier_true = np.nanmax(df_info_dz['true']) - np.nanmin(df_info_dz['true'])
            
            # 如果计算结果是NaN或无穷大，跳过
            if (np.isnan(barrier_predict) or np.isnan(barrier_true) or
                np.isinf(barrier_predict) or np.isinf(barrier_true)):
                continue
                
            dz_list.append(dz)
            pre_barrier_list.append(barrier_predict)
            true_barrier_list.append(barrier_true)
            
        except Exception as e:
            print(f"Barrier calculation failed - Material: {info}, dz: {dz} - Error: {str(e)}")
            continue
    
    # 检查是否有足够的数据点
    if len(dz_list) < 2:
        print(f"Warning: Material {info} has insufficient data points for barrier plot")
        return
    
    # 转换为numpy数组并按dz排序
    dz_array = np.array(dz_list)
    pre_barrier_array = np.array(pre_barrier_list)
    true_barrier_array = np.array(true_barrier_list)
    
    # 排序
    sort_idx = np.argsort(dz_array)
    dz_array = dz_array[sort_idx]
    pre_barrier_array = pre_barrier_array[sort_idx]
    true_barrier_array = true_barrier_array[sort_idx]
    
    # 计算统计指标
    try:
        r2 = r2_score(true_barrier_array, pre_barrier_array)
        mae = np.mean(np.abs(pre_barrier_array - true_barrier_array))
    except Exception as e:
        print(f"Barrier statistics calculation failed - Material: {info} - Error: {str(e)}")
        r2 = float('nan')
        mae = float('nan')
    
    # 绘制点线图 - DFT数据
    plt.plot(dz_array, true_barrier_array, '-o', color=COLORS['dft'], 
            linewidth=2.0, markersize=6, markerfacecolor='white',
            markeredgewidth=1.5, label='DFT', zorder=10)
    
    # 绘制点线图 - GNN数据
    plt.plot(dz_array, pre_barrier_array, '-s', color=COLORS['gnn'], 
            linewidth=2.0, markersize=6, markerfacecolor='white',
            markeredgewidth=1.5, label='GNN', zorder=9)
    
    # 添加网格线（使用浅灰色，降低视觉干扰）
    ax.grid(True, linestyle='--', alpha=0.2, linewidth=0.5, color='gray')
    
    # 优化图例 - 使用更简洁的样式
    plt.legend(frameon=True, fancybox=False, shadow=False, 
              loc='upper right', fontsize=11, framealpha=0.9,
              edgecolor='#CCCCCC', borderpad=0.5)
    
    # 美化边框
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color('#666666')
    
    # 设置刻度线样式
    plt.tick_params(which='major', length=5, width=0.8, color='#666666')
    plt.tick_params(which='minor', length=3, width=0.5, color='#666666')
    plt.minorticks_on()
    
    # 设置轴标签和标题 - 使用更专业的字体和样式
    plt.xlabel('Interlayer Distance (Å)', fontweight='bold', fontsize=12, 
              labelpad=10, color='#333333')
    plt.ylabel('Barrier Height (meV/Å²)', fontweight='bold', fontsize=12, 
              labelpad=10, color='#333333')
    
    # 主标题使用材料名
    plt.title(f'{info}', fontweight='bold', fontsize=14, pad=15, color='#333333')
    
    # 副标题包含训练轮次信息
    #plt.suptitle(f'Barrier Height vs. Interlayer Distance (Epoch {epoch+1})', 
    #            fontsize=12, y=0.95, color='#666666')
    
    # 添加统计信息框 - 使用更专业的样式
    if not np.isnan(r2) and not np.isnan(mae):
        stats_text = (
            f'R² = {r2:.3f}\n'
            f'MAE = {mae:.2f} meV/Å²'
        )
        plt.text(0.80, 0.85, stats_text,
                transform=plt.gca().transAxes, fontsize=10,
                bbox=dict(facecolor='white', edgecolor='#CCCCCC', 
                        alpha=0.9, pad=0.5, boxstyle='round'),
                verticalalignment='top', family='monospace',
                color='#333333')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    save_path = os.path.normpath(save_path)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    plt.savefig(os.path.join(save_path, file_name), 
                bbox_inches='tight', 
                dpi=300,
                facecolor='white',
                edgecolor='none')
    plt.close(fig)
    
    return {
        'r2': r2,
        'mae': mae
    },dz_array,true_barrier_array,pre_barrier_array
def fit_energy_curve(z_values, energy_values, fit_type='morse'):
    """
    使用物理势能函数拟合能量-层间距曲线
    """
    if not isinstance(z_values, np.ndarray):
        z_values = np.array(z_values)
    if not isinstance(energy_values, np.ndarray):
        energy_values = np.array(energy_values)
        
    # 移除无效值
    mask = ~(np.isnan(z_values) | np.isnan(energy_values) | 
             np.isinf(z_values) | np.isinf(energy_values))
    z_values = z_values[mask]
    energy_values = energy_values[mask]
    
    if len(z_values) < 3 or len(energy_values) < 3:
        print("数据点不足，无法进行拟合")
        return None, None, None
        
    if fit_type == 'morse':
        def morse_potential(z, D, alpha, z0):
            """Morse势能函数"""
            return D * (np.exp(-2*alpha*(z-z0)) - 2*np.exp(-alpha*(z-z0)))
        
        # 初始参数估计
        z0_guess = z_values[np.argmin(energy_values)]  # 平衡距离
        D_guess = np.max(energy_values) - np.min(energy_values)  # 势阱深度
        alpha_guess = 1.0  # 控制势阱宽度的参数
        
        try:
            # 使用scipy的curve_fit进行拟合
            params, pcov = curve_fit(morse_potential, z_values, energy_values, 
                                   p0=[D_guess, alpha_guess, z0_guess],
                                   bounds=([0, 0, 0], [np.inf, np.inf, np.inf]))
            
            # 计算拟合曲线
            fitted_curve = morse_potential(z_values, *params)
            
            # 计算R²值
            r2 = r2_score(energy_values, fitted_curve)
            
            # 计算参数的不确定性
            perr = np.sqrt(np.diag(pcov))
            
            return fitted_curve, {'params': params, 'errors': perr}, r2
            
        except Exception as e:
            print(f"Morse势能函数拟合失败: {str(e)}")
            return None, None, None

