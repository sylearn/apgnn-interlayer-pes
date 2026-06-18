import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from matplotlib.ticker import MaxNLocator
import matplotlib as mpl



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

# 设置全局绘图样式 - 学术发表级别
plt.rcParams.update({
    'font.family': 'Arial',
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

# 设置颜色方案
COLORS = {
    'primary': '#1f77b4',        # 蓝色
    'secondary': '#ff7f0e',      # 橙色
    'highlight': '#d62728',      # 红色
    'accent': '#2ca02c',         # 绿色
    'neutral': '#7f7f7f',        # 灰色
    'background': '#f2f2f2'      # 浅灰色背景
}

class DataFilter:
    """数据筛选和可视化类"""
    
    def __init__(self, input_pt, output_pt, energy_threshold=200, dz_range=(2.0, 5.0), plot_dir='result/data_filter'):
        """
        初始化数据筛选器
        
        参数:
            input_pt: 输入pt文件路径
            output_pt: 输出pt文件路径
            energy_threshold: 能量阈值（meV/Å²）
            dz_range: dz范围，格式为(min, max)
            plot_dir: 绘图保存目录
            
        """
        self.input_pt = input_pt
        self.output_pt = output_pt
        self.energy_threshold = energy_threshold
        self.dz_range = dz_range
        self.plot_dir = plot_dir
        
        # 创建保存目录及子文件夹
        os.makedirs(plot_dir, exist_ok=True)
        self.dist_dir = os.path.join(plot_dir, 'distribution')  # 分布图子目录
        self.dz_dir = os.path.join(plot_dir, 'dz_energy')      # dz-energy图子目录
        os.makedirs(self.dist_dir, exist_ok=True)
        os.makedirs(self.dz_dir, exist_ok=True)
        
        # 存储筛选结果
        self.keep_indices = []
        self.filtered_dataset = None
        self.filter_stats = {
            'material': [],
            'original_count': [],
            'filtered_count': [],
            'max_energy_before': [],
            'max_energy_after': [],
            'removed_layers': []
        }

    def load_dataset(self):
        """加载数据集"""
        print(f"正在加载数据: {self.input_pt}")
        self.dataset = load_data(self.input_pt, device='cpu')
        return self.dataset
    
    def group_by_material(self):
        """按材料对数据进行分组"""
        material_groups = {}
        for i, data in enumerate(self.dataset):
            info = data.info
            if info not in material_groups:
                material_groups[info] = []
            material_groups[info].append(i)
        return material_groups
    
    def filter_data(self):
        """执行数据筛选流程"""
        # 加载数据
        self.load_dataset()
        
        # 按材料分组
        material_groups = self.group_by_material()
        
        # 对每个材料进行处理
        print("\n开始筛选数据...")
        for material, indices in tqdm(material_groups.items()):
            self._filter_material(material, indices)
        
        # 创建新的数据集
        self.filtered_dataset = [self.dataset[i] for i in sorted(self.keep_indices)]
        
        # 保存筛选后的数据集
        torch.save(self.filtered_dataset, self.output_pt)
        
        # 报告筛选结果
        self._report_filter_results()
        
        # 创建总体图表
        self._plot_overall_results()
        
        return self.filtered_dataset
    
    def _filter_material(self, material, indices):
        """筛选单个材料的数据"""
        # 获取该材料的所有数据
        material_data = [self.dataset[i] for i in indices]
        
        # 记录原始数据量和最大能量
        original_count = len(material_data)
        original_max_energy = max(data.y.item() for data in material_data)
        
        # 按dz值对数据进行分组
        dz_groups = self._group_by_dz(indices, material_data)
        
        # 筛选数据
        filtered_indices, removed_layers = self._filter_by_dz_and_energy(dz_groups)
        
        # 更新要保留的数据索引
        self.keep_indices.extend(filtered_indices)
        
        # 记录筛选后的统计信息
        self._update_stats(material, indices, filtered_indices, original_count, original_max_energy, removed_layers)
        
        # 创建材料的可视化图表
        self._create_material_plots(material, indices, filtered_indices, material_data, removed_layers)
    
    def _group_by_dz(self, indices, material_data):
        """按dz值对数据进行分组"""
        dz_groups = {}
        for idx, data in zip(indices, material_data):
            dz = round(data.dz.item(), 6)  # 使用round避免浮点数精度问题
            if dz not in dz_groups:
                dz_groups[dz] = []
            dz_groups[dz].append((idx, data))
        return dz_groups
    
    def _filter_by_dz_and_energy(self, dz_groups):
        """根据dz值和能量阈值筛选数据"""
        filtered_indices = []
        removed_layers = []  # 记录被删除的层
        
        # 对dz值排序
        sorted_dz = sorted(dz_groups.keys())
        
        for dz in sorted_dz:
            layer_data = dz_groups[dz]
            
            # 检查该层是否在筛选范围内
            if dz < self.dz_range[0] or dz > self.dz_range[1]:
                # 范围外的数据全部保留
                filtered_indices.extend([idx for idx, _ in layer_data])
                continue
            
            # 检查该层的最大能量
            layer_max_energy = max(data.y.item() for _, data in layer_data)
            
            # 如果该层最大能量超过阈值，记录并跳过（不保留该层数据）
            if layer_max_energy > self.energy_threshold:
                removed_layers.append(f"{dz:.3f}Å ({layer_max_energy:.1f}meV/Å²)")
                continue
            
            # 如果该层能量都在阈值内，保留该层所有数据
            filtered_indices.extend([idx for idx, _ in layer_data])
        
        return filtered_indices, removed_layers
    
    def _update_stats(self, material, indices, filtered_indices, original_count, original_max_energy, removed_layers):
        """更新筛选统计信息"""
        filtered_count = len(filtered_indices)
        filtered_max_energy = max(self.dataset[i].y.item() for i in filtered_indices) if filtered_indices else 0
        
        self.filter_stats['material'].append(material)
        self.filter_stats['original_count'].append(original_count)
        self.filter_stats['filtered_count'].append(filtered_count)
        self.filter_stats['max_energy_before'].append(original_max_energy)
        self.filter_stats['max_energy_after'].append(filtered_max_energy)
        self.filter_stats['removed_layers'].append('; '.join(removed_layers))
    
    def _create_material_plots(self, material, indices, filtered_indices, material_data, removed_layers):
        """为单个材料创建可视化图表"""
        self._plot_energy_distribution(material, indices, filtered_indices)
        self._plot_dz_energy_relation(material, material_data, removed_layers)
    
    def _plot_energy_distribution(self, material, indices, filtered_indices):
        """绘制能量分布对比图"""
        energies_before = [self.dataset[i].y.item() for i in indices]
        energies_after = [self.dataset[i].y.item() for i in filtered_indices]
        
        fig, axs = plt.subplots(1, 2, figsize=(12, 6), facecolor='white')
        
        # 筛选前的分布
        ax1 = axs[0]
        sns.histplot(data=energies_before, bins=30, kde=True, color=COLORS['primary'], ax=ax1)
        ax1.set_title(f'{material}\nBefore Filtering', fontweight='bold')
        ax1.set_xlabel('Energy (meV/Å²)')
        ax1.set_ylabel('Count')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # 筛选后的分布
        ax2 = axs[1]
        sns.histplot(data=energies_after, bins=30, kde=True, color=COLORS['accent'], ax=ax2)
        ax2.set_title(f'{material}\nAfter Filtering', fontweight='bold')
        ax2.set_xlabel('Energy (meV/Å²)')
        ax2.set_ylabel('Count')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # 确保y轴刻度是整数
        for ax in axs:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.dist_dir, f'{material}_energy_distribution.png'))
        plt.close()
    
    def _plot_dz_energy_relation(self, material, material_data, removed_layers):
        """绘制dz-energy关系图"""
        fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
        
        dz_values = [data.dz.item() for data in material_data]
        energy_values = [data.y.item() for data in material_data]
        
        # 散点图 - 使用渐变色表示能量大小
        sc = ax.scatter(dz_values, energy_values, c=energy_values, cmap='viridis', 
                   alpha=0.7, s=50, edgecolor='w', linewidth=0.5)
        
        # 添加颜色条
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label('Energy (meV/Å²)', rotation=270, labelpad=20)
        
        # 标记被删除的层
        removed_dz = set(float(layer.split('Å')[0]) for layer in removed_layers)
        for dz in removed_dz:
            ax.axvline(x=dz, color=COLORS['highlight'], linestyle='--', linewidth=2, 
                      alpha=0.7, label='Removed Layer' if dz == list(removed_dz)[0] else "")
        
        # 添加能量阈值线
        ax.axhline(y=self.energy_threshold, color=COLORS['highlight'], linestyle='-', linewidth=2,
                  label=f'Threshold: {self.energy_threshold} meV/Å²')
        
        # 标记dz筛选范围
        ax.axvspan(self.dz_range[0], self.dz_range[1], alpha=0.1, color='gray', label='dz Filter Range')
        
        # 设置轴标签和标题
        ax.set_xlabel('Layer Distance (Å)')
        ax.set_ylabel('Energy (meV/Å²)')
        ax.set_title(f'{material} - Energy vs Layer Distance', fontweight='bold')
        
        # 优化图例
        ax.legend(frameon=True, framealpha=0.9, loc='upper right')#, title='Legend')
        
        # 优化网格线
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # 优化边框
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.dz_dir, f'{material}_dz_energy.png'))
        plt.close()
    
    def _report_filter_results(self):
        """输出筛选结果并保存统计信息"""
        print("\n" + "="*50)
        print("数据筛选完成!")
        print("-"*50)
        print(f"原始数据量: {len(self.dataset)}")
        print(f"筛选后数据量: {len(self.filtered_dataset)}")
        print(f"删除数据量: {len(self.dataset) - len(self.filtered_dataset)}")
        print(f"删除比例: {(len(self.dataset) - len(self.filtered_dataset)) / len(self.dataset) * 100:.2f}%")
        print("="*50)
        
        # 保存详细的筛选统计信息
        stats_df = pd.DataFrame(self.filter_stats)
        stats_df['removed_count'] = stats_df['original_count'] - stats_df['filtered_count']
        stats_df['removed_percentage'] = (stats_df['removed_count'] / stats_df['original_count'] * 100).round(2)
        stats_df.to_csv(os.path.join(self.plot_dir, 'filter_statistics.csv'), index=False)
        
        # 创建一个更漂亮的统计信息表格可视化
        self._create_stats_summary_plot(stats_df)
    
    def _create_stats_summary_plot(self, stats_df):
        """创建统计信息的可视化摘要"""
        # 只选择部分列进行可视化
        plot_df = stats_df[['material', 'original_count', 'filtered_count', 'removed_percentage']]
        
        # 按移除百分比排序
        plot_df = plot_df.sort_values('removed_percentage', ascending=False)
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, max(6, len(plot_df) * 0.5)), facecolor='white')
        
        # 创建条形图
        materials = plot_df['material']
        y_pos = np.arange(len(materials))
        
        # 绘制原始数据量和筛选后数据量的条形图
        ax.barh(y_pos, plot_df['original_count'], height=0.4, color=COLORS['primary'], alpha=0.7, label='Original Count')
        ax.barh(y_pos, plot_df['filtered_count'], height=0.4, color=COLORS['accent'], alpha=0.9, label='Filtered Count')
        
        # 在每个条形的末端添加移除百分比文本
        for i, (_, row) in enumerate(plot_df.iterrows()):
            ax.text(row['original_count'] + 5, i, f"{row['removed_percentage']}%", 
                   va='center', color=COLORS['highlight'], fontweight='bold')
        
        # 设置y轴标签
        ax.set_yticks(y_pos)
        ax.set_yticklabels(materials)
        
        # 设置标题和标签
        ax.set_title('Data Filtering Statistics by Material', fontweight='bold')
        ax.set_xlabel('Sample Count')
        
        # 添加图例
        ax.legend(loc='upper right')
        
        # 优化边框
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        
        plt.tight_layout()
        # 保存到主目录，因为这是摘要统计图
        plt.savefig(os.path.join(self.plot_dir, 'filtering_statistics_summary.png'))
        plt.close()
    
    def _plot_overall_results(self):
        """绘制整体能量分布对比图"""
        all_energies_before = [data.y.item() for data in self.dataset]
        all_energies_after = [data.y.item() for data in self.filtered_dataset]
        
        fig, axs = plt.subplots(1, 2, figsize=(14, 7), facecolor='white')
        
        # 筛选前的分布
        ax1 = axs[0]
        sns.histplot(data=all_energies_before, bins=50, kde=True, color=COLORS['primary'], 
                    line_kws={'linewidth': 2}, ax=ax1)
        ax1.set_title('All Materials\nBefore Filtering', fontweight='bold')
        ax1.set_xlabel('Energy (meV/Å²)')
        ax1.set_ylabel('Count')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # 添加阈值线
        if max(all_energies_before) > self.energy_threshold:
            ax1.axvline(x=self.energy_threshold, color=COLORS['highlight'], linestyle='--', 
                       linewidth=2, label=f'Threshold: {self.energy_threshold} meV/Å²')
            ax1.legend()
        
        # 筛选后的分布
        ax2 = axs[1]
        sns.histplot(data=all_energies_after, bins=50, kde=True, color=COLORS['accent'], 
                    line_kws={'linewidth': 2}, ax=ax2)
        ax2.set_title('All Materials\nAfter Filtering', fontweight='bold')
        ax2.set_xlabel('Energy (meV/Å²)')
        ax2.set_ylabel('Count')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # 确保两个子图使用相同的y轴范围以便于比较
        max_count = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
        ax1.set_ylim(0, max_count)
        ax2.set_ylim(0, max_count)
        
        # 添加筛选信息文本框
        filtered_percentage = ((len(self.dataset) - len(self.filtered_dataset)) / len(self.dataset) * 100)
        
        info_text = (
            f"Original samples: {len(self.dataset)}\n"
            f"Filtered samples: {len(self.filtered_dataset)}\n"
            f"Removed samples: {len(self.dataset) - len(self.filtered_dataset)} ({filtered_percentage:.1f}%)\n"
            f"Energy threshold: {self.energy_threshold} meV/Å²\n"
            f"Layer distance range: {self.dz_range[0]}-{self.dz_range[1]} Å"
        )
        
        # 添加文本框
        plt.figtext(0.5, 0.01, info_text, ha="center", fontsize=12, 
                   bbox={"facecolor":"lightgray", "alpha":0.5, "pad":5})
        
        plt.tight_layout(rect=[0, 0.1, 1, 0.98])  # 调整布局，为底部文本框留空间
        # 保存到分布图目录
        plt.savefig(os.path.join(self.dist_dir, 'overall_energy_distribution.png'))
        # 同时在主目录保存一份以方便查看
        plt.savefig(os.path.join(self.plot_dir, 'overall_energy_distribution.png'))
        plt.close()

def filter_high_energy_data(input_pt, output_pt, energy_threshold=200, dz_range=(2.0, 5.0), plot_dir='result/data_filter'):
    """
    筛选高能量数据的主函数
    
    参数:
        input_pt: 输入pt文件路径
        output_pt: 输出pt文件路径
        energy_threshold: 能量阈值（meV/Å²）
        dz_range: dz范围，格式为(min, max)
        plot_dir: 绘图保存目录
    """
    # 创建数据筛选器实例并执行筛选
    data_filter = DataFilter(
        input_pt=input_pt,
        output_pt=output_pt,
        energy_threshold=energy_threshold,
        dz_range=dz_range,
        plot_dir=plot_dir
    )
    
    # 执行筛选流程
    filtered_dataset = data_filter.filter_data()
    
    return filtered_dataset

if __name__ == "__main__":
    #run_id
    import time
    run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    print(f"run_id: {run_id}")
    # 设置输入输出路径
    input_files = [
        "data/merged_train.pt",
        "data/merged_test.pt"
    ]
    
    # 处理每个数据集
    for input_pt in input_files:
        if os.path.exists(input_pt):
            # 生成输出文件名
            base_name = os.path.splitext(os.path.basename(input_pt))[0]
            output_pt = f"data/{base_name}_filtered.pt"
            
            print(f"\n处理数据集: {input_pt}")
            filter_high_energy_data(
                input_pt=input_pt,
                output_pt=output_pt,
                energy_threshold=500,  # 能量阈值设为500meV/Å²
                dz_range=(2.0, 5.0),   # dz范围为2.0~5.0
                plot_dir=f'result/data_filter/{run_id}/{base_name}'
            )
        else:
            print(f"文件不存在: {input_pt}") 