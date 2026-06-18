"""
迁移学习结果分析脚本

用于读取保存的实验数据，进行二次分析和可视化
可以在不重新训练的情况下生成自定义图表和统计分析
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List

class TransferLearningAnalyzer:
    """迁移学习结果分析器"""
    
    def __init__(self, result_dir: str):
        """
        初始化分析器
        
        参数:
            result_dir: 结果目录路径，如 'result/transfer/20250105_123456_abcd1234'
        """
        self.result_dir = result_dir
        self.data_dir = os.path.join(result_dir, 'data')
        self.comparison_dir = os.path.join(result_dir, 'comparison')
        
        # 检查目录是否存在
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"数据目录不存在: {self.data_dir}")
        
        # 加载数据
        self.load_data()
    
    def load_data(self):
        """加载所有数据文件"""
        print("📂 加载实验数据...")
        
        # 加载配置
        config_file = os.path.join(self.data_dir, 'experiment_config.json')
        if os.path.exists(config_file):
            with open(config_file, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            print(f"✅ 配置文件加载成功")
        else:
            self.config = {}
            print(f"⚠️ 配置文件不存在")
        
        # 加载结果数据
        self.results_pretrained = pd.read_csv(
            os.path.join(self.data_dir, 'results_pretrained.csv')
        )
        self.results_random = pd.read_csv(
            os.path.join(self.data_dir, 'results_random.csv')
        )
        print(f"✅ 结果数据加载成功")
        
        # 加载对比数据
        comparison_file = os.path.join(self.data_dir, 'material_wise_comparison.csv')
        if os.path.exists(comparison_file):
            self.material_comparison = pd.read_csv(comparison_file)
            print(f"✅ 材料对比数据加载成功")
        else:
            self.material_comparison = None
            print(f"⚠️ 材料对比数据不存在")
        
        # 加载统计数据
        stats_file = os.path.join(self.data_dir, 'comparison_statistics.csv')
        if os.path.exists(stats_file):
            self.statistics = pd.read_csv(stats_file)
            print(f"✅ 统计数据加载成功")
        else:
            self.statistics = None
            print(f"⚠️ 统计数据不存在")
        
        print(f"\n📊 数据概览:")
        print(f"  - 预训练模型材料数: {len(self.results_pretrained)}")
        print(f"  - 随机初始化材料数: {len(self.results_random)}")
    
    def print_summary(self):
        """打印实验摘要"""
        print("\n" + "="*60)
        print("📊 实验摘要")
        print("="*60)
        
        if self.config:
            print(f"运行ID: {self.config.get('run_id', 'N/A')}")
            print(f"训练模型: {self.config.get('train_model_id', 'N/A')}")
            print(f"数据文件: {self.config.get('data_file', 'N/A')}")
            print(f"随机种子: {self.config.get('seed', 'N/A')}")
        
        if self.statistics is not None:
            print("\n统计对比:")
            for _, row in self.statistics.iterrows():
                print(f"  {row['metric']}: "
                      f"预训练={row['pretrained_mean']:.4f}±{row['pretrained_std']:.4f}, "
                      f"随机={row['random_mean']:.4f}±{row['random_std']:.4f}, "
                      f"改善={row['improvement_%']:.2f}%")
        
        print("="*60)
    
    def plot_improvement_distribution(self, save_path: str = None):
        """
        绘制改善百分比的分布图
        
        参数:
            save_path: 保存路径，如果为None则不保存
        """
        if self.material_comparison is None:
            print("⚠️ 材料对比数据不存在，无法绘制")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Improvement Distribution Across Materials', 
                     fontsize=16, fontweight='bold')
        
        metrics = [
            ('loss_improvement_%', 'Loss Improvement (%)'),
            ('r2_improvement_%', 'R² Improvement (%)'),
            ('mae_improvement_%', 'MAE Improvement (%)'),
            ('rmse_improvement_%', 'RMSE Improvement (%)')
        ]
        
        for idx, (metric, label) in enumerate(metrics):
            row = idx // 2
            col = idx % 2
            ax = axes[row, col]
            
            # 获取数据
            data = self.material_comparison[metric].dropna()
            
            # 绘制直方图
            ax.hist(data, bins=15, alpha=0.7, color='skyblue', edgecolor='black')
            
            # 添加均值线
            mean_val = data.mean()
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_val:.2f}%')
            
            # 添加零线
            ax.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
            
            ax.set_xlabel(label, fontsize=12)
            ax.set_ylabel('Count', fontsize=12)
            ax.set_title(label, fontsize=13, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
            print(f"✅ 改善分布图已保存至: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_material_ranking(self, metric: str = 'loss_improvement_%', 
                             top_n: int = 10, save_path: str = None):
        """
        绘制材料改善排名图
        
        参数:
            metric: 排序指标
            top_n: 显示前N名和后N名
            save_path: 保存路径
        """
        if self.material_comparison is None:
            print("⚠️ 材料对比数据不存在，无法绘制")
            return
        
        # 按指标排序
        df_sorted = self.material_comparison.sort_values(metric, ascending=False)
        
        # 获取前N名和后N名
        top_materials = df_sorted.head(top_n)
        bottom_materials = df_sorted.tail(top_n)
        
        # 合并
        selected_materials = pd.concat([top_materials, bottom_materials])
        
        # 绘图
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = ['green' if x > 0 else 'red' for x in selected_materials[metric]]
        bars = ax.barh(range(len(selected_materials)), selected_materials[metric], 
                      color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_yticks(range(len(selected_materials)))
        ax.set_yticklabels(selected_materials['info'], fontsize=10)
        ax.set_xlabel(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_title(f'Material Ranking by {metric.replace("_", " ").title()}\n'
                    f'(Top {top_n} and Bottom {top_n})', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # 添加零线
        ax.axvline(0, color='black', linestyle='-', linewidth=1)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
            print(f"✅ 材料排名图已保存至: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_convergence_comparison(self, material_info: str, save_path: str = None):
        """
        对比单个材料的训练收敛曲线
        
        参数:
            material_info: 材料名称
            save_path: 保存路径
        """
        # 加载训练历史
        pretrained_file = os.path.join(
            self.data_dir, f'loss_history_{material_info}_pretrained.csv'
        )
        random_file = os.path.join(
            self.data_dir, f'loss_history_{material_info}_random.csv'
        )
        
        if not os.path.exists(pretrained_file) or not os.path.exists(random_file):
            print(f"⚠️ 找不到材料 {material_info} 的训练历史文件")
            return
        
        pretrained_history = pd.read_csv(pretrained_file)
        random_history = pd.read_csv(random_file)
        
        # 绘图
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Convergence Comparison: {material_info}', 
                     fontsize=14, fontweight='bold')
        
        # 训练损失
        axes[0].plot(pretrained_history['epoch'], pretrained_history['train_loss'], 
                    label='Pretrained', linewidth=2, marker='o', markersize=3)
        axes[0].plot(random_history['epoch'], random_history['train_loss'], 
                    label='Random Init', linewidth=2, marker='s', markersize=3)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Train Loss', fontsize=12)
        axes[0].set_title('Training Loss', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 测试损失
        axes[1].plot(pretrained_history['epoch'], pretrained_history['test_loss'], 
                    label='Pretrained', linewidth=2, marker='o', markersize=3)
        axes[1].plot(random_history['epoch'], random_history['test_loss'], 
                    label='Random Init', linewidth=2, marker='s', markersize=3)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Test Loss', fontsize=12)
        axes[1].set_title('Test Loss', fontsize=13, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ 收敛对比图已保存至: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def export_latex_table(self, save_path: str = None):
        """
        导出LaTeX格式的对比表格
        
        参数:
            save_path: 保存路径
        """
        if self.statistics is None:
            print("⚠️ 统计数据不存在，无法导出")
            return
        
        latex_str = self.statistics.to_latex(
            index=False,
            float_format="%.4f",
            caption="Transfer Learning Performance Comparison",
            label="tab:tl_comparison"
        )
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(latex_str)
            print(f"✅ LaTeX表格已保存至: {save_path}")
        else:
            print(latex_str)
        
        return latex_str


# 使用示例
if __name__ == "__main__":
    # 指定结果目录
    result_dir = "result/transfer/20250105_123456_abcd1234"  # 替换为实际的运行ID
    
    # 如果目录不存在，尝试找最新的
    if not os.path.exists(result_dir):
        transfer_dir = "result/transfer"
        if os.path.exists(transfer_dir):
            runs = [d for d in os.listdir(transfer_dir) 
                   if os.path.isdir(os.path.join(transfer_dir, d))]
            if runs:
                latest_run = sorted(runs)[-1]
                result_dir = os.path.join(transfer_dir, latest_run)
                print(f"📁 使用最新实验: {latest_run}")
    
    # 创建分析器
    try:
        analyzer = TransferLearningAnalyzer(result_dir)
        
        # 打印摘要
        analyzer.print_summary()
        
        # 创建输出文件夹
        analysis_dir = os.path.join(result_dir, 'analysis')
        os.makedirs(analysis_dir, exist_ok=True)
        
        # 绘制改善分布图
        analyzer.plot_improvement_distribution(
            save_path=os.path.join(analysis_dir, 'improvement_distribution.png')
        )
        
        # 绘制材料排名图
        analyzer.plot_material_ranking(
            metric='loss_improvement_%',
            top_n=10,
            save_path=os.path.join(analysis_dir, 'material_ranking_loss.png')
        )
        
        # 对比单个材料的收敛曲线（示例）
        # 获取第一个材料
        if len(analyzer.results_pretrained) > 0:
            first_material = analyzer.results_pretrained.iloc[0]['info']
            analyzer.plot_convergence_comparison(
                material_info=first_material,
                save_path=os.path.join(analysis_dir, f'convergence_{first_material}.png')
            )
        
        # 导出LaTeX表格
        analyzer.export_latex_table(
            save_path=os.path.join(analysis_dir, 'comparison_table.tex')
        )
        
        print(f"\n✅ 分析完成！结果保存在: {analysis_dir}")
        
    except FileNotFoundError as e:
        print(f"❌ 错误: {e}")
        print("请确保指定了正确的结果目录")

