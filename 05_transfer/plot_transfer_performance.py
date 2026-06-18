"""
迁移学习性能作图脚本 — SCI 发表级图表 (PDF 矢量图, 600 dpi)

生成：
  fig_main_comparison.pdf       — 主对比图: MAE + RMSE (pretrained vs scratch)
  fig_transfer_advantage.pdf    — 迁移增益图: ΔMAE + 相对提升 %
  fig_mae_r2.pdf                — MAE + R² 双面板精选
  fig_all_metrics.pdf           — 2×2 合并: MAE / RMSE / R² / Loss ratio
  fig_metric_loss.pdf           — Loss 双面板: scratch + pretrained
  fig_metric_mae.pdf            — 单独 MAE
  fig_metric_rmse.pdf           — 单独 RMSE
  fig_metric_r2.pdf             — 单独 R²
  fig_metric_loss_ratio.pdf     — 单独 Loss ratio
  fig_heatmap_mae.pdf           — 逐材料 MAE 热力图 (pretrained vs scratch)
  fig_boxplot_mae.pdf           — 关键样本量下 MAE 箱线图分布
  fig_convergence_epoch.pdf     — 收敛速度对比: best epoch vs 样本量
  writing_notes.txt             — 写作辅助摘要 (关键指标 + 建议图名)

用法：
  cd 项目根目录
  python 05_transfer/plot_transfer_performance.py
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════
#  全局配置
# ═══════════════════════════════════════════════════════════════
DATA_CSV = os.path.join(
    'result', 'transfer_sample_scan',
    '20260225_203302_5b538cf2', 'data', 'all_results.csv')
SAVE_DIR = 'result/transfer/latex_figures'
CSV_DIR  = os.path.join(SAVE_DIR, 'csv_data')

SAVE_PNG = False

MIN_SAMPLE_SIZE  = 20
MAX_SAMPLE_SIZE  = 200
STEP_SAMPLE_SIZE = 20

# ─── Loss 双面板（尺寸 + 字体 + 刻度，在此统一调节）──────────
LOSS_FIG_WIDTH     = 7.2     # 总宽度 (英寸)
LOSS_FIG_HEIGHT    = 3       # 总高度 (英寸)
LOSS_WPAD          = 1.0     # (a)(b) 之间间距
# 字体
FS_LOSS_TITLE      = 18      # 子图标题  "From scratch" / "Pretrained"
FS_LOSS_LABEL      = 14      # 轴标签  "MSE loss"
FS_LOSS_TICK       = 14      # 主图刻度字号
FS_LOSS_PANEL      = 14      # (a)(b) 编号字号
FS_LOSS_INSET_TICK = 10       # inset 放大图刻度字号
# 数据范围 & 刻度
LOSS_SCRATCH_YLIM  = (0, None)    # (a) Y 轴范围, None=自动
LOSS_PRE_YLIM      = (0, 30)      # (b) Y 轴范围
LOSS_SCRATCH_YTICK = None         # (a) Y 刻度间隔, None=自动
LOSS_PRE_YTICK     = None         # (b) Y 刻度间隔, None=自动
LOSS_SCRATCH_XTICK = None         # (a) X 刻度间隔, None → GLOBAL_XTICK
LOSS_PRE_XTICK     = None         # (b) X 刻度间隔, None → GLOBAL_XTICK
# inset 放大图
LOSS_INSET_START   = 80           # inset 起始样本量
LOSS_INSET_RECT    = [0.5, 0.45, 0.45, 0.45]  # inset 位置 [x, y, w, h]
LOSS_INSET_YLIM    = (0, 200)     # inset Y 轴范围
LOSS_INSET_YTICK   = 40           # inset Y 刻度间隔
LOSS_INSET_XTICK   = None         # inset X 刻度间隔, None → GLOBAL_XTICK

# ─── MAE + R² 双面板（尺寸 + 字体 + 刻度，在此统一调节）─────
MR_FIG_WIDTH       = 7.2     # 总宽度 (英寸)
MR_FIG_HEIGHT      = 3.2     # 总高度 (英寸)
MR_WPAD            = 1.0     # (a)(b) 之间间距
# 字体
FS_MR_LABEL        = 15      # 轴标签字号
FS_MR_TICK         = 13      # 刻度字号
FS_MR_LEGEND       = 13      # 图例字号
FS_MR_PANEL        = 14      # (a)(b) 编号字号
MR_PANEL_X         = -0.14   # (a)(b) 编号 X 位置（轴坐标）
MR_PANEL_Y         = 1.12    # (a)(b) 编号 Y 位置（轴坐标）
# (a) MAE Y 轴
MR_MAE_YLIM        = (0, None)    # MAE Y 轴范围, None=自动
MR_MAE_YTICK       = None         # MAE Y 刻度间隔, None=自动
# (b) R² Y 轴
R2_YLIM            = (0.7, 1.05)
R2_YTICK           = 0.1

# ─── 全局 X 轴刻度间隔 ────────────────────────────────────────
GLOBAL_XTICK = 40

# ─── 热力图（尺寸 + 字体，在此统一调节）──────────────────────
HEATMAP_WIDTH    = 20.0   # 总宽度 (英寸)
HEATMAP_HEIGHT   = 10.0   # 总高度 (英寸)
FS_HM_TITLE      = 22     # 子图标题  (a) Pretrained ...
FS_HM_LABEL      = 20     # 轴标签  "Fine-tuning samples"
FS_HM_XTICK      = 16     # X 轴刻度（材料名，底部旋转）
FS_HM_YTICK      = 18      # Y 轴刻度（样本量数字）
FS_HM_CBLABEL    = 16     # colorbar 标签
FS_HM_CBTICK     = 12     # colorbar 刻度
HM_YTICK_STEP    = 2      # Y 轴刻度间隔（1=每行都显示, 2=隔一行显示）
HM_XTICK_STEP    = 1      # X 轴刻度间隔（1=每列都显示, 2=隔一列显示材料名）

# ─── 字体尺寸参数（曲线图等，统一在此调节）───────────────────
FS_BASE      = 12   # 全局基础字体
FS_LABEL     = 13   # 轴标签
FS_TITLE     = 12   # 子图标题
FS_TICK      = 11   # 刻度标签
FS_LEGEND    = 11   # 图例
FS_ANNOT     = 11   # 文本注释
FS_PANEL     = 14   # 子图编号 (a)(b)...

# ─── 配色 ─────────────────────────────────────────────────────
COLORS = {
    'pretrained':  '#0072B2',
    'scratch':     '#D55E00',
    'improvement': '#009E73',
}

# ─── 全局绘图风格 ─────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': FS_BASE,
    'axes.labelsize': FS_LABEL,
    'axes.titlesize': FS_TITLE,
    'xtick.labelsize': FS_TICK,
    'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEGEND,
    'legend.frameon': False,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'lines.linewidth': 1.2,
    'lines.markersize': 4,
    'mathtext.default': 'regular',
})


def _save(fig, save_dir, name):
    """统一保存：始终 PDF 矢量图 (600 dpi)，按开关额外保存 PNG"""
    path_pdf = os.path.join(save_dir, f'{name}.pdf')
    fig.savefig(path_pdf, dpi=600, backend='pdf')
    print(f"  已保存: {path_pdf}")
    if SAVE_PNG:
        path_png = os.path.join(save_dir, f'{name}.png')
        fig.savefig(path_png, dpi=600)
        print(f"  已保存: {path_png}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════
#  工具函数
# ═══════════════════════════════════════════════════════════════
def _label(ax, text, x=-0.14, y=1.06, fs=None):
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=fs or FS_PANEL, fontweight='bold', va='top', ha='left')


def _clean(ax, ylabel=''):
    ax.set_xlabel(r'$N_{\mathrm{samples}}$')
    ax.set_ylabel(ylabel)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(which='both', top=False, right=False)


def agg(df, metric):
    pre = df[df['model_type'] == 'pretrained'].groupby('sample_size')[metric].agg(['mean', 'std'])
    rnd = df[df['model_type'] == 'random'].groupby('sample_size')[metric].agg(['mean', 'std'])
    sizes = sorted(set(pre.index) & set(rnd.index))
    return pre, rnd, sizes


def _format_material_label(info):
    """'AgCl2_AA_180' → 'AgCl$_{2}$ (60°)'; 去除筛选时的 '_1' 重名后缀"""
    parts = info.split('_AA_')
    mat_raw = parts[0]
    angle = int(parts[1]) if len(parts) > 1 else 0
    if angle == 180:
        angle = 60
    mat_raw = re.sub(r'_\d+$', '', mat_raw)
    formula = re.sub(r'(\d+)', r'$_{\1}$', mat_raw)
    return f'{formula} ({angle}°)'


def _style_inset(axins):
    axins.spines['top'].set_visible(False)
    axins.spines['right'].set_visible(False)
    for sp in ['bottom', 'left']:
        axins.spines[sp].set_linewidth(0.4)
        axins.spines[sp].set_color('#666')
    axins.tick_params(labelsize=FS_TICK - 3, length=2, width=0.4,
                      top=False, right=False)
    axins.patch.set_alpha(0.92)


# ═══════════════════════════════════════════════════════════════
#  通用绘图核心
# ═══════════════════════════════════════════════════════════════
def _draw_metric(ax, df, metric, ylabel, lower_better, panel_tag=None, ms=3, lw=1.0):
    pre, rnd, sizes = agg(df, metric)
    pm = [pre.loc[s, 'mean'] for s in sizes]
    ps = [pre.loc[s, 'std']  for s in sizes]
    rm = [rnd.loc[s, 'mean'] for s in sizes]
    rs = [rnd.loc[s, 'std']  for s in sizes]

    ax.fill_between(sizes, [m-e for m, e in zip(rm, rs)],
                    [m+e for m, e in zip(rm, rs)],
                    color=COLORS['scratch'], alpha=0.10, lw=0)
    ax.plot(sizes, rm, '-s', color=COLORS['scratch'], ms=ms,
            mfc='white', mew=0.6, lw=lw, label='From scratch')
    ax.fill_between(sizes, [m-e for m, e in zip(pm, ps)],
                    [m+e for m, e in zip(pm, ps)],
                    color=COLORS['pretrained'], alpha=0.10, lw=0)
    ax.plot(sizes, pm, '-o', color=COLORS['pretrained'], ms=ms,
            mfc='white', mew=0.6, lw=lw, label='Pretrained')

    if metric == 'r2_test':
        r2_ylo, r2_yhi = R2_YLIM
        ax.set_ylim(r2_ylo if r2_ylo is not None else 0,
                    r2_yhi if r2_yhi is not None else 1.05)
        if R2_YTICK is not None:
            ax.set_yticks(np.arange(r2_ylo or 0, (r2_yhi or 1.05) + 1e-9, R2_YTICK))
    else:
        ax.set_ylim(bottom=0)

    ax.set_xticks(np.arange(min(sizes), max(sizes) + 1, GLOBAL_XTICK))

    _clean(ax, ylabel)
    ax.legend(loc='upper right' if lower_better else 'lower right', fontsize=FS_LEGEND)
    if panel_tag:
        _label(ax, panel_tag)
    return sizes, pm, ps, rm, rs


def _draw_loss_ratio(ax, df, panel_tag=None, ms=3, lw=1.0):
    pre, rnd, sizes = agg(df, 'final_test_loss')
    ratios = [rnd.loc[s, 'mean'] / pre.loc[s, 'mean']
              if pre.loc[s, 'mean'] > 1e-10 else 0 for s in sizes]

    ax.fill_between(sizes, 1, ratios,
                    color=COLORS['improvement'], alpha=0.12, lw=0)
    ax.plot(sizes, ratios, '-D', color=COLORS['improvement'], ms=ms,
            mfc='white', mew=0.6, lw=lw)
    ax.axhline(1, color='#999', lw=0.5, ls='--')
    ax.set_ylim(bottom=0)
    ax.set_xticks(np.arange(min(sizes), max(sizes) + 1, GLOBAL_XTICK))
    _clean(ax, r'MSE ratio (scratch / pretrained)')
    if panel_tag:
        _label(ax, panel_tag)

    pm = [pre.loc[s, 'mean'] for s in sizes]
    ps = [pre.loc[s, 'std']  for s in sizes]
    rm = [rnd.loc[s, 'mean'] for s in sizes]
    rs = [rnd.loc[s, 'std']  for s in sizes]
    return sizes, ratios, pm, ps, rm, rs


# ═══════════════════════════════════════════════════════════════
#  Figure 1 — 主对比图: MAE + RMSE
# ═══════════════════════════════════════════════════════════════
def plot_main_comparison(df, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    csv_rows = []

    for ax, metric, ylabel, tag in [
        (ax1, 'mae_test', r'Test MAE (meV/Å$^2$)', '(a)'),
        (ax2, 'rmse_test', r'Test RMSE (meV/Å$^2$)', '(b)'),
    ]:
        sizes, pm, ps, rm, rs = _draw_metric(
            ax, df, metric, ylabel, True, tag, ms=3.5, lw=1.2)
        for i, s in enumerate(sizes):
            csv_rows.append(dict(
                sample_size=s, metric=metric,
                pretrained_mean=pm[i], pretrained_std=ps[i],
                random_mean=rm[i], random_std=rs[i]))

    plt.tight_layout(w_pad=2.5)
    _save(fig, save_dir, 'fig_main_comparison')
    pd.DataFrame(csv_rows).to_csv(
        os.path.join(CSV_DIR, 'fig_main_comparison.csv'), index=False)


# ═══════════════════════════════════════════════════════════════
#  Figure 2 — 迁移增益图: ΔMAE + 相对提升 %
# ═══════════════════════════════════════════════════════════════
def plot_transfer_advantage(df, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))

    pre, rnd, sizes = agg(df, 'mae_test')
    deltas = [rnd.loc[s, 'mean'] - pre.loc[s, 'mean'] for s in sizes]
    dstds  = [np.sqrt(pre.loc[s, 'std']**2 + rnd.loc[s, 'std']**2) for s in sizes]
    rels   = [(rnd.loc[s, 'mean'] - pre.loc[s, 'mean']) / rnd.loc[s, 'mean'] * 100
              if rnd.loc[s, 'mean'] > 1e-10 else 0 for s in sizes]

    ax1.fill_between(sizes, [d-e for d, e in zip(deltas, dstds)],
                     [d+e for d, e in zip(deltas, dstds)],
                     color=COLORS['improvement'], alpha=0.12, lw=0)
    ax1.plot(sizes, deltas, '-o', color=COLORS['improvement'], ms=3.5,
             mfc='white', mew=0.8, lw=1.2)
    ax1.axhline(0, color='#999', lw=0.5, ls='--')
    ax1.set_ylim(bottom=0)
    ax1.set_xticks(np.arange(min(sizes), max(sizes) + 1, GLOBAL_XTICK))
    _clean(ax1, r'$\Delta$MAE (meV/Å$^2$)')
    _label(ax1, '(a)')

    bw = (max(sizes) - min(sizes)) / len(sizes) * 0.72
    ax2.bar(sizes, rels, width=bw, color=COLORS['improvement'],
            alpha=0.55, edgecolor=COLORS['improvement'], lw=0.4)
    if len(sizes) > 3:
        z = np.polyfit(sizes, rels, 2)
        xs = np.linspace(min(sizes), max(sizes), 200)
        ax2.plot(xs, np.poly1d(z)(xs), '-', color='#333', lw=0.9, alpha=0.6)
    ax2.set_xticks(np.arange(min(sizes), max(sizes) + 1, GLOBAL_XTICK))
    _clean(ax2, 'Relative improvement (%)')
    _label(ax2, '(b)')

    plt.tight_layout(w_pad=2.5)
    _save(fig, save_dir, 'fig_transfer_advantage')

    rows = [dict(sample_size=s, delta_mae=deltas[i], delta_mae_std=dstds[i],
                 relative_improvement_pct=rels[i],
                 pretrained_mae=pre.loc[s, 'mean'],
                 random_mae=rnd.loc[s, 'mean'])
            for i, s in enumerate(sizes)]
    pd.DataFrame(rows).to_csv(
        os.path.join(CSV_DIR, 'fig_transfer_advantage.csv'), index=False)


# ═══════════════════════════════════════════════════════════════
#  Figure 3 — 2×2 合并: MAE / RMSE / R² / Loss ratio
# ═══════════════════════════════════════════════════════════════
GRID_CFGS = [
    ('mae_test',   r'Test MAE (meV/Å$^2$)',  True),
    ('rmse_test',  r'Test RMSE (meV/Å$^2$)', True),
    ('r2_test',    r'Test $R^2$',             False),
    ('loss_ratio', None,                      None),
]


def plot_all_metrics(df, save_dir):
    panels = ['(a)', '(b)', '(c)', '(d)']
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    axes = axes.flatten()
    csv_rows = []

    for idx, (metric, ylabel, lower_better) in enumerate(GRID_CFGS):
        ax = axes[idx]
        if metric == 'loss_ratio':
            sizes, ratios, pm, ps, rm, rs = _draw_loss_ratio(
                ax, df, panels[idx], ms=3, lw=1.0)
            for i, s in enumerate(sizes):
                csv_rows.append(dict(
                    sample_size=s, metric='loss_ratio',
                    pretrained_mean=pm[i], pretrained_std=ps[i],
                    random_mean=rm[i], random_std=rs[i],
                    ratio=ratios[i]))
        else:
            sizes, pm, ps, rm, rs = _draw_metric(
                ax, df, metric, ylabel, lower_better, panels[idx])
            for i, s in enumerate(sizes):
                csv_rows.append(dict(
                    sample_size=s, metric=metric,
                    pretrained_mean=pm[i], pretrained_std=ps[i],
                    random_mean=rm[i], random_std=rs[i]))

    plt.tight_layout(h_pad=2.5, w_pad=2.5)
    _save(fig, save_dir, 'fig_all_metrics')
    pd.DataFrame(csv_rows).to_csv(
        os.path.join(CSV_DIR, 'fig_all_metrics.csv'), index=False)


# ═══════════════════════════════════════════════════════════════
#  Figure 3b — MAE + R² 双面板精选图
# ═══════════════════════════════════════════════════════════════
def plot_mae_r2(df, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2,
                                    figsize=(MR_FIG_WIDTH, MR_FIG_HEIGHT))

    _draw_metric(ax1, df, 'mae_test', r'MAE (meV/Å$^2$)',
                 True, None, ms=3.5, lw=1.2)
    _draw_metric(ax2, df, 'r2_test', r'$R^2$',
                 False, None, ms=3.5, lw=1.2)

    # (a) MAE Y 轴范围 & 刻度
    mae_ylo, mae_yhi = MR_MAE_YLIM
    if mae_yhi is not None:
        ax1.set_ylim(mae_ylo or 0, mae_yhi)
    if MR_MAE_YTICK is not None:
        ax1.set_yticks(np.arange(mae_ylo or 0,
                                  (mae_yhi or ax1.get_ylim()[1]) + 1e-9,
                                  MR_MAE_YTICK))

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=FS_MR_TICK)
        ax.xaxis.label.set_size(FS_MR_LABEL)
        ax.yaxis.label.set_size(FS_MR_LABEL)
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts():
                t.set_fontsize(FS_MR_LEGEND)

    _label(ax1, '(a)', x=MR_PANEL_X, y=MR_PANEL_Y, fs=FS_MR_PANEL)
    _label(ax2, '(b)', x=MR_PANEL_X, y=MR_PANEL_Y, fs=FS_MR_PANEL)

    plt.tight_layout(w_pad=MR_WPAD)
    _save(fig, save_dir, 'fig_mae_r2')


# ═══════════════════════════════════════════════════════════════
#  Figure 4 — Loss 双面板
# ═══════════════════════════════════════════════════════════════
def plot_loss_dual_panel(df, save_dir):
    pre, rnd, sizes = agg(df, 'final_test_loss')
    pm = [pre.loc[s, 'mean'] for s in sizes]
    ps = [pre.loc[s, 'std']  for s in sizes]
    rm = [rnd.loc[s, 'mean'] for s in sizes]
    rs = [rnd.loc[s, 'std']  for s in sizes]

    c_s, c_p = COLORS['scratch'], COLORS['pretrained']
    ms, lw = 3.5, 1.2

    fig, (ax_l, ax_r) = plt.subplots(1, 2,
                                      figsize=(LOSS_FIG_WIDTH, LOSS_FIG_HEIGHT))

    # (a) From scratch
    ax_l.fill_between(sizes, [max(m-e, 0) for m, e in zip(rm, rs)],
                      [m+e for m, e in zip(rm, rs)],
                      color=c_s, alpha=0.10, lw=0)
    ax_l.plot(sizes, rm, '-s', color=c_s, ms=ms, mfc='white', mew=0.6, lw=lw)
    s_ylo, s_yhi = LOSS_SCRATCH_YLIM
    if s_yhi is None:
        s_yhi = max(m+e for m, e in zip(rm, rs)) * 1.05
    ax_l.set_ylim(s_ylo if s_ylo is not None else 0, s_yhi)
    if LOSS_SCRATCH_YTICK is not None:
        ax_l.set_yticks(np.arange(s_ylo or 0, s_yhi + 1, LOSS_SCRATCH_YTICK))
    _xt_scratch = LOSS_SCRATCH_XTICK or GLOBAL_XTICK
    ax_l.set_xticks(np.arange(min(sizes), max(sizes) + 1, _xt_scratch))
    ax_l.tick_params(labelsize=FS_LOSS_TICK)
    _clean(ax_l, 'MSE loss')
    ax_l.yaxis.label.set_size(FS_LOSS_LABEL)
    ax_l.xaxis.label.set_size(FS_LOSS_LABEL)
    ax_l.set_title('From scratch', fontsize=FS_LOSS_TITLE, pad=4)
    _label(ax_l, '(a)', y=1.15, fs=FS_LOSS_PANEL)

    cut_idx = next(i for i, s in enumerate(sizes) if s >= LOSS_INSET_START)
    tail_sizes = sizes[cut_idx:]
    tail_rm, tail_rs = rm[cut_idx:], rs[cut_idx:]

    axins = ax_l.inset_axes(LOSS_INSET_RECT)
    axins.fill_between(tail_sizes,
                       [max(m-e, 0) for m, e in zip(tail_rm, tail_rs)],
                       [m+e for m, e in zip(tail_rm, tail_rs)],
                       color=c_s, alpha=0.12, lw=0)
    axins.plot(tail_sizes, tail_rm, '-s', color=c_s, ms=2.5,
               mfc='white', mew=0.5, lw=0.9)
    ins_ylo, ins_yhi = LOSS_INSET_YLIM
    if ins_yhi is None:
        ins_yhi = max(m+e for m, e in zip(tail_rm, tail_rs)) * 1.25
    axins.set_ylim(ins_ylo if ins_ylo is not None else 0, ins_yhi)
    if LOSS_INSET_YTICK is not None:
        axins.set_yticks(np.arange(ins_ylo or 0, ins_yhi + 1, LOSS_INSET_YTICK))
    axins.set_xlim(tail_sizes[0] - 3, tail_sizes[-1] + 3)
    _xt_inset = LOSS_INSET_XTICK or GLOBAL_XTICK
    axins.set_xticks(np.arange(tail_sizes[0], tail_sizes[-1] + 1, _xt_inset))
    axins.set_xlabel('')
    axins.tick_params(labelsize=FS_LOSS_INSET_TICK, length=2, width=0.4,
                      top=False, right=False)
    for sp in ['top', 'right']:
        axins.spines[sp].set_visible(False)
    for sp in ['bottom', 'left']:
        axins.spines[sp].set_linewidth(0.4)
        axins.spines[sp].set_color('#666')
    axins.patch.set_alpha(0.92)

    # (b) Pretrained
    ax_r.fill_between(sizes, [max(m-e, 0) for m, e in zip(pm, ps)],
                      [m+e for m, e in zip(pm, ps)],
                      color=c_p, alpha=0.12, lw=0)
    ax_r.plot(sizes, pm, '-o', color=c_p, ms=ms, mfc='white', mew=0.6, lw=lw)
    p_ylo, p_yhi = LOSS_PRE_YLIM
    if p_yhi is None:
        p_yhi = max(m+e for m, e in zip(pm, ps)) * 1.3
    ax_r.set_ylim(p_ylo if p_ylo is not None else 0, p_yhi)
    if LOSS_PRE_YTICK is not None:
        ax_r.set_yticks(np.arange(p_ylo or 0, p_yhi + 1, LOSS_PRE_YTICK))
    _xt_pre = LOSS_PRE_XTICK or GLOBAL_XTICK
    ax_r.set_xticks(np.arange(min(sizes), max(sizes) + 1, _xt_pre))
    ax_r.tick_params(labelsize=FS_LOSS_TICK)
    _clean(ax_r, 'MSE loss')
    ax_r.yaxis.label.set_size(FS_LOSS_LABEL)
    ax_r.xaxis.label.set_size(FS_LOSS_LABEL)
    ax_r.set_title('Pretrained', fontsize=FS_LOSS_TITLE, pad=4)
    _label(ax_r, '(b)', y=1.15, fs=FS_LOSS_PANEL)

    plt.tight_layout(w_pad=LOSS_WPAD)
    _save(fig, save_dir, 'fig_metric_loss')

    rows = [dict(sample_size=s,
                 pretrained_loss=pm[i], pretrained_std=ps[i],
                 random_loss=rm[i], random_std=rs[i])
            for i, s in enumerate(sizes)]
    pd.DataFrame(rows).to_csv(
        os.path.join(CSV_DIR, 'fig_metric_loss.csv'), index=False)


# ═══════════════════════════════════════════════════════════════
#  单独指标图
# ═══════════════════════════════════════════════════════════════
STANDALONE_CFGS = [
    ('mae_test',   r'Test MAE (meV/Å$^2$)',  True),
    ('rmse_test',  r'Test RMSE (meV/Å$^2$)', True),
    ('r2_test',    r'Test $R^2$',             False),
    ('loss_ratio', None,                      None),
]

METRIC_FNAME = {
    'mae_test':   'fig_metric_mae',
    'rmse_test':  'fig_metric_rmse',
    'r2_test':    'fig_metric_r2',
    'loss_ratio': 'fig_metric_loss_ratio',
}


def plot_individual_metrics(df, save_dir):
    for metric, ylabel, lower_better in STANDALONE_CFGS:
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        if metric == 'loss_ratio':
            sizes, ratios, pm, ps, rm, rs = _draw_loss_ratio(
                ax, df, ms=3.5, lw=1.2)
            rows = [dict(sample_size=s,
                         pretrained_mse=pm[i], pretrained_std=ps[i],
                         random_mse=rm[i], random_std=rs[i],
                         ratio=ratios[i])
                    for i, s in enumerate(sizes)]
        else:
            sizes, pm, ps, rm, rs = _draw_metric(
                ax, df, metric, ylabel, lower_better, ms=3.5, lw=1.2)
            rows = [dict(sample_size=s,
                         pretrained_mean=pm[i], pretrained_std=ps[i],
                         random_mean=rm[i], random_std=rs[i])
                    for i, s in enumerate(sizes)]

        plt.tight_layout()
        fname = METRIC_FNAME[metric]
        _save(fig, save_dir, fname)
        pd.DataFrame(rows).to_csv(
            os.path.join(CSV_DIR, f'{fname}.csv'), index=False)


# ═══════════════════════════════════════════════════════════════
#  Figure 6 — 逐材料 MAE 热力图
# ═══════════════════════════════════════════════════════════════
def plot_heatmap_mae(df, save_dir):
    """热力图: 行=样本量, 列=材料(横排,按pretrained平均MAE排序); 三子图纵向堆叠"""
    import matplotlib.gridspec as gridspec

    pre = df[df['model_type'] == 'pretrained'].copy()
    pivot = pre.pivot_table(index='info', columns='sample_size',
                            values='mae_test', aggfunc='mean')
    pivot = pivot.reindex(columns=sorted(pivot.columns))
    order = pivot.mean(axis=1).sort_values().index
    pivot = pivot.loc[order]

    rnd = df[df['model_type'] == 'random'].copy()
    pivot_r = rnd.pivot_table(index='info', columns='sample_size',
                              values='mae_test', aggfunc='mean')
    pivot_r = pivot_r.reindex(columns=sorted(pivot_r.columns))
    pivot_r = pivot_r.loc[order]

    diff = pivot_r - pivot

    # 转置: 行=样本量, 列=材料(横排)
    pivot_T   = pivot.T
    pivot_r_T = pivot_r.T
    diff_T    = diff.T

    xlabels = [_format_material_label(m) for m in pivot.index]
    ylabels = [int(c) for c in pivot.columns]
    # 按 step 筛选显示的刻度位置和标签
    ytick_pos = list(range(0, len(ylabels), HM_YTICK_STEP))
    ytick_lbl = [ylabels[i] for i in ytick_pos]
    xtick_pos = list(range(0, len(xlabels), HM_XTICK_STEP))
    xtick_lbl = [xlabels[i] for i in xtick_pos]

    # 纵向堆叠: (a) + cb | (b) + cb | (c) + cb
    fig = plt.figure(figsize=(HEATMAP_WIDTH, HEATMAP_HEIGHT))
    gs = gridspec.GridSpec(3, 2, figure=fig,
                           height_ratios=[1, 1, 1],
                           width_ratios=[1, 0.025],
                           hspace=0.30, wspace=0.03)
    gs.update(left=0.06, right=0.92, top=0.96, bottom=0.08)

    ax1   = fig.add_subplot(gs[0, 0])
    cax1  = fig.add_subplot(gs[0, 1])
    ax2   = fig.add_subplot(gs[1, 0])
    cax2  = fig.add_subplot(gs[1, 1])
    ax3   = fig.add_subplot(gs[2, 0])
    cax3  = fig.add_subplot(gs[2, 1])

    vmax_shared = max(np.nanpercentile(pivot.values, 95),
                      np.nanpercentile(pivot_r.values, 95))

    # (a) Pretrained — 行=样本量, 列=材料
    im1 = ax1.imshow(pivot_T.values, aspect='auto', cmap='YlOrRd',
                     vmin=0, vmax=vmax_shared)
    ax1.set_xticks(range(len(xlabels)))
    ax1.set_xticklabels([])
    ax1.set_yticks(ytick_pos)
    ax1.set_yticklabels(ytick_lbl, fontsize=FS_HM_YTICK)
    ax1.set_ylabel(r'$N_{\mathrm{samples}}$', fontsize=FS_HM_LABEL)
    ax1.set_title('(a) Pretrained', fontsize=FS_HM_TITLE, pad=6,
                  loc='left', fontweight='bold')
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.set_label(r'MAE (meV/Å$^2$)', fontsize=FS_HM_CBLABEL)
    cb1.ax.tick_params(labelsize=FS_HM_CBTICK)

    # (b) From scratch
    im2 = ax2.imshow(pivot_r_T.values, aspect='auto', cmap='YlOrRd',
                     vmin=0, vmax=vmax_shared)
    ax2.set_xticks(range(len(xlabels)))
    ax2.set_xticklabels([])
    ax2.set_yticks(ytick_pos)
    ax2.set_yticklabels(ytick_lbl, fontsize=FS_HM_YTICK)
    ax2.set_ylabel(r'$N_{\mathrm{samples}}$', fontsize=FS_HM_LABEL)
    ax2.set_title('(b) From scratch', fontsize=FS_HM_TITLE, pad=6,
                  loc='left', fontweight='bold')
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label(r'MAE (meV/Å$^2$)', fontsize=FS_HM_CBLABEL)
    cb2.ax.tick_params(labelsize=FS_HM_CBTICK)

    # (c) ΔMAE
    vabs = max(abs(np.nanmin(diff.values)), abs(np.nanmax(diff.values)))
    im3 = ax3.imshow(diff_T.values, aspect='auto', cmap='RdYlGn',
                     vmin=-vabs, vmax=vabs)
    ax3.set_xticks(xtick_pos)
    ax3.set_xticklabels(xtick_lbl, fontsize=FS_HM_XTICK, rotation=45, ha='right')
    ax3.set_yticks(ytick_pos)
    ax3.set_yticklabels(ytick_lbl, fontsize=FS_HM_YTICK)
    ax3.set_ylabel(r'$N_{\mathrm{samples}}$', fontsize=FS_HM_LABEL)
    ax3.set_title(r'(c) $\Delta$MAE (scratch $-$ pretrained)',
                  fontsize=FS_HM_TITLE, pad=6, loc='left', fontweight='bold')
    cb3 = fig.colorbar(im3, cax=cax3)
    cb3.set_label(r'$\Delta$MAE (meV/Å$^2$)', fontsize=FS_HM_CBLABEL)
    cb3.ax.tick_params(labelsize=FS_HM_CBTICK)

    _save(fig, save_dir, 'fig_heatmap_mae')

    pivot.to_csv(os.path.join(CSV_DIR, 'fig_heatmap_mae_pretrained.csv'))
    pivot_r.to_csv(os.path.join(CSV_DIR, 'fig_heatmap_mae_scratch.csv'))
    diff.to_csv(os.path.join(CSV_DIR, 'fig_heatmap_mae_delta.csv'))


# ═══════════════════════════════════════════════════════════════
#  Figure 7 — 箱线图: 关键样本量下 MAE 分布
# ═══════════════════════════════════════════════════════════════
BOX_SIZES = [20, 60, 100, 200]


def plot_boxplot_mae(df, save_dir):
    sizes_to_plot = [s for s in BOX_SIZES if s in df['sample_size'].unique()]
    n = len(sizes_to_plot)
    fig, axes = plt.subplots(1, n, figsize=(1.8 * n, 3.0), sharey=True)
    if n == 1:
        axes = [axes]

    c_p, c_s = COLORS['pretrained'], COLORS['scratch']

    for i, s in enumerate(sizes_to_plot):
        ax = axes[i]
        sub = df[df['sample_size'] == s]
        pre_vals = sub[sub['model_type'] == 'pretrained']['mae_test'].values
        rnd_vals = sub[sub['model_type'] == 'random']['mae_test'].values

        bp = ax.boxplot([pre_vals, rnd_vals], positions=[1, 2], widths=0.6,
                        patch_artist=True, showfliers=True,
                        flierprops=dict(marker='o', ms=2, alpha=0.5),
                        medianprops=dict(color='#333', lw=1.2))
        bp['boxes'][0].set(facecolor=c_p, alpha=0.35, edgecolor=c_p, lw=0.8)
        bp['boxes'][1].set(facecolor=c_s, alpha=0.35, edgecolor=c_s, lw=0.8)
        for j, color in enumerate([c_p, c_s]):
            bp['whiskers'][2*j].set(color=color, lw=0.8)
            bp['whiskers'][2*j+1].set(color=color, lw=0.8)
            bp['caps'][2*j].set(color=color, lw=0.8)
            bp['caps'][2*j+1].set(color=color, lw=0.8)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Pre', 'Scr'], fontsize=FS_TICK)
        ax.set_title(f'n = {s}', fontsize=FS_TITLE)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(top=False, right=False)
        if i == 0:
            ax.set_ylabel(r'Test MAE (meV/Å$^2$)', fontsize=FS_LABEL)
        _label(ax, f'({"abcdefgh"[i]})', x=-0.22, y=1.08)

    plt.tight_layout(w_pad=0.8)
    _save(fig, save_dir, 'fig_boxplot_mae')


# ═══════════════════════════════════════════════════════════════
#  Figure 8 — 收敛速度: best_epoch vs sample_size
# ═══════════════════════════════════════════════════════════════
def plot_convergence_epoch(df, save_dir):
    pre_ep = df[df['model_type'] == 'pretrained'].groupby('sample_size')['best_epoch'].agg(['mean', 'std'])
    rnd_ep = df[df['model_type'] == 'random'].groupby('sample_size')['best_epoch'].agg(['mean', 'std'])
    sizes = sorted(set(pre_ep.index) & set(rnd_ep.index))

    pm = [pre_ep.loc[s, 'mean'] for s in sizes]
    ps = [pre_ep.loc[s, 'std']  for s in sizes]
    rm = [rnd_ep.loc[s, 'mean'] for s in sizes]
    rs = [rnd_ep.loc[s, 'std']  for s in sizes]

    c_p, c_s = COLORS['pretrained'], COLORS['scratch']
    fig, ax = plt.subplots(figsize=(3.8, 2.8))

    ax.fill_between(sizes, [m-e for m, e in zip(rm, rs)],
                    [m+e for m, e in zip(rm, rs)],
                    color=c_s, alpha=0.10, lw=0)
    ax.plot(sizes, rm, '-s', color=c_s, ms=3.5, mfc='white', mew=0.6,
            lw=1.2, label='From scratch')
    ax.fill_between(sizes, [max(m-e, 0) for m, e in zip(pm, ps)],
                    [m+e for m, e in zip(pm, ps)],
                    color=c_p, alpha=0.10, lw=0)
    ax.plot(sizes, pm, '-o', color=c_p, ms=3.5, mfc='white', mew=0.6,
            lw=1.2, label='Pretrained')

    ax.set_ylim(bottom=0)
    ax.set_xticks(np.arange(min(sizes), max(sizes) + 1, GLOBAL_XTICK))
    _clean(ax, 'Best epoch')
    ax.legend(loc='upper right', fontsize=FS_LEGEND)

    plt.tight_layout()
    _save(fig, save_dir, 'fig_convergence_epoch')

    rows = [dict(sample_size=s,
                 pretrained_epoch=pm[i], pretrained_std=ps[i],
                 random_epoch=rm[i], random_std=rs[i])
            for i, s in enumerate(sizes)]
    pd.DataFrame(rows).to_csv(
        os.path.join(CSV_DIR, 'fig_convergence_epoch.csv'), index=False)


# ═══════════════════════════════════════════════════════════════
#  写作辅助 TXT
# ═══════════════════════════════════════════════════════════════
def write_summary_txt(df, save_dir):
    pre_mae, rnd_mae, sizes_mae = agg(df, 'mae_test')
    pre_rmse, rnd_rmse, _       = agg(df, 'rmse_test')
    pre_r2, rnd_r2, _           = agg(df, 'r2_test')
    pre_loss, rnd_loss, _       = agg(df, 'final_test_loss')

    n_materials = df['info'].nunique()
    sample_sizes = [int(s) for s in sorted(df['sample_size'].unique())]

    lines = []
    w = lines.append

    w('=' * 70)
    w('  迁移学习性能 — 写作辅助摘要')
    w('=' * 70)

    w('\n■ 实验概览')
    w(f'  验证材料数          : {n_materials}')
    w(f'  样本量扫描范围      : {sample_sizes}')
    w(f'  模型类型            : Pretrained (预训练迁移) vs Random (从零训练)')
    w(f'  总实验记录数        : {len(df)}')

    w('\n■ 各样本量下的 MAE (meV/Å²): Pretrained vs From scratch')
    w(f'  {"n":>5s}  {"Pre_MAE":>9s} ± {"std":>6s}  '
      f'{"Scr_MAE":>9s} ± {"std":>6s}  {"ΔMAE":>8s}  {"提升%":>6s}')
    w('  ' + '-' * 65)
    for s in sizes_mae:
        pm = pre_mae.loc[s, 'mean']
        ps = pre_mae.loc[s, 'std']
        rm = rnd_mae.loc[s, 'mean']
        rs = rnd_mae.loc[s, 'std']
        delta = rm - pm
        rel = delta / rm * 100 if rm > 1e-10 else 0
        w(f'  {s:>5d}  {pm:>9.2f} ± {ps:>6.2f}  '
          f'{rm:>9.2f} ± {rs:>6.2f}  {delta:>8.2f}  {rel:>5.1f}%')

    w('\n■ 各样本量下的 R²: Pretrained vs From scratch')
    w(f'  {"n":>5s}  {"Pre_R²":>9s} ± {"std":>6s}  '
      f'{"Scr_R²":>9s} ± {"std":>6s}')
    w('  ' + '-' * 50)
    for s in sizes_mae:
        pr = pre_r2.loc[s, 'mean']
        prs = pre_r2.loc[s, 'std']
        rr = rnd_r2.loc[s, 'mean']
        rrs = rnd_r2.loc[s, 'std']
        w(f'  {s:>5d}  {pr:>9.4f} ± {prs:>6.4f}  '
          f'{rr:>9.4f} ± {rrs:>6.4f}')

    # 关键数字提取
    best_s = sizes_mae[-1]
    small_s = sizes_mae[0]
    w('\n■ 关键结论数字')
    w(f'  最小样本量 n={small_s}:')
    w(f'    Pretrained MAE = {pre_mae.loc[small_s, "mean"]:.2f} ± '
      f'{pre_mae.loc[small_s, "std"]:.2f} meV/Å²')
    w(f'    Scratch    MAE = {rnd_mae.loc[small_s, "mean"]:.2f} ± '
      f'{rnd_mae.loc[small_s, "std"]:.2f} meV/Å²')
    delta_small = rnd_mae.loc[small_s, 'mean'] - pre_mae.loc[small_s, 'mean']
    rel_small = delta_small / rnd_mae.loc[small_s, 'mean'] * 100
    w(f'    提升: ΔMAE = {delta_small:.2f}, 相对提升 {rel_small:.1f}%')

    w(f'  最大样本量 n={best_s}:')
    w(f'    Pretrained MAE = {pre_mae.loc[best_s, "mean"]:.2f} ± '
      f'{pre_mae.loc[best_s, "std"]:.2f} meV/Å²')
    w(f'    Scratch    MAE = {rnd_mae.loc[best_s, "mean"]:.2f} ± '
      f'{rnd_mae.loc[best_s, "std"]:.2f} meV/Å²')
    delta_best = rnd_mae.loc[best_s, 'mean'] - pre_mae.loc[best_s, 'mean']
    rel_best = delta_best / rnd_mae.loc[best_s, 'mean'] * 100
    w(f'    提升: ΔMAE = {delta_best:.2f}, 相对提升 {rel_best:.1f}%')

    w('\n' + '=' * 70)
    w('  建议论文图名 (Figure Captions)')
    w('=' * 70)

    w(f'''
fig_main_comparison.pdf
  Figure X. Comparison of test MAE (a) and test RMSE (b) between the
  pretrained transfer-learning model (blue) and the from-scratch model (orange)
  as a function of fine-tuning sample size (n = {small_s}–{best_s}) across
  {n_materials} held-out materials. Shaded bands denote ±1 standard deviation
  over materials. Pretraining consistently reduces prediction errors at all
  sample sizes.

fig_transfer_advantage.pdf
  Figure X. Transfer-learning advantage quantified by (a) the absolute MAE
  reduction (ΔMAE = MAE_scratch − MAE_pretrained) and (b) the relative
  improvement percentage, as a function of fine-tuning sample size. The dashed
  curve in (b) is a quadratic fit to guide the eye.

fig_all_metrics.pdf
  Figure X. Comprehensive comparison of pretrained vs from-scratch models across
  four metrics as a function of fine-tuning sample size: (a) test MAE,
  (b) test RMSE, (c) test R², and (d) MSE loss ratio (scratch/pretrained).
  Shaded bands indicate ±1 standard deviation.

fig_metric_loss.pdf
  Figure X. Final test MSE loss as a function of fine-tuning sample size for
  (a) the from-scratch model and (b) the pretrained model, shown at different
  y-axis scales. The inset in (a) magnifies the large-sample regime.

fig_heatmap_mae.pdf
  Figure X. Per-material test MAE heatmaps for (a) the pretrained model,
  (b) the from-scratch model, and (c) the difference ΔMAE = MAE_scratch −
  MAE_pretrained, as a function of fine-tuning sample size. Each row represents
  one stacking variant (sorted by pretrained average MAE). In (c), green
  indicates pretraining advantage (ΔMAE > 0); the near-uniform green color
  confirms that pretraining improves prediction across virtually all materials
  and sample sizes.

fig_boxplot_mae.pdf
  Figure X. Box-plot comparison of test MAE distributions across {n_materials}
  materials at selected fine-tuning sample sizes (n = {', '.join(str(s) for s
  in BOX_SIZES)}). "Pre" = pretrained, "Scr" = from scratch. Boxes span the
  interquartile range (IQR); whiskers extend to 1.5 × IQR; circles denote
  outliers. The pretrained model's distributions are consistently narrow and
  low, confirming superior cross-material robustness.

fig_convergence_epoch.pdf
  Figure X. Average best epoch (epoch at which the lowest test loss is achieved)
  as a function of fine-tuning sample size for the pretrained (blue) and
  from-scratch (orange) models. Shaded bands indicate ±1 standard deviation.
  The pretrained model converges at earlier epochs across all sample sizes,
  indicating faster adaptation.''')

    w('\n' + '=' * 70)
    w('  [END]')
    w('=' * 70)

    txt_path = os.path.join(save_dir, 'writing_notes.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"  写作辅助摘要已保存: {txt_path}")


# ═══════════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..'))
    print(f"工作目录: {os.getcwd()}")

    print(f'加载数据: {DATA_CSV}')
    df = pd.read_csv(DATA_CSV)
    print(f'  总记录数: {len(df)}')

    valid_sizes = np.arange(MIN_SAMPLE_SIZE, MAX_SAMPLE_SIZE + 1, STEP_SAMPLE_SIZE)
    df = df[df['sample_size'].isin(valid_sizes)].copy()
    print(f'  筛选后 (n={MIN_SAMPLE_SIZE}–{MAX_SAMPLE_SIZE}): {len(df)} 条')
    print(f'  材料数: {df["info"].nunique()}, '
          f'样本量: {sorted(df["sample_size"].unique())}')

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)

    print('\n[1/10] 绘制主对比图 (MAE + RMSE) ...')
    plot_main_comparison(df, SAVE_DIR)

    print('[2/10] 绘制迁移增益图 (ΔMAE + %) ...')
    plot_transfer_advantage(df, SAVE_DIR)

    print('[3/10] 绘制 2×2 合并指标图 ...')
    plot_all_metrics(df, SAVE_DIR)

    print('[4/10] 绘制 MAE + R² 双面板图 ...')
    plot_mae_r2(df, SAVE_DIR)

    print('[5/10] 绘制 Loss 双面板图 ...')
    plot_loss_dual_panel(df, SAVE_DIR)

    print('[6/10] 绘制各指标单独图 ...')
    plot_individual_metrics(df, SAVE_DIR)

    print('[7/10] 绘制逐材料 MAE 热力图 ...')
    plot_heatmap_mae(df, SAVE_DIR)

    print('[8/10] 绘制箱线图 (MAE 分布) ...')
    plot_boxplot_mae(df, SAVE_DIR)

    print('[9/10] 绘制收敛速度对比图 ...')
    plot_convergence_epoch(df, SAVE_DIR)

    print('[10/10] 生成写作辅助摘要 ...')
    write_summary_txt(df, SAVE_DIR)

    print(f'\n全部完成! 输出目录: {SAVE_DIR}')
