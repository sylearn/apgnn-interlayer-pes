"""
训练性能作图脚本 — SCI 发表级图表 (PDF 矢量图, 600 dpi)

生成：
  fig_training_performance.pdf  — 合并主图 (parity + MAE-R² + CDF)
  fig_parity.pdf                — 单独 parity plot (Train / Test)
  fig_loss_curve.pdf            — 训练/测试 MSE 损失曲线
  fig_mae_r2.pdf                — 单独 MAE vs R²
  fig_error_cdf.pdf             — 单独误差 CDF
  fig_material_mae_bar.pdf      — 各材料 MAE 条形图
  fig_best_worst_parity.pdf     — 最佳/最差材料 parity 对比
  fig_pes_<material>_dz<x>.pdf  — 每个材料的 PES 对比
  writing_notes.txt             — 写作辅助摘要 (关键指标 + 建议图名)

用法：
  cd 项目根目录
  python 04_training/plot_training_performance.py
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import ScalarFormatter, MultipleLocator
from matplotlib.colors import PowerNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, binary_erosion
from sklearn.metrics import r2_score

# ═══════════════════════════════════════════════════════════════
#  全局配置
# ═══════════════════════════════════════════════════════════════
RESULTS_CSV = 'result/training/20250512_144934_ebdc5ee9/results_200.csv'
LOSS_CSV    = 'result/training/20250512_144934_ebdc5ee9/loss/loss.csv'
SAVE_DIR    = 'result/training/20250512_144934_ebdc5ee9/latex_figures'

SAVE_PNG = False          # 额外保存 PNG 开关
SHOW_CONTOUR = False      # 等高线开关
SHOW_LOSS_INSET = True    # loss 曲线 inset 放大图开关

TRAIN_RATIO = 0.8         # 与训练脚本一致
SPLIT_SEED  = 42          # 与训练脚本一致

# ─── 字体尺寸参数（统一在此调节）─────────────────────────────
FS_BASE      = 12   # 全局基础字体
FS_LABEL     = 20   # 轴标签
FS_TITLE     = 20   # 子图标题
FS_TICK      = 18   # 刻度标签
FS_LEGEND    = 12   # 图例
FS_ANNOT_AB  = 15   # (a)(b) parity 图内统计注释字号 ← 单独控制
FS_ANNOT_CD  = 18   # (c)(d) MAE-R² / CDF 图内标注字号 ← 单独控制
FS_PANEL     = 14   # 子图编号 (a)(b)...

# ─── 散点/密度图大小参数 ──────────────────────────────────────
HEXBIN_GRID  = 40   # (a)(b) hexbin 格子数，越大越精细
SC_SIZE_C    = 80   # (c) MAE-R² 散点大小（matplotlib s 单位）

# ─── fig_loss_curve（Loss 曲线，独立控制字号/刻度/尺寸/线条）───
LOSS_FIG_WIDTH     = 4       # 图宽 (英寸)
LOSS_FIG_HEIGHT    = 3       # 图高 (英寸)
FS_LOSS_LABEL      = 16      # 轴标签 (Epoch, MSE loss)
FS_LOSS_TICK       = 13      # 主图刻度字号
FS_LOSS_LEGEND     = 14      # 图例字号
FS_LOSS_LR_ANNOT   = 12      # LR decay 标注字号
FS_LOSS_INSET_TICK = 10      # inset 放大图刻度字号
LOSS_INSET_XTICK   = 20      # inset X 轴主刻度间隔
# LR decay 竖线样式
#   ls 可选: '-' 实线, '--' 虚线, ':' 点线, '-.' 点划线,
#            (0,(5,2)) 自定义 dash, (0,(1,3)) 疏点线 等
LOSS_LR_LS         = ':'     # LR decay 主图竖线线型
LOSS_LR_LW         = 2       # LR decay 主图竖线线宽
LOSS_LR_ALPHA      = 1.0     # LR decay 主图竖线透明度 (0~1)
LOSS_LR_INSET_LS   = ':'     # LR decay inset 竖线线型
LOSS_LR_INSET_LW   = 1      # LR decay inset 竖线线宽
LOSS_LR_INSET_ALPHA = 1.0    # LR decay inset 竖线透明度
# 主曲线样式
LOSS_MAIN_LW       = 1.3     # Train/Test 主线线宽
# 填充透明度
LOSS_FILL_ALPHA     = 0.08   # 主图半透明填充
LOSS_INSET_FILL_ALPHA = 0.05 # inset gap 填充透明度

PES_MATERIALS = [
    #{'info': 'Bi2Se3_AA_0', 'label': r'$Bi_2Se_3\;(0^\circ)$', 'dz': 2.5}, #
    #{'info': 'Bi2Se3_AA_180', 'label': r'$Bi_2Se_3\;(60^\circ)$', 'dz': 2.5},
    #{'info': 'TaS2_AA_0', 'label': r'TaS$_2$(0^\circ)$', 'dz': 3}, #
    #{'info': 'TaS2_AA_180',   'label': r'TaS$_2$(60^\circ)$',       'dz': 3},
    #{'info': 'PtS2_AA_0', 'label': r'PtS$_2$(0^\circ)$', 'dz': 3}, #
    #{'info': 'PtS2_AA_180',   'label': r'PtS$_2$(60^\circ)$', 'dz': 3},
]

# ─── 全局绘图风格 ──────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': FS_BASE,
    'axes.labelsize': FS_LABEL,
    'axes.titlesize': FS_TITLE,
    'xtick.labelsize': FS_TICK,
    'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEGEND,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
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
#  数据加载与指标计算
# ═══════════════════════════════════════════════════════════════
def load_data(csv_path):
    print(f"加载数据: {csv_path}")
    df = pd.read_csv(csv_path)
    n_stacking = df['info'].nunique()
    n_material = df['info'].apply(lambda x: x.rsplit('_AA_', 1)[0]).nunique()
    print(f"  样本数: {len(df)},  材料数: {n_material},  堆叠结构数: {n_stacking}")
    return df


def split_train_test(df, ratio=TRAIN_RATIO, seed=SPLIT_SEED):
    """复现训练时的 train/test 随机划分，返回布尔掩码 (True=train)"""
    n = len(df)
    train_size = int(n * ratio)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    mask = np.zeros(n, dtype=bool)
    mask[perm[:train_size]] = True
    print(f"  Train/Test 划分: {mask.sum():,} / {(~mask).sum():,}")
    return mask


def compute_per_material_stats(df):
    records = []
    for info, g in df.groupby('info'):
        p, t = g['predict'].values, g['true'].values
        records.append({
            'info': info,
            'material': info.rsplit('_AA_', 1)[0],
            'mae': np.mean(np.abs(p - t)),
            'rmse': np.sqrt(np.mean((p - t)**2)),
            'r2': r2_score(t, p) if len(t) > 1 else np.nan,
            'n_samples': len(t),
            'energy_range': t.max() - t.min(),
        })
    return pd.DataFrame(records).sort_values('mae')


# ═══════════════════════════════════════════════════════════════
#  单独子图绘制函数
# ═══════════════════════════════════════════════════════════════
def _draw_parity_single(ax, true, pred, cmap_name, title, show_ylabel=True):
    """SCI 级 parity plot：hexbin 密度图 + ±MAE 误差带 + y=x 参考线 + 统计框"""
    lims = [-300, 500]
    ticks = np.arange(-200, 501, 200)
    mae = np.mean(np.abs(pred - true))
    r2  = r2_score(true, pred)
    n   = len(true)

    # ── ① hexbin 密度图（对数色阶，清晰展示分布）──────────────
    hb = ax.hexbin(true, pred,
                   gridsize=HEXBIN_GRID,
                   cmap=cmap_name,
                   mincnt=1,
                   bins='log',
                   extent=[lims[0], lims[1], lims[0], lims[1]],
                   linewidths=0.15,
                   rasterized=True,
                   zorder=2)

    # ── ② ±MAE 误差带 ────────────────────────────────────────
    lim_arr = np.array(lims, dtype=float)
    ax.fill_between(lim_arr, lim_arr - mae, lim_arr + mae,
                    alpha=0.12, color='#888888', zorder=1, lw=0)

    # ── ③ y = x 参考线 ───────────────────────────────────────
    ax.plot(lims, lims, color='#222222', lw=1.0, ls='--', alpha=0.80, zorder=4)

    # ── ④ 轴设置 ─────────────────────────────────────────────
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$E_{\mathrm{DFT}}$ (meV/Å$^2$)')
    if show_ylabel:
        ax.set_ylabel(r'$E_{\mathrm{GNN}}$ (meV/Å$^2$)')
    else:
        ax.set_ylabel('')
        ax.tick_params(labelleft=False)
    ax.set_title(title, fontsize=FS_TITLE)

    # ── ⑤ 统计注释框（R² / MAE / N）─────────────────────────
    txt = (f'$R^2$ = {r2:.4f}\n'
           f'MAE = {mae:.2f} meV/Å$^2$\n'
           f'$N$ = {n:,}')
    ax.text(0.05, 0.95, txt, transform=ax.transAxes,
            fontsize=FS_ANNOT_AB, va='top',
            bbox=dict(boxstyle='round,pad=0.35', fc='white', alpha=0.88, lw=0.5))


def _draw_mae_r2(ax, stats):
    """MAE vs R² 散点"""
    sc = ax.scatter(stats['r2'], stats['mae'],
                    c=stats['energy_range'], cmap='viridis',
                    s=SC_SIZE_C, edgecolors='0.3', linewidths=0.4, alpha=0.85, zorder=3)


    ax.set_xlabel(r'$R^2$')
    ax.set_ylabel(r'MAE (meV/Å$^2$)')
    ax.set_xlim(0.75, 1.005)
    ax.set_ylim(0, stats['mae'].max() * 1.15)

    ax.axhline(3.0, color='grey', ls='--', lw=0.6, alpha=0.6)
    ax.text(0.76, 3.15, 'MAE = 3', fontsize=FS_ANNOT_CD, color='grey')
    ax.axvline(0.95, color='grey', ls='--', lw=0.6, alpha=0.6)
    pct = (stats['mae'] < 3).mean() * 100
    # 文字放左下角空白区（数据点稀少处），避免与 colorbar 重叠
    ax.text(0.05, 0.10, f'{pct:.0f}% < 3 meV/Å$^2$',
            transform=ax.transAxes, fontsize=FS_ANNOT_CD, ha='left', color='#555555')


def _draw_cdf(ax, errors):
    """误差 CDF"""
    sorted_err = np.sort(errors)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err) * 100
    ax.plot(sorted_err, cdf, color='#2166AC', lw=1.4)
    ax.set_xlabel(r'Absolute error (meV/Å$^2$)')
    ax.set_ylabel('Cumulative %')
    ax.set_xlim(0, 20); ax.set_ylim(0, 102)

    # 各百分位标注偏移：99% 在右上角，单独往下移避免压线
    offsets = {50: (1.0, -5), 90: (0.5, -15), 99: (0.2, -12)}
    for pct_val, ls in [(50, ':'), (90, '--'), (99, '-.')]:
        thr = np.percentile(errors, pct_val)
        ax.axhline(pct_val, color='grey', ls=ls, lw=0.6, alpha=0.5)
        ax.axvline(thr, color='grey', ls=ls, lw=0.6, alpha=0.5)
        ax.plot(thr, pct_val, 'o', ms=4.5, color='#B2182B', zorder=5)
        dx, dy = offsets[pct_val]
        ax.annotate(f'{pct_val}%: {thr:.1f}',
                    xy=(thr, pct_val), xytext=(thr+dx, pct_val+dy),
                    fontsize=FS_ANNOT_CD, color='#B2182B',
                    arrowprops=dict(arrowstyle='-', color='#B2182B', lw=0.6))


# ═══════════════════════════════════════════════════════════════
#  合并主图 + 各自独立图
# ═══════════════════════════════════════════════════════════════
def plot_main_and_singles(df, stats, save_dir):
    train_mask = split_train_test(df)
    train_true = df.loc[train_mask, 'true'].values
    train_pred = df.loc[train_mask, 'predict'].values
    test_true  = df.loc[~train_mask, 'true'].values
    test_pred  = df.loc[~train_mask, 'predict'].values

    errors = np.abs(df['predict'].values - df['true'].values)

    # ── 合并 1×4 主图（嵌套 GridSpec 保证四图等大，(a)(b) 靠近）──
    # 数学推导（subplot_height = 4.2×0.76 = 3.192"）:
    #   outer unit = 17×0.92/(2.08+1+1+2×0.41) = 15.64/4.90 = 3.192"
    #   inner unit = (2.08×3.192)/(2+0.08)     = 6.639/2.08 = 3.192"
    #   → 四个轴均为 3.192"×3.192" 正方形
    fig = plt.figure(figsize=(17.0, 4.2))
    gs_outer = gridspec.GridSpec(1, 3,
                                 width_ratios=[2.08, 1, 1],
                                 wspace=0.41,
                                 left=0.05, right=0.97, bottom=0.14, top=0.90)
    gs_ab = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0, 0],
                                             wspace=0.08)

    ax_a = fig.add_subplot(gs_ab[0, 0])
    _draw_parity_single(ax_a, train_true, train_pred, 'Blues', 'Train')
    ax_b = fig.add_subplot(gs_ab[0, 1])
    _draw_parity_single(ax_b, test_true, test_pred, 'Reds', 'Test',
                        show_ylabel=False)
    ax_c = fig.add_subplot(gs_outer[0, 1]); _draw_mae_r2(ax_c, stats)
    ax_d = fig.add_subplot(gs_outer[0, 2]); _draw_cdf(ax_d, errors)

    for label, ax in zip(['(a)', '(b)', '(c)', '(d)'],
                          [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.02, 1.06, label, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight='bold', va='bottom', ha='right')

    _save(fig, save_dir, 'fig_training_performance')

    # ── 单独 parity 图: 1×2 并排 ──
    fig_p, (ax_tr, ax_te) = plt.subplots(1, 2, figsize=(7.0, 3.2))
    _draw_parity_single(ax_tr, train_true, train_pred, 'Blues', 'Train')
    _draw_parity_single(ax_te, test_true, test_pred, 'Reds', 'Test')
    fig_p.tight_layout(w_pad=2.5)
    _save(fig_p, save_dir, 'fig_parity')

    # ── 其余单独图 ──
    for draw_fn, args, name in [
        (_draw_mae_r2, (stats,),  'fig_mae_r2'),
        (_draw_cdf,    (errors,), 'fig_error_cdf'),
    ]:
        fig_s, ax_s = plt.subplots(figsize=(3.6, 3.0))
        draw_fn(ax_s, *args)
        fig_s.tight_layout(pad=0.5)
        _save(fig_s, save_dir, name)


# ═══════════════════════════════════════════════════════════════
#  PES 对比 — 每材料一张, 2×2 布局
#  上排: DFT / GNN (共享 colorbar)
#  下排: Difference (居中跨列, 独立 colorbar)
# ═══════════════════════════════════════════════════════════════
def _smooth_nan(zi, sigma):
    """对含 NaN 的网格做高斯平滑，NaN 区域保持 NaN"""
    mask = np.isnan(zi)
    zi_fill = np.where(mask, 0.0, zi)
    weight  = np.where(mask, 0.0, 1.0)
    zi_s = gaussian_filter(zi_fill, sigma=sigma)
    w_s  = gaussian_filter(weight,  sigma=sigma)
    w_s[w_s < 1e-10] = np.nan
    return zi_s / w_s


def _pes_single(df, info_key, label, target_dz, save_dir,
                show_contour=False, n_contours=8, grid_res=250,
                smooth_sigma=2.5):
    """
    单材料 PES 对比图
    smooth_sigma: 高斯平滑强度 (像素单位), 对 DFT 和 GNN 施加相同平滑
    """

    sub = df[(df['info'] == info_key) &
             (np.abs(df['dz'] - target_dz) < 0.01)].copy()
    if len(sub) < 10:
        print(f"  跳过 {info_key}: 数据不足 ({len(sub)} pts)")
        return None

    dx, dy = sub['dx'].values, sub['dy'].values
    e_true, e_pred = sub['true'].values, sub['predict'].values
    e_diff = e_pred - e_true

    # 高分辨率插值网格
    gx_1d = np.linspace(dx.min(), dx.max(), grid_res)
    gy_1d = np.linspace(dy.min(), dy.max(), grid_res)
    gx, gy = np.meshgrid(gx_1d, gy_1d)

    zi_dft  = griddata((dx, dy), e_true, (gx, gy), method='cubic')
    zi_gnn  = griddata((dx, dy), e_pred, (gx, gy), method='cubic')
    zi_diff = griddata((dx, dy), e_diff, (gx, gy), method='cubic')

    # 对 DFT 和 GNN 施加相同高斯平滑 → 视觉一致性
    if smooth_sigma > 0:
        zi_dft  = _smooth_nan(zi_dft,  smooth_sigma)
        zi_gnn  = _smooth_nan(zi_gnn,  smooth_sigma)
        zi_diff = _smooth_nan(zi_diff, smooth_sigma * 1.2)

    # 构建有效数据掩码（去除锯齿边缘: 向内收缩 2 像素）
    valid = ~np.isnan(zi_dft)
    valid_eroded = binary_erosion(valid, iterations=2)
    border_mask = ~valid_eroded
    zi_dft[border_mask]  = np.nan
    zi_gnn[border_mask]  = np.nan
    zi_diff[border_mask] = np.nan

    # 色标范围
    vmin_e = min(np.nanmin(zi_dft), np.nanmin(zi_gnn))
    vmax_e = max(np.nanmax(zi_dft), np.nanmax(zi_gnn))
    diff_valid = zi_diff[~np.isnan(zi_diff)]
    diff_clip  = np.percentile(np.abs(diff_valid), 95)
    diff_lim   = diff_clip * 1.1

    # ── 画布 ──
    fig = plt.figure(figsize=(6.0, 5.4))
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           width_ratios=[1, 1, 0.06],
                           height_ratios=[1, 1],
                           wspace=0.08, hspace=0.32,
                           left=0.08, right=0.88, bottom=0.08, top=0.88)

    ax_dft  = fig.add_subplot(gs[0, 0])
    ax_gnn  = fig.add_subplot(gs[0, 1])
    cax_e   = fig.add_subplot(gs[0, 2])
    ax_diff = fig.add_subplot(gs[1, 0:2])
    cax_d   = fig.add_subplot(gs[1, 2])

    cmap_pes  = 'RdYlBu_r'
    cmap_diff = 'coolwarm'

    # ── 上排: DFT / GNN ──
    for ax, zi, title, is_first in [(ax_dft, zi_dft, 'DFT', True),
                                     (ax_gnn, zi_gnn, 'GNN', False)]:
        im = ax.pcolormesh(gx, gy, zi, cmap=cmap_pes,
                           vmin=vmin_e, vmax=vmax_e,
                           shading='gouraud', rasterized=True)
        if show_contour:
            zi_c = np.where(np.isnan(zi), 0, zi)
            lvls = np.linspace(vmin_e, vmax_e, n_contours + 2)
            cs = ax.contour(gx, gy, zi_c, levels=lvls,
                            colors='k', linewidths=0.3, alpha=0.45)
            ax.clabel(cs, inline=True, fontsize=4.5, fmt='%.1f')

        ax.set_aspect('equal')
        ax.set_facecolor('#f0f0f0')
        ax.set_title(title, fontsize=10, pad=4)
        ax.set_xlabel(r'$d_x$ (Å)')
        if is_first:
            ax.set_ylabel(r'$d_y$ (Å)')
        else:
            ax.set_yticklabels([])

    cb1 = fig.colorbar(im, cax=cax_e)
    cb1.set_label(r'$E_b$ (meV/Å$^2$)', fontsize=9)
    cb1.ax.tick_params(labelsize=7)

    # ── 下排: Difference ──
    im_d = ax_diff.pcolormesh(gx, gy, zi_diff, cmap=cmap_diff,
                               vmin=-diff_lim, vmax=diff_lim,
                               shading='gouraud', rasterized=True)
    if show_contour:
        zi_dc = np.where(np.isnan(zi_diff), 0, zi_diff)
        lvls_d = np.linspace(-diff_lim, diff_lim, n_contours + 2)
        cs_d = ax_diff.contour(gx, gy, zi_dc, levels=lvls_d,
                                colors='k', linewidths=0.3, alpha=0.45)
        ax_diff.clabel(cs_d, inline=True, fontsize=4.5, fmt='%.1f')

    ax_diff.set_aspect('equal')
    ax_diff.set_facecolor('#f0f0f0')
    ax_diff.set_title('Difference (GNN − DFT)', fontsize=10, pad=4)
    ax_diff.set_xlabel(r'$d_x$ (Å)')
    ax_diff.set_ylabel(r'$d_y$ (Å)')

    cb2 = fig.colorbar(im_d, cax=cax_d)
    cb2.set_label(r'$\Delta E$ (meV/Å$^2$)', fontsize=9)
    cb2.ax.tick_params(labelsize=7)

    fig.suptitle(f'{label}  ($d_z$ = {target_dz:.1f} Å)',
                 fontsize=12, fontweight='bold', y=0.96)

    sub_mae  = np.mean(np.abs(e_pred - e_true))
    sub_r2   = r2_score(e_true, e_pred) if len(e_true) > 1 else np.nan
    sub_rmse = np.sqrt(np.mean((e_pred - e_true)**2))

    safe_name = info_key.replace('/', '_')
    _save(fig, save_dir, f'fig_pes_{safe_name}_dz{target_dz:.1f}')

    return {
        'material': info_key,
        'label': label,
        'dz': target_dz,
        'n_points': len(e_true),
        'MAE': sub_mae,
        'R2': sub_r2,
        'RMSE': sub_rmse,
    }


def plot_pes_comparison(df, pes_materials, save_dir):
    all_metrics = []
    for mat in pes_materials:
        print(f"  绘制 {mat['label']} ...")
        metrics = _pes_single(df, info_key=mat['info'], label=mat['label'],
                              target_dz=mat['dz'], save_dir=save_dir,
                              show_contour=SHOW_CONTOUR)
        if metrics is not None:
            all_metrics.append(metrics)

    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        csv_path = os.path.join(save_dir, 'pes_comparison_metrics.csv')
        metrics_df.to_csv(csv_path, index=False, float_format='%.4f')
        print(f"  PES 对比指标已统一保存: {csv_path}")


# ═══════════════════════════════════════════════════════════════
#  各材料 MAE 条形图 — 按材料分组, 棒棒糖图风格
# ═══════════════════════════════════════════════════════════════
def plot_material_bar(stats, save_dir):
    """
    每个材料一行，同材料不同堆叠用不同颜色的点并排。
    采用 lollipop 风格：细线 + 圆点，比柱状图更清爽。
    """
    mat_mean = stats.groupby('material')['mae'].mean().sort_values()
    mat_order = mat_mean.index.tolist()
    n_mats = len(mat_order)

    fig, ax = plt.subplots(figsize=(4.8, max(4.0, n_mats * 0.16 + 1.0)))

    stack_colors = ['#4477AA', '#EE6677', '#228833', '#CCBB44',
                    '#66CCEE', '#AA3377', '#BBBBBB', '#44BB99']

    y = 0
    yticks, ylabels = [], []
    for mat in mat_order:
        sub = stats[stats['material'] == mat].sort_values('mae')
        n_stack = len(sub)
        for j, (_, row) in enumerate(sub.iterrows()):
            c = stack_colors[j % len(stack_colors)]
            ax.plot([0, row['mae']], [y, y], color=c, lw=0.8, alpha=0.6)
            ax.plot(row['mae'], y, 'o', color=c, ms=4, markeredgecolor='0.2',
                    markeredgewidth=0.3, zorder=4)
            y += 1
        yticks.append(y - n_stack/2.0)
        ylabels.append(mat.replace('_1', '').replace('_2', '').replace('_3', ''))
        y += 0.6

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=5.5)
    ax.set_xlabel(r'MAE (meV/Å$^2$)', fontsize=10)
    ax.axvline(3.0, color='#B2182B', ls='--', lw=0.7, alpha=0.6)
    ax.text(3.1, y * 0.01, 'MAE = 3', fontsize=6.5, color='#B2182B', va='bottom')
    ax.set_xlim(0, stats['mae'].max() * 1.12)
    ax.set_ylim(-0.8, y)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.15, lw=0.4)

    _save(fig, save_dir, 'fig_material_mae_bar')


# ═══════════════════════════════════════════════════════════════
#  Loss 曲线 — semi-log 主图 + 可选 inset 放大 plateau
# ═══════════════════════════════════════════════════════════════
C_TRAIN = '#2166AC'
C_TEST  = '#B2182B'
C_LR    = '#888888'


def plot_loss_curve(loss_csv, save_dir, show_inset=SHOW_LOSS_INSET):
    if not os.path.isfile(loss_csv):
        print(f"  跳过 loss 曲线: 文件不存在 {loss_csv}")
        return

    df_loss = pd.read_csv(loss_csv)
    ep = df_loss['epoch'].values
    tr = df_loss['train_loss'].values
    te = df_loss['test_loss'].values

    best_idx   = int(np.argmin(te))
    best_epoch = ep[best_idx]
    best_val   = te[best_idx]

    # LR scheduler trigger: epoch>15 后最大相对降幅
    rel_drops = np.zeros(len(te))
    for i in range(1, len(te)):
        rel_drops[i] = (te[i - 1] - te[i]) / te[i - 1]
    mask_lr = ep > 15
    if mask_lr.any():
        lr_idx   = int(np.where(mask_lr)[0][0] + np.argmax(rel_drops[mask_lr]))
        lr_epoch = ep[lr_idx]
    else:
        lr_epoch = None

    print(f"  Best test: epoch {best_epoch}  MSE={best_val:.2f}  "
          f"RMSE={math.sqrt(best_val):.2f}")

    fig, ax = plt.subplots(figsize=(LOSS_FIG_WIDTH, LOSS_FIG_HEIGHT))

    ax.fill_between(ep, tr, alpha=LOSS_FILL_ALPHA, color=C_TRAIN, zorder=1)
    ax.fill_between(ep, te, alpha=LOSS_FILL_ALPHA, color=C_TEST, zorder=1)

    ax.semilogy(ep, tr, color=C_TRAIN, lw=LOSS_MAIN_LW,
                solid_capstyle='round', label='Train', zorder=3)
    ax.semilogy(ep, te, color=C_TEST, lw=LOSS_MAIN_LW,
                solid_capstyle='round', label='Test', zorder=3)

    if lr_epoch is not None:
        ax.axvline(lr_epoch, color=C_LR,
                   ls=LOSS_LR_LS, lw=LOSS_LR_LW, alpha=LOSS_LR_ALPHA,
                   zorder=2)
        ax.text(lr_epoch + 1.5, ax.get_ylim()[1] * 0.75, 'LR decay',
                fontsize=FS_LOSS_LR_ANNOT, color=C_LR, va='top', ha='left')

    ax.set_xlabel('Epoch', fontsize=FS_LOSS_LABEL)
    ax.set_ylabel('MSE loss', fontsize=FS_LOSS_LABEL)
    ax.tick_params(labelsize=FS_LOSS_TICK)
    ax.set_xlim(0, ep[-1] + 1)
    y_lo = max(te.min() * 0.7, 1)
    y_hi = max(tr.max(), te.max()) * 1.2
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.get_major_formatter().set_scientific(False)
    ax.minorticks_on()
    ax.legend(loc='upper right', frameon=False, fontsize=FS_LOSS_LEGEND,
              borderpad=0.3, handlelength=1.5)

    # inset: 线性 zoom 到 plateau
    if show_inset and lr_epoch is not None:
        ax_in = inset_axes(ax, width='36%', height='33%',
                           loc='center right',
                           bbox_to_anchor=(-0.03, 0.02, 1, 1),
                           bbox_transform=ax.transAxes)
        zs = lr_epoch - 2
        m  = ep >= zs
        ax_in.plot(ep[m], tr[m], color=C_TRAIN, lw=0.8, alpha=0.85)
        ax_in.plot(ep[m], te[m], color=C_TEST,  lw=0.8, alpha=0.85)
        ax_in.fill_between(ep[m], te[m], tr[m],
                           alpha=LOSS_INSET_FILL_ALPHA, color='grey')
        ax_in.axvline(lr_epoch, color=C_LR,
                      ls=LOSS_LR_INSET_LS, lw=LOSS_LR_INSET_LW,
                      alpha=LOSS_LR_INSET_ALPHA)
        ax_in.set_xlim(zs - 1, ep[-1] + 1)
        ax_in.set_ylim(te[m].min() * 0.88, tr[m].max() * 1.06)
        ax_in.tick_params(labelsize=FS_LOSS_INSET_TICK, length=1.8,
                          width=0.35, direction='in', top=True,
                          right=True, pad=2)
        ax_in.xaxis.set_major_locator(MultipleLocator(LOSS_INSET_XTICK))
        for spine in ax_in.spines.values():
            spine.set_linewidth(0.45)
        fig.subplots_adjust(left=0.14, right=0.96, bottom=0.14, top=0.96)
    else:
        fig.tight_layout(pad=0.3)

    _save(fig, save_dir, 'fig_loss_curve')


# ═══════════════════════════════════════════════════════════════
#  保存统计数据
# ═══════════════════════════════════════════════════════════════
def save_stats_csv(stats, save_dir):
    path = os.path.join(save_dir, 'per_material_stats.csv')
    stats.to_csv(path, index=False, float_format='%.4f')
    print(f"  各材料统计已保存: {path}")

    overall = {
        'metric': ['MAE_min', 'MAE_median', 'MAE_mean', 'MAE_max',
                    'RMSE_min', 'RMSE_median', 'RMSE_mean', 'RMSE_max',
                    'R2_min', 'R2_median', 'R2_mean', 'R2_max',
                    'pct_MAE<3', 'pct_MAE<5', 'pct_R2>0.9', 'pct_R2>0.95'],
        'value': [
            stats['mae'].min(), stats['mae'].median(),
            stats['mae'].mean(), stats['mae'].max(),
            stats['rmse'].min(), stats['rmse'].median(),
            stats['rmse'].mean(), stats['rmse'].max(),
            stats['r2'].min(), stats['r2'].median(),
            stats['r2'].mean(), stats['r2'].max(),
            (stats['mae'] < 3).mean()*100, (stats['mae'] < 5).mean()*100,
            (stats['r2'] > 0.9).mean()*100, (stats['r2'] > 0.95).mean()*100,
        ]
    }
    path2 = os.path.join(save_dir, 'overall_stats_summary.csv')
    pd.DataFrame(overall).to_csv(path2, index=False, float_format='%.4f')
    print(f"  总体统计已保存: {path2}")


# ═══════════════════════════════════════════════════════════════
#  最佳 / 最差材料 parity 对比图
# ═══════════════════════════════════════════════════════════════
TOP_N = 5


def plot_best_worst_materials(df, stats, save_dir, top_n=TOP_N):
    best  = stats.head(top_n)
    worst = stats.tail(top_n).iloc[::-1]

    fig, axes = plt.subplots(2, top_n, figsize=(3.0 * top_n, 6.0))

    for col, (_, row) in enumerate(best.iterrows()):
        ax = axes[0, col]
        sub = df[df['info'] == row['info']]
        t, p = sub['true'].values, sub['predict'].values
        ax.scatter(t, p, s=2, alpha=0.4, c='#4477AA',
                   edgecolors='none', rasterized=True)
        lo = min(t.min(), p.min()) - 5
        hi = max(t.max(), p.max()) + 5
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.7, alpha=0.6)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        name = row['info'].replace('_AA_', ' ')
        ax.set_title(name, fontsize=7.5)
        txt = f"MAE={row['mae']:.2f}\n$R^2$={row['r2']:.3f}"
        ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=6.5,
                va='top', bbox=dict(boxstyle='round,pad=0.2',
                                    fc='white', alpha=0.85, lw=0.4))
        if col == 0:
            ax.set_ylabel(r'$E_{\mathrm{GNN}}$ (meV/Å$^2$)')

    for col, (_, row) in enumerate(worst.iterrows()):
        ax = axes[1, col]
        sub = df[df['info'] == row['info']]
        t, p = sub['true'].values, sub['predict'].values
        ax.scatter(t, p, s=2, alpha=0.4, c='#EE6677',
                   edgecolors='none', rasterized=True)
        lo = min(t.min(), p.min()) - 5
        hi = max(t.max(), p.max()) + 5
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.7, alpha=0.6)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        name = row['info'].replace('_AA_', ' ')
        ax.set_title(name, fontsize=7.5)
        txt = f"MAE={row['mae']:.2f}\n$R^2$={row['r2']:.4f}"
        ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=6.5,
                va='top', bbox=dict(boxstyle='round,pad=0.2',
                                    fc='white', alpha=0.85, lw=0.4))
        if col == 0:
            ax.set_ylabel(r'$E_{\mathrm{GNN}}$ (meV/Å$^2$)')

    for ax in axes[1, :]:
        ax.set_xlabel(r'$E_{\mathrm{DFT}}$ (meV/Å$^2$)')

    axes[0, 0].text(-0.25, 0.5, f'Best {top_n}', transform=axes[0, 0].transAxes,
                     fontsize=11, fontweight='bold', va='center', ha='center',
                     rotation=90, color='#4477AA')
    axes[1, 0].text(-0.25, 0.5, f'Worst {top_n}', transform=axes[1, 0].transAxes,
                     fontsize=11, fontweight='bold', va='center', ha='center',
                     rotation=90, color='#EE6677')

    fig.tight_layout(w_pad=1.0, h_pad=2.0)
    _save(fig, save_dir, 'fig_best_worst_parity')


# ═══════════════════════════════════════════════════════════════
#  写作辅助 TXT — 关键指标 + 建议图名
# ═══════════════════════════════════════════════════════════════
def write_summary_txt(df, stats, loss_csv, save_dir, top_n=TOP_N):
    train_mask = split_train_test(df)
    tr_t = df.loc[train_mask, 'true'].values
    tr_p = df.loc[train_mask, 'predict'].values
    te_t = df.loc[~train_mask, 'true'].values
    te_p = df.loc[~train_mask, 'predict'].values
    all_err = np.abs(df['predict'].values - df['true'].values)

    lines = []
    w = lines.append

    w('=' * 70)
    w('  GNN 训练性能 — 写作辅助摘要')
    w('=' * 70)

    # ── 数据集概览 ──
    n_stacking = df['info'].nunique()
    materials = df['info'].apply(lambda x: x.rsplit('_AA_', 1)[0])
    n_material = materials.nunique()
    stacks_per_mat = df.groupby(materials)['info'].nunique()
    n_single = (stacks_per_mat == 1).sum()
    n_double = (stacks_per_mat == 2).sum()
    n_more   = (stacks_per_mat > 2).sum()

    w('\n■ 数据集概览')
    w(f'  总样本数        : {len(df):,}')
    w(f'  材料数          : {n_material}')
    w(f'  堆叠结构数      : {n_stacking}')
    stack_detail = []
    if n_single: stack_detail.append(f'{n_single} 个材料仅 1 种堆叠')
    if n_double: stack_detail.append(f'{n_double} 个材料含 2 种堆叠')
    if n_more:   stack_detail.append(f'{n_more} 个材料含 3+ 种堆叠')
    w(f'  堆叠分布        : {"; ".join(stack_detail)}')
    w(f'  Train / Test    : {train_mask.sum():,} / {(~train_mask).sum():,}'
      f'  (ratio={TRAIN_RATIO})')

    # ── Train 指标 ──
    w('\n■ 训练集 (Train) 指标')
    w(f'  R²   = {r2_score(tr_t, tr_p):.6f}')
    w(f'  MAE  = {np.mean(np.abs(tr_p - tr_t)):.4f} meV/Å²')
    w(f'  RMSE = {np.sqrt(np.mean((tr_p - tr_t)**2)):.4f} meV/Å²')

    # ── Test 指标 ──
    w('\n■ 测试集 (Test) 指标')
    w(f'  R²   = {r2_score(te_t, te_p):.6f}')
    w(f'  MAE  = {np.mean(np.abs(te_p - te_t)):.4f} meV/Å²')
    w(f'  RMSE = {np.sqrt(np.mean((te_p - te_t)**2)):.4f} meV/Å²')

    # ── 误差分位数 ──
    w('\n■ 绝对误差分位数 (全部数据)')
    for q in [50, 90, 95, 99]:
        w(f'  P{q:<3d} = {np.percentile(all_err, q):.4f} meV/Å²')
    w(f'  Max  = {all_err.max():.4f} meV/Å²')

    # ── 各材料汇总 ──
    w(f'\n■ 各材料-堆叠结构汇总 (共 {len(stats)} 个)')
    w(f'  MAE  中位数 = {stats["mae"].median():.4f},  '
      f'均值 = {stats["mae"].mean():.4f},  '
      f'最大 = {stats["mae"].max():.4f} meV/Å²')
    w(f'  R²   中位数 = {stats["r2"].median():.6f},  '
      f'均值 = {stats["r2"].mean():.6f},  '
      f'最小 = {stats["r2"].min():.6f}')
    w(f'  MAE < 3 meV/Å²  : {(stats["mae"] < 3).sum()}/{len(stats)}'
      f'  ({(stats["mae"] < 3).mean()*100:.1f}%)')
    w(f'  R²  > 0.95       : {(stats["r2"] > 0.95).sum()}/{len(stats)}'
      f'  ({(stats["r2"] > 0.95).mean()*100:.1f}%)')

    # ── MAE 最小 Top N ──
    best = stats.head(10)
    w(f'\n■ MAE 最小 Top 10 材料-堆叠结构')
    w(f'  {"排名":<4s}  {"info":<28s}  {"MAE":>8s}  {"RMSE":>8s}  {"R²":>10s}  {"N":>6s}')
    w('  ' + '-' * 72)
    for rank, (_, r) in enumerate(best.iterrows(), 1):
        w(f'  {rank:<4d}  {r["info"]:<28s}  {r["mae"]:>8.4f}  '
          f'{r["rmse"]:>8.4f}  {r["r2"]:>10.6f}  {r["n_samples"]:>6.0f}')

    # ── MAE 最大 Top N ──
    worst = stats.tail(10).iloc[::-1]
    w(f'\n■ MAE 最大 Top 10 材料-堆叠结构')
    w(f'  {"排名":<4s}  {"info":<28s}  {"MAE":>8s}  {"RMSE":>8s}  {"R²":>10s}  {"N":>6s}')
    w('  ' + '-' * 72)
    for rank, (_, r) in enumerate(worst.iterrows(), 1):
        w(f'  {rank:<4d}  {r["info"]:<28s}  {r["mae"]:>8.4f}  '
          f'{r["rmse"]:>8.4f}  {r["r2"]:>10.6f}  {r["n_samples"]:>6.0f}')

    # ── Loss 曲线信息 ──
    w('\n■ Loss 曲线信息')
    if os.path.isfile(loss_csv):
        df_loss = pd.read_csv(loss_csv)
        ep = df_loss['epoch'].values
        tr_l = df_loss['train_loss'].values
        te_l = df_loss['test_loss'].values
        bi = int(np.argmin(te_l))
        w(f'  总 Epoch 数    : {len(ep)}')
        w(f'  初始 Loss      : Train={tr_l[0]:.2f},  Test={te_l[0]:.2f}')
        w(f'  最终 Loss      : Train={tr_l[-1]:.2f},  Test={te_l[-1]:.2f}')
        w(f'  最优 Test Loss : epoch {ep[bi]},  MSE={te_l[bi]:.2f},'
          f'  RMSE={math.sqrt(te_l[bi]):.2f}')
        w(f'  收敛比 (初/末) : Train {tr_l[0]/tr_l[-1]:.1f}x,'
          f'  Test {te_l[0]/te_l[-1]:.1f}x')
    else:
        w('  (loss.csv 不存在，跳过)')

    # ── 建议图名 ──
    w('\n' + '=' * 70)
    w('  建议论文图名 (Figure Captions)')
    w('=' * 70)

    n_total = len(df)
    te_mae = np.mean(np.abs(te_p - te_t))
    te_r2 = r2_score(te_t, te_p)

    w(f'''
fig_training_performance.pdf
  Figure X. Performance evaluation of the GNN model trained on {n_total:,}
  interlayer binding energy data points across {n_material} materials
  ({n_stacking} stacking configurations). (a) Parity plot of the training set;
  (b) parity plot of the test set; (c) per-structure MAE versus R² colored by
  energy range; (d) cumulative distribution function of absolute prediction
  errors.

fig_parity.pdf
  Figure X. Parity plots comparing DFT-calculated and GNN-predicted interlayer
  binding energies for the training set (left, blue) and test set (right, red).
  The dashed line indicates perfect agreement (y = x). The test set achieves
  R² = {te_r2:.4f} and MAE = {te_mae:.2f} meV/Å².

fig_loss_curve.pdf
  Figure X. Evolution of the mean squared error (MSE) loss during GNN training.
  The main panel shows the loss on a logarithmic scale; the inset magnifies the
  plateau region after learning-rate decay.

fig_mae_r2.pdf
  Figure X. Per-structure MAE versus R² for all {n_stacking} bilayer stacking
  configurations ({n_material} materials). Each point represents one stacking
  configuration, colored by
  the energy range of the corresponding potential energy surface. Dashed lines
  mark MAE = 3 meV/Å² and R² = 0.95.

fig_error_cdf.pdf
  Figure X. Cumulative distribution function of absolute prediction errors
  across all data points. Markers indicate the 50th, 90th, and 99th
  percentiles.

fig_material_mae_bar.pdf
  Figure X. MAE distribution for each material. Points within the same material
  correspond to different stacking angles. The dashed line marks the
  3 meV/Å² threshold.

fig_best_worst_parity.pdf
  Figure X. Parity plots for the {top_n} best-predicted (top row, blue) and
  {top_n} worst-predicted (bottom row, red) stacking configurations, ranked by
  MAE. Each subplot shows the DFT versus GNN interlayer binding energy for one
  structure.''')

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
    os.makedirs(SAVE_DIR, exist_ok=True)

    df = load_data(RESULTS_CSV)
    stats = compute_per_material_stats(df)

    pred, true = df['predict'].values, df['true'].values
    print(f"\n{'='*50}")
    print(f"总体指标:")
    print(f"  R²   = {r2_score(true, pred):.4f}")
    print(f"  MAE  = {np.mean(np.abs(pred-true)):.4f} meV/Å²")
    print(f"  RMSE = {np.sqrt(np.mean((pred-true)**2)):.4f} meV/Å²")
    print(f"{'='*50}\n")

    save_stats_csv(stats, SAVE_DIR)

    print("[1/6] 绘制主图 (合并 + 单独) ...")
    plot_main_and_singles(df, stats, SAVE_DIR)

    print("[2/6] 绘制 Loss 曲线 ...")
    plot_loss_curve(LOSS_CSV, SAVE_DIR)

    print("[3/6] 绘制 PES 对比图 ...")
    plot_pes_comparison(df, PES_MATERIALS, SAVE_DIR)

    print("[4/6] 绘制材料 MAE 条形图 ...")
    plot_material_bar(stats, SAVE_DIR)

    print("[5/6] 绘制最佳/最差材料 parity 对比图 ...")
    plot_best_worst_materials(df, stats, SAVE_DIR)

    print("[6/6] 生成写作辅助摘要 ...")
    write_summary_txt(df, stats, LOSS_CSV, SAVE_DIR)

    print("\n全部完成!")
