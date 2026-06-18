"""
DFT-APGNN 验证性能作图脚本 — SCI 发表级图表 (PDF 矢量图, 600 dpi)

合并三类验证比较:
  (A) 能量 vs 层间距 — 高对称点 E(dz) 曲线、parity plot
  (B) 滑移势垒     — corrugation(dz) 曲线、min/max 能量包络
  (C) 2D 势能面    — DFT/APGNN/差值等高线、APGNN 不确定度

生成：
  fig_energy_vs_dz.pdf                 — 高对称点 E(dz): DFT vs APGNN (Morse 拟合)
  fig_energy_parity.pdf                — DFT vs APGNN 全网格 parity plot
  fig_energy_error_vs_dz.pdf           — 预测误差 (MAE/RMSE) vs dz
  fig_barrier_vs_dz.pdf                — 滑移势垒 vs dz
  fig_energy_barrier_combined.pdf      — 2×2 合并图 (能量+势垒, 每行一个角度)
  fig_barrier_envelope.pdf             — min/max 能量包络 vs dz
  fig_pes_{mat}_{stk}_dz{X}p{Y}.pdf   — 2D PES 对比 (每个 dz 切面)
  fig_pes_uncertainty_{mat}_{stk}.pdf  — APGNN 预测不确定度
  writing_notes.txt                    — 写作辅助摘要

用法：
  cd 项目根目录
  python 07_valid/plot_valid_performance.py
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import griddata, RBFInterpolator, UnivariateSpline
from scipy.spatial import Delaunay, cKDTree
from scipy.ndimage import (minimum_filter, maximum_filter,
                            binary_erosion, gaussian_filter)
from scipy.optimize import curve_fit


# ═══════════════════════════════════════════════════════════════
#  全局配置
# ═══════════════════════════════════════════════════════════════

# ─── 随机种子 (确保每次结果完全可复现) ────────────────────────
RANDOM_SEED = 42

# ─── 数据路径 ─────────────────────────────────────────────────
DFT_FILE = os.path.join('result', 'valid',
                        'interlayer_energy_grid_0.5_2_5_0.1.csv')

APGNN_RUN_ID = '20260303_155328_9463cf99'
APGNN_DIR = os.path.join('result', 'pred', APGNN_RUN_ID, 'results')

SAVE_DIR = 'result/valid/latex_figures'
CSV_DIR  = os.path.join(SAVE_DIR, 'csv_data')

SAVE_PNG = False

# ─── 材料与堆叠 ──────────────────────────────────────────────
MATERIAL = 'MoS2'
STACKS   = ['AA_0', 'AA_180']

# ─── 单位换算: meV/Å² → meV/atom ────────────────────────
CELL_AREA = 8.847177521839308   # Å², 单元胞面积
N_ATOMS   = 6                   # 双层 MoS2 单元胞原子数
E_CONV    = CELL_AREA / N_ATOMS # 乘以此因子: meV/Å² → meV/atom

# ─── Energy vs dz ────────────────────────────────────────────
# 按 stack 独立设置 dz 范围; 未列出的 stack 使用 '_default'
DZ_RANGE = {
    'AA_0':    (2.9, 4.8),
    'AA_180':  (2.5, 4.7),
    '_default': (2.5, 4.5),
}
MATCH_TOL = 0.15                # (dx,dy) 网格匹配容差 (Å)

FIT_APGNN    = True               # 对 E(dz) 进行 Morse 拟合
SHOW_APGNN_SIGMA = False          # 是否绘制 APGNN ±σ 不确定度阴影
FIT_METHOD = 'morse'            # 'morse' / 'spline'
FIT_NPTS   = 200

DZ_TICK_MAJOR = 0.4 # 主刻度间隔
DZ_TICK_MINOR = 0.2

# 平衡距离标注偏移 (offset points)
EQ_OFFSETS = {
    'AA_0':   {'DFT': (50, 50),   'APGNN': (-50, 50)},
    'AA_180': {'DFT': (-50, 100), 'APGNN': (50, 80)},
}

# ─── Barrier ─────────────────────────────────────────────────
# dz 范围复用 DZ_RANGE, 无需单独设置
FIT_BARRIER    = True

# ─── 2D PES ──────────────────────────────────────────────────
PES_TASKS = [
    ('MoS2', 'AA_0',   [ 3.0]),
    ('MoS2', 'AA_180', [ 3.0]),
]

PES_SHOW_DIFF = False         # 是否显示第三列差值面板

N_GRID = 150 # 2D PES 网格点数
EXTREMA_NEIGHBORHOOD = 20 # 极值邻域半径（指的是极值点周围被考虑的点数）
EXTREMA_EROSION = 1 # 极值腐蚀半径（指的是极值点周围被腐蚀掉的点数）

INTERP_METHOD = 'cubic'
RBF_KERNEL    = 'thin_plate_spline'
RBF_SMOOTHING = 1.0 # 径向基函数平滑因子
SMOOTH_SIGMA  = 2. # 高斯平滑因子

N_CONTOURF    = 50  # 等高线分级数 (过大会产生摩尔纹)
CONTOUR_LINE  = False # 是否叠加黑色等高线
CONTOUR_STEP  = 5   # 每隔几个 level 画一条等高线 (越大越稀疏)
CONTOUR_LW    = 0.2 # 等高线线宽
CONTOUR_ALPHA = 0.25 # 等高线透明度

# ─── 配色 ────────────────────────────────────────────────────
COLORS = {'DFT': '#2962FF', 'APGNN': '#D50000'}

# ─── 全局字体（曲线图等默认值）──────────────────────────────
FS_BASE      = 12   # 全局基础字体
FS_LABEL     = 13   # 轴标签
FS_TITLE     = 13   # 子图标题
FS_TICK      = 11   # 刻度标签
FS_LEGEND    = 11   # 图例
FS_PANEL     = 13   # 子图编号 (a)(b)...
FS_ANNOT     = 11   # 文本注释（d_eq 标注等）

# ─── fig_energy_barrier_combined（2×2 合并图: 上排=结合能, 下排=势垒）───
CB_FIG_WIDTH       = 7.2     # 总宽度 (英寸)
CB_FIG_HEIGHT_PER  = 3.2     # 每行高度 (英寸)
CB_WSPACE          = 0.08    # 左右列间距 (越小越紧)
CB_HSPACE          = 0.5     # 上下行间距
FS_CB_TITLE        = 16      # 子图标题
FS_CB_LABEL        = 14      # 轴标签
FS_CB_TICK         = 16      # 刻度字号
FS_CB_LEGEND       = 12      # 图例字号
FS_CB_PANEL        = 16      # (a)(b)(c)(d) 编号字号
FS_CB_DEQ          = 10      # d_eq 标注框字号
# Y 轴刻度间隔 (None = matplotlib 自动)
CB_YTICK_A         = None    # (a) 结合能-左
CB_YTICK_B         = None    # (b) 结合能-右
CB_YTICK_C         = None    # (c) 势垒-左
CB_YTICK_D         = None    # (d) 势垒-右
# 平衡距离竖虚线样式
#   ls 可选: '-' 实线, '--' 虚线, ':' 点线, '-.' 点划线,
#            (0,(5,2)) 自定义 dash, (0,(1,3)) 短点线 等
CB_EQ_LS           = ':'     # 平衡距离线型
CB_EQ_LW           = 2       # 平衡距离线宽
CB_EQ_ALPHA        = 0.5     # 平衡距离线透明度
# d_eq 标注框位置 (Axes 坐标, 两个面板独立控制)
#   (x, y) ∈ [0,1]×[0,1], (0,0)=左下, (1,1)=右上
CB_DEQ_POS_A       = (0.80, 0.58)   # (a) 结合能-左 标注位置
CB_DEQ_POS_B       = (0.73, 0.58)   # (b) 结合能-右 标注位置

# ─── fig_pes（2D 势能面对比图）─────────────────────────────
PES_FIG_W2         = 9       # 两列 PES 图宽度 (英寸)
PES_FIG_W3         = 16      # 三列 PES 图宽度 (英寸, 含差值面板)
PES_FIG_H          = 6     # PES 图高度 (英寸)
FS_PES_TITLE       = 18      # 子图标题  "DFT" / "APGNN"
FS_PES_LABEL       = 16      # 轴标签  d_x / d_y
FS_PES_TICK        = 14      # 刻度字号
FS_PES_PANEL       = 16      # (a)(b)(c) 编号字号
FS_PES_CBLABEL     = 13      # colorbar 标签字号
FS_PES_CBTICK      = 11       # colorbar 刻度字号
FS_PES_EXTREMA     = 14       # 极值标注字号
# 极值标注偏移 (offset points, 相对标记点)
#   (dx, dy): 正 dx=右移, 正 dy=上移; 负值反之
PES_EXTREMA_MIN_OFFSET = (0, -8)   # ▼极小值: 默认标注在标记下方
PES_EXTREMA_MAX_OFFSET = (0, -10)  # ▲极大值: 默认标注在标记下方 (防止溢出图外)

# ─── 全局绘图风格 ────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'Arial',
    'font.size':         FS_BASE,
    'axes.labelsize':    FS_LABEL,
    'axes.titlesize':    FS_TITLE,
    'xtick.labelsize':   FS_TICK,
    'ytick.labelsize':   FS_TICK,
    'legend.fontsize':   FS_LEGEND,
    'legend.frameon':    True,
    'legend.edgecolor':  '0.8',
    'figure.dpi':        600,
    'savefig.dpi':       600,
    'savefig.bbox':      'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth':    0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.direction':   'in',
    'ytick.direction':   'in',
    'xtick.top':         True,
    'ytick.right':       True,
    'xtick.major.size':  4,
    'ytick.major.size':  4,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.minor.size':  2,
    'ytick.minor.size':  2,
    'lines.linewidth':   1.2,
    'lines.markersize':  4,
    'mathtext.default':  'regular',
})


# ═══════════════════════════════════════════════════════════════
#  公共工具
# ═══════════════════════════════════════════════════════════════

def _save(fig, save_dir, name):
    path_pdf = os.path.join(save_dir, f'{name}.pdf')
    fig.savefig(path_pdf, dpi=600, backend='pdf')
    print(f'  已保存: {path_pdf}')
    if SAVE_PNG:
        path_png = os.path.join(save_dir, f'{name}.png')
        fig.savefig(path_png, dpi=300)
        print(f'  已保存: {path_png}')
    plt.close(fig)


def _label(ax, text, x=-0.15, y=1.06, fs=None):
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=fs or FS_PANEL, fontweight='bold', va='bottom')


_ANGLE_MAP = {'0': '0', '60': '60', '90': '90',
              '120': '120', '180': '60', '240': '120', '300': '60'}


def _stack_angle(stack):
    """AA_0 -> '0°', AA_180 -> '60°'"""
    angle = stack.split('_')[-1]
    return _ANGLE_MAP.get(angle, angle) + '°'


def _format_title(material, stack=None):
    """格式化材料名 + 堆叠角度, 如 MoS$_2$ (0°)"""
    import re
    mat = re.sub(r'(\d+)', r'$_{\1}$', material)
    if stack is None:
        return mat
    return f'{mat} ({_stack_angle(stack)})'


# ─── Morse 势函数 ────────────────────────────────────────────
def _morse(r, D, a, r0, E0):
    return D * (1 - np.exp(-a * (r - r0))) ** 2 + E0


def _exp_decay(r, A, alpha, C):
    return A * np.exp(-alpha * r) + C


def _fit_curve(dz, energy, method='morse'):
    sort_idx = np.argsort(dz)
    dz_s, E_s = np.asarray(dz)[sort_idx], np.asarray(energy)[sort_idx]
    dz_fine = np.linspace(dz_s.min(), dz_s.max(), FIT_NPTS)

    func = None
    if method == 'morse':
        idx_min = np.argmin(E_s)
        p0 = [E_s.max() - E_s.min(), 2.0, dz_s[idx_min], E_s.min()]
        try:
            popt, _ = curve_fit(_morse, dz_s, E_s, p0=p0, maxfev=10000,
                                ftol=1e-12, xtol=1e-12, method='lm')
            func = lambda r, _p=popt: _morse(r, *_p)
        except RuntimeError:
            pass

    if func is None:
        spl = UnivariateSpline(dz_s, E_s, s=len(dz_s) * 0.5)
        func = spl

    E_fine = func(dz_fine)
    idx_eq = np.argmin(E_fine)
    return dz_fine, E_fine, dz_fine[idx_eq], E_fine[idx_eq], func


def _fit_barrier(dz, barrier):
    sort_idx = np.argsort(dz)
    dz_s = np.asarray(dz)[sort_idx]
    B_s = np.asarray(barrier)[sort_idx]
    dz_fine = np.linspace(dz_s.min(), dz_s.max(), FIT_NPTS)

    if FIT_METHOD == 'morse':
        dz_range = dz_s[-1] - dz_s[0]
        ratio = max(B_s[0], 1e-6) / max(B_s[-1], 1e-6)
        alpha_est = np.log(max(ratio, 1.1)) / max(dz_range, 0.1)
        A_est = max(B_s[0], B_s.max()) / max(np.exp(-alpha_est * dz_s[0]), 1e-12)
        C_est = max(B_s[-1], 0)

        for fit_fn, p0_fn, bounds_fn in [
            (_exp_decay,
             lambda: [A_est, alpha_est, C_est],
             lambda: ([0, 0, -np.inf], [np.inf, 20, np.inf])),
            (_morse,
             lambda: [B_s.max() - B_s.min(), 2.0,
                      dz_s[np.argmin(B_s)], B_s.min()],
             lambda: (-np.inf, np.inf)),
        ]:
            try:
                popt, _ = curve_fit(fit_fn, dz_s, B_s, p0=p0_fn(),
                                    bounds=bounds_fn(), maxfev=20000,
                                    ftol=1e-12, xtol=1e-12)
                func = lambda r, _f=fit_fn, _p=popt: _f(r, *_p)
                ss_res = np.sum((func(dz_s) - B_s) ** 2)
                ss_tot = np.sum((B_s - B_s.mean()) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                if r2 > 0.9:
                    return dz_fine, func(dz_fine), func
            except RuntimeError:
                continue

    spl = UnivariateSpline(dz_s, B_s, s=len(dz_s) * 0.5)
    return dz_fine, spl(dz_fine), spl


def _annotate_eq(ax, dz_eq, E_eq, color, label, offset_pt=(0, 16)):
    ax.axvline(dz_eq, color=color, ls=(0, (1, 3)), lw=0.9, alpha=0.45)
    ax.annotate(
        f'{label}  $d_{{eq}}$={dz_eq:.2f} Å',
        xy=(dz_eq, E_eq), xytext=offset_pt,
        textcoords='offset points', fontsize=8,
        ha='center', va='bottom', color=color, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.25', fc='white',
                  ec=color, lw=0.6, alpha=0.9))


def _compute_fit_metrics(dz_common, fn_dft, fn_apgnn,
                         dz_eq_dft, E_eq_dft, dz_eq_apgnn, E_eq_apgnn):
    E_dft = fn_dft(dz_common)
    E_apgnn = fn_apgnn(dz_common)
    diff = E_apgnn - E_dft
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    max_err = np.max(np.abs(diff))
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((E_dft - np.mean(E_dft)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        'MAE': mae, 'RMSE': rmse, 'MaxErr': max_err, 'R2': r2,
        'd_eq_DFT': dz_eq_dft, 'E_eq_DFT': E_eq_dft,
        'd_eq_APGNN': dz_eq_apgnn, 'E_eq_APGNN': E_eq_apgnn,
        'Delta_d_eq': dz_eq_apgnn - dz_eq_dft,
        'Delta_E_eq': E_eq_apgnn - E_eq_dft,
    }


# ═══════════════════════════════════════════════════════════════
#  数据加载
# ═══════════════════════════════════════════════════════════════

def _dz_range(stack):
    return DZ_RANGE.get(stack, DZ_RANGE['_default'])


def load_energy_data():
    df_dft_all = pd.read_csv(DFT_FILE)
    data = {}
    for stack in STACKS:
        dz_lo, dz_hi = _dz_range(stack)
        df_dft = df_dft_all[df_dft_all['info'] == f'{MATERIAL}_{stack}'].copy()
        apgnn_path = os.path.join(APGNN_DIR,
                                f'results_{MATERIAL}_{stack}_detailed.csv')
        df_apgnn = pd.read_csv(apgnn_path)
        df_dft = df_dft[(df_dft['dz'] >= dz_lo) & (df_dft['dz'] <= dz_hi)]
        df_apgnn = df_apgnn[(df_apgnn['dz'] >= dz_lo) & (df_apgnn['dz'] <= dz_hi)]
        data[stack] = {'dft': df_dft, 'apgnn': df_apgnn}
    return data


def load_barrier_data():
    df_dft_all = pd.read_csv(DFT_FILE)
    data = {}
    for stack in STACKS:
        df_dft = df_dft_all[df_dft_all['info'] == f'{MATERIAL}_{stack}'].copy()
        apgnn_path = os.path.join(APGNN_DIR,
                                f'results_{MATERIAL}_{stack}_detailed.csv')
        df_apgnn = pd.read_csv(apgnn_path)
        dz_lo, dz_hi = DZ_RANGE.get(stack, DZ_RANGE['_default'])
        df_dft = df_dft[(df_dft['dz'] >= dz_lo) & (df_dft['dz'] <= dz_hi)]
        df_apgnn = df_apgnn[(df_apgnn['dz'] >= dz_lo) & (df_apgnn['dz'] <= dz_hi)]
        data[stack] = {'dft': df_dft, 'apgnn': df_apgnn}
    return data


def load_pes_data(material, stack, dz_list):
    df_dft_all = pd.read_csv(DFT_FILE)
    info_key = f'{material}_{stack}'
    df_dft = df_dft_all[df_dft_all['info'] == info_key].copy()
    apgnn_path = os.path.join(APGNN_DIR, f'results_{info_key}_detailed.csv')
    df_apgnn = pd.read_csv(apgnn_path)
    dz_set = set(round(d, 2) for d in dz_list)
    df_dft = df_dft[df_dft['dz'].round(2).isin(dz_set)]
    df_apgnn = df_apgnn[df_apgnn['dz'].round(2).isin(dz_set)]
    return df_dft, df_apgnn


def match_grid_points(df_dft, df_apgnn):
    dft_xy = df_dft[['dx', 'dy']].drop_duplicates().values
    apgnn_xy = df_apgnn[['dx', 'dy']].drop_duplicates().values
    tree = cKDTree(dft_xy)
    dists, idxs = tree.query(apgnn_xy)

    records = []
    for i, (apgnn_dx, apgnn_dy) in enumerate(apgnn_xy):
        if dists[i] >= MATCH_TOL:
            continue
        dft_dx, dft_dy = dft_xy[idxs[i]]
        dft_sub = df_dft[(df_dft['dx'] == dft_dx) & (df_dft['dy'] == dft_dy)]
        apgnn_sub = df_apgnn[(df_apgnn['dx'] == apgnn_dx) & (df_apgnn['dy'] == apgnn_dy)]
        merged = pd.merge(
            dft_sub[['dz', 'interlayer_energy']],
            apgnn_sub[['dz', 'predict_mean', 'predict_std']],
            on='dz', how='inner')
        records.append(merged)

    if not records:
        return pd.DataFrame()
    df = pd.concat(records, ignore_index=True)
    df['error'] = df['predict_mean'] - df['interlayer_energy']
    df['abs_error'] = df['error'].abs()
    return df


def compute_barrier_stats(df_dft, df_apgnn):
    dft_g = df_dft.groupby('dz')['interlayer_energy']
    dft_stats = pd.DataFrame({'dft_min': dft_g.min(), 'dft_max': dft_g.max()})
    dft_stats['dft_barrier'] = dft_stats['dft_max'] - dft_stats['dft_min']

    records = []
    for dz, grp in df_apgnn.groupby('dz'):
        idx_min = grp['predict_mean'].idxmin()
        idx_max = grp['predict_mean'].idxmax()
        records.append({
            'dz': dz,
            'apgnn_min': grp.loc[idx_min, 'predict_mean'],
            'apgnn_max': grp.loc[idx_max, 'predict_mean'],
            'apgnn_sigma_min': grp.loc[idx_min, 'predict_std'],
            'apgnn_sigma_max': grp.loc[idx_max, 'predict_std'],
        })
    apgnn_stats = pd.DataFrame(records).set_index('dz')
    apgnn_stats['apgnn_barrier'] = apgnn_stats['apgnn_max'] - apgnn_stats['apgnn_min']
    apgnn_stats['apgnn_sigma_barrier'] = np.sqrt(
        apgnn_stats['apgnn_sigma_min'] ** 2 + apgnn_stats['apgnn_sigma_max'] ** 2)

    df = dft_stats.join(apgnn_stats, how='inner').reset_index()
    return df.sort_values('dz')


# ═══════════════════════════════════════════════════════════════
#  Part A — 能量 vs 层间距
# ═══════════════════════════════════════════════════════════════

def plot_energy_vs_dz(data, save_dir):
    """高对称点 (dx=0, dy=0) 处的 E(dz) 曲线, DFT vs APGNN"""
    all_metrics = []

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = ['(a)', '(b)']

    for ax, stack, panel in zip(axes, STACKS, panels):
        title_mat = _format_title(MATERIAL, stack)
        dft = data[stack]['dft']
        apgnn = data[stack]['apgnn']
        dft_o = dft[(dft['dx'].abs() < 0.05) &
                     (dft['dy'].abs() < 0.05)].sort_values('dz')
        apgnn_o = apgnn[(apgnn['dx'].abs() < 0.05) &
                     (apgnn['dy'].abs() < 0.05)].sort_values('dz')

        dft_dz = dft_o['dz'].values
        dft_E  = dft_o['interlayer_energy'].values * E_CONV
        apgnn_dz = apgnn_o['dz'].values
        apgnn_E  = apgnn_o['predict_mean'].values * E_CONV

        fn_dft, fn_apgnn = None, None

        # DFT fit
        if FIT_APGNN and len(dft_o) >= 4:
            dz_df, E_df, dz_eq_dft, E_eq_dft, fn_dft = _fit_curve(dft_dz, dft_E)
            ax.plot(dz_df, E_df, '-', color=COLORS['DFT'], lw=1.5, zorder=3)
            ax.plot(dft_dz, fn_dft(dft_dz), 'o', color=COLORS['DFT'],
                    ms=4.5, mfc='white', mew=1.0, zorder=5, label='DFT')
        else:
            ax.plot(dft_dz, dft_E, 'o-', color=COLORS['DFT'],
                    ms=4.5, lw=1.5, label='DFT')
            idx_min = np.argmin(dft_E)
            dz_eq_dft, E_eq_dft = dft_dz[idx_min], dft_E[idx_min]

        # APGNN fit
        if FIT_APGNN and len(apgnn_o) >= 4:
            dz_gf, E_gf, dz_eq_apgnn, E_eq_apgnn, fn_apgnn = _fit_curve(apgnn_dz, apgnn_E)
            ax.plot(dz_gf, E_gf, '-', color=COLORS['APGNN'], lw=1.5, zorder=3)
            ax.plot(apgnn_dz, fn_apgnn(apgnn_dz), 's', color=COLORS['APGNN'],
                    ms=4.5, mfc='white', mew=1.0, zorder=5, label='APGNN')
        else:
            ax.plot(apgnn_dz, apgnn_E, 's-', color=COLORS['APGNN'],
                    ms=4.5, lw=1.5, label='APGNN')
            idx_min = np.argmin(apgnn_E)
            dz_eq_apgnn, E_eq_apgnn = apgnn_dz[idx_min], apgnn_E[idx_min]

        # APGNN uncertainty band
        if SHOW_APGNN_SIGMA:
            if FIT_APGNN and len(apgnn_o) >= 4:
                sorted_idx = np.argsort(apgnn_dz)
                spl_std = UnivariateSpline(
                    apgnn_dz[sorted_idx],
                    apgnn_o['predict_std'].values[sorted_idx] * E_CONV,
                    s=len(apgnn_dz) * 0.3, k=3)
                std_fine = np.maximum(spl_std(dz_gf), 0)
                ax.fill_between(dz_gf, E_gf - std_fine, E_gf + std_fine,
                                alpha=0.12, color=COLORS['APGNN'],
                                label=r'APGNN $\pm\sigma$')
            else:
                apgnn_mean_c = apgnn_o['predict_mean'].values * E_CONV
                apgnn_std_c  = apgnn_o['predict_std'].values * E_CONV
                ax.fill_between(
                    apgnn_o['dz'],
                    apgnn_mean_c - apgnn_std_c,
                    apgnn_mean_c + apgnn_std_c,
                    alpha=0.12, color=COLORS['APGNN'],
                    label=r'APGNN $\pm\sigma$')

        # fit metrics (saved to notes, not drawn on figure)
        if fn_dft is not None and fn_apgnn is not None:
            dz_lo = max(dz_df.min(), dz_gf.min())
            dz_hi = min(dz_df.max(), dz_gf.max())
            dz_common = np.linspace(dz_lo, dz_hi, FIT_NPTS)
            metrics = _compute_fit_metrics(
                dz_common, fn_dft, fn_apgnn,
                dz_eq_dft, E_eq_dft, dz_eq_apgnn, E_eq_apgnn)
            metrics['stack'] = stack
            all_metrics.append(metrics)

        ax.set_xlabel(r'$d_z$ (Å)')
        ax.set_ylabel(r'Binding energy (meV/atom)')
        ax.set_title(title_mat, pad=8)
        dz_eq_dft_r = round(dz_eq_dft, 1)
        dz_eq_apgnn_r = round(dz_eq_apgnn, 1)
        ax.axvline(dz_eq_dft_r, color=COLORS['DFT'], ls=':', lw=0.8, alpha=0.5)
        ax.axvline(dz_eq_apgnn_r, color=COLORS['APGNN'], ls=':', lw=0.8, alpha=0.5)

        ax.legend(loc='upper right', fontsize=7)
        from matplotlib.offsetbox import (AnchoredOffsetbox, VPacker,
                                           TextArea)
        ta_dft = TextArea(f'$d_{{eq}}$ = {dz_eq_dft_r:.1f} Å',
                          textprops=dict(color=COLORS['DFT'], fontsize=7,
                                         fontweight='bold'))
        ta_apgnn = TextArea(f'$d_{{eq}}$ = {dz_eq_apgnn_r:.1f} Å',
                          textprops=dict(color=COLORS['APGNN'], fontsize=7,
                                         fontweight='bold'))
        vp = VPacker(children=[ta_dft, ta_apgnn], pad=1, sep=2, align='right')
        ab = AnchoredOffsetbox(loc='upper right', child=vp,
                               bbox_to_anchor=(0.99, 0.68),
                               bbox_transform=ax.transAxes,
                               frameon=True, pad=0.3)
        ab.patch.set(boxstyle='round,pad=0.3', facecolor='white',
                     edgecolor='0.75', linewidth=0.5, alpha=0.9)
        ax.add_artist(ab)
        ax.axhline(0, color='0.6', ls='--', lw=0.5, zorder=0)
        if DZ_TICK_MAJOR is not None:
            ax.xaxis.set_major_locator(mticker.MultipleLocator(DZ_TICK_MAJOR))
        if DZ_TICK_MINOR is not None:
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(DZ_TICK_MINOR))
        _label(ax, panel, x=-0.18, y=1.06)

    plt.tight_layout()
    _save(fig, save_dir, 'fig_energy_vs_dz')

    if all_metrics:
        df_m = pd.DataFrame(all_metrics)
        df_m.to_csv(os.path.join(CSV_DIR, 'energy_fit_metrics.csv'),
                    index=False, float_format='%.4f')
    return all_metrics


def plot_energy_parity(data, save_dir):
    """DFT vs APGNN 全网格 parity plot"""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    panels = ['(a)', '(b)']

    for ax, stack, panel in zip(axes, STACKS, panels):
        title_mat = _format_title(MATERIAL, stack)
        df_m = match_grid_points(data[stack]['dft'], data[stack]['apgnn'])
        if df_m.empty:
            continue

        dft_e = df_m['interlayer_energy'].values * E_CONV
        apgnn_e = df_m['predict_mean'].values * E_CONV
        err   = apgnn_e - dft_e

        sc = ax.scatter(dft_e, apgnn_e, c=df_m['dz'], cmap='viridis',
                        s=6, alpha=0.6, edgecolors='none')
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r'$d_z$ (Å)', fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        lo = min(dft_e.min(), apgnn_e.min())
        hi = max(dft_e.max(), apgnn_e.max())
        margin = (hi - lo) * 0.05
        ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
                'k--', lw=0.8, alpha=0.5)
        ax.set_xlim(lo - margin, hi + margin)
        ax.set_ylim(lo - margin, hi + margin)

        overall_mae = np.mean(np.abs(err))
        overall_rmse = np.sqrt(np.mean(err ** 2))
        ss_res = np.sum(err ** 2)
        ss_tot = np.sum((dft_e - dft_e.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        txt = (f'N = {len(df_m)}\n'
               f'MAE = {overall_mae:.2f} meV/atom\n'
               f'RMSE = {overall_rmse:.2f} meV/atom\n'
               f'$R^2$ = {r2:.4f}')
        ax.text(0.05, 0.95, txt, transform=ax.transAxes,
                fontsize=7, ha='left', va='top', family='monospace',
                bbox=dict(boxstyle='round,pad=0.3', fc='#F5F5F5',
                          ec='0.7', lw=0.5, alpha=0.92))

        ax.set_xlabel(r'DFT binding energy (meV/atom)')
        ax.set_ylabel(r'APGNN binding energy (meV/atom)')
        ax.set_title(title_mat, pad=8)
        ax.set_aspect('equal')
        _label(ax, panel, x=-0.18, y=1.06)

    plt.tight_layout()
    _save(fig, save_dir, 'fig_energy_parity')


def plot_error_vs_dz(data, save_dir):
    """预测误差 (MAE/RMSE) 随 dz 的变化"""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = ['(a)', '(b)']

    for ax, stack, panel in zip(axes, STACKS, panels):
        title_mat = _format_title(MATERIAL, stack)
        df_m = match_grid_points(data[stack]['dft'], data[stack]['apgnn'])
        if df_m.empty:
            ax.set_title(f'{title_mat}: no matched points')
            continue

        df_m['abs_error_c'] = df_m['abs_error'] * E_CONV
        df_m['error_c']     = df_m['error'] * E_CONV

        stats = df_m.groupby('dz').agg(
            mae=('abs_error_c', 'mean'),
            rmse=('error_c', lambda x: np.sqrt((x ** 2).mean())),
            n=('error_c', 'count'),
        ).reset_index()

        ax.plot(stats['dz'], stats['mae'], 'o-', color='#FF9800',
                ms=3.5, lw=1.2, label='MAE')
        ax.plot(stats['dz'], stats['rmse'], 's-', color='#9C27B0',
                ms=3.5, lw=1.2, label='RMSE')

        overall_mae = df_m['abs_error_c'].mean()
        overall_rmse = np.sqrt((df_m['error_c'] ** 2).mean())
        ax.axhline(overall_mae, color='#FF9800', ls=':', lw=0.8, alpha=0.5)
        ax.axhline(overall_rmse, color='#9C27B0', ls=':', lw=0.8, alpha=0.5)

        dz_rng = DZ_RANGE.get(stack, DZ_RANGE.get('_default', (None, None)))
        if dz_rng[0] is not None:
            ax.set_xlim(dz_rng)

        ax.set_xlabel(r'$d_z$ (Å)')
        ax.set_ylabel(r'Error (meV/atom)')
        ax.set_title(title_mat, pad=8)
        ax.legend(fontsize=7)
        if DZ_TICK_MAJOR is not None:
            ax.xaxis.set_major_locator(mticker.MultipleLocator(DZ_TICK_MAJOR))
        if DZ_TICK_MINOR is not None:
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(DZ_TICK_MINOR))
        _label(ax, panel, x=-0.18, y=1.06)

    plt.tight_layout()
    _save(fig, save_dir, 'fig_energy_error_vs_dz')


# ═══════════════════════════════════════════════════════════════
#  Part B — 滑移势垒 (Corrugation)
# ═══════════════════════════════════════════════════════════════

def plot_barrier_vs_dz(data, all_stats, save_dir):
    """Corrugation vs dz"""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = ['(a)', '(b)']
    metrics_list = []

    for ax, stack, panel in zip(axes, STACKS, panels):
        title_mat = _format_title(MATERIAL, stack)
        st = all_stats[stack]
        dz = st['dz'].values

        # DFT (换算至 meV/atom)
        dft_b = st['dft_barrier'].values * E_CONV
        if FIT_BARRIER and len(dz) >= 4:
            dz_f, B_dft_f, fn_dft = _fit_barrier(dz, dft_b)
            ax.plot(dz_f, B_dft_f, '-', color=COLORS['DFT'], lw=1.5, zorder=3)
            ax.plot(dz, fn_dft(dz), 'o', color=COLORS['DFT'],
                    ms=4.5, mfc='white', mew=1.0, zorder=5, label='DFT')
        else:
            ax.plot(dz, dft_b, 'o-', color=COLORS['DFT'],
                    ms=4.5, lw=1.5, label='DFT')

        # APGNN + uncertainty (换算至 meV/atom)
        apgnn_b = st['apgnn_barrier'].values * E_CONV
        apgnn_sig = st['apgnn_sigma_barrier'].values * E_CONV
        if FIT_BARRIER and len(dz) >= 4:
            dz_f, B_apgnn_f, fn_apgnn = _fit_barrier(dz, apgnn_b)
            ax.plot(dz_f, B_apgnn_f, '-', color=COLORS['APGNN'], lw=1.5, zorder=3)
            ax.plot(dz, fn_apgnn(dz), 's', color=COLORS['APGNN'],
                    ms=4.5, mfc='white', mew=1.0, zorder=5, label='APGNN')
            if SHOW_APGNN_SIGMA:
                sorted_idx = np.argsort(dz)
                spl_sig = UnivariateSpline(
                    dz[sorted_idx], apgnn_sig[sorted_idx],
                    s=len(dz) * 0.3, k=min(3, len(dz) - 1))
                sig_fine = np.maximum(spl_sig(dz_f), 0)
                ax.fill_between(dz_f, B_apgnn_f - sig_fine, B_apgnn_f + sig_fine,
                                alpha=0.12, color=COLORS['APGNN'],
                                label=r'APGNN $\pm\sigma$')
        else:
            ax.plot(dz, apgnn_b, 's-', color=COLORS['APGNN'],
                    ms=4.5, lw=1.5, label='APGNN')
            if SHOW_APGNN_SIGMA:
                ax.fill_between(dz, apgnn_b - apgnn_sig, apgnn_b + apgnn_sig,
                                alpha=0.12, color=COLORS['APGNN'],
                                label=r'APGNN $\pm\sigma$')

        # metrics
        diff = apgnn_b - dft_b
        mae = np.mean(np.abs(diff))
        rmse = np.sqrt(np.mean(diff ** 2))
        rel_err = np.mean(np.abs(diff) / np.where(dft_b > 0, dft_b, 1)) * 100
        metrics_list.append({'stack': stack, 'MAE': mae, 'RMSE': rmse,
                             'MeanRelErr%': rel_err})

        dz_rng = DZ_RANGE.get(stack, DZ_RANGE.get('_default', (None, None)))
        if dz_rng[0] is not None:
            ax.set_xlim(dz_rng)

        ax.set_xlabel(r'$d_z$ (Å)')
        ax.set_ylabel(r'Barrier (meV/atom)')
        ax.set_title(title_mat, pad=8)
        ax.legend(loc='upper right', fontsize=7)
        ax.axhline(0, color='0.6', ls='--', lw=0.5, zorder=0)
        if DZ_TICK_MAJOR is not None:
            ax.xaxis.set_major_locator(mticker.MultipleLocator(DZ_TICK_MAJOR))
        if DZ_TICK_MINOR is not None:
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(DZ_TICK_MINOR))
        _label(ax, panel, x=-0.18, y=1.06)

    plt.tight_layout()
    _save(fig, save_dir, 'fig_barrier_vs_dz')

    if metrics_list:
        df_m = pd.DataFrame(metrics_list)
        df_m.to_csv(os.path.join(CSV_DIR, 'barrier_metrics.csv'),
                    index=False, float_format='%.4f')
    return metrics_list


def _draw_energy_panel(ax, energy_data, stack, show_ylabel=True,
                       deq_pos=(0.99, 0.68)):
    """绘制单个结合能子图.

    Parameters
    ----------
    deq_pos : tuple (x, y)
        d_eq 标注框在 Axes 坐标中的锚点位置, (0,0)=左下, (1,1)=右上.
    """
    dft = energy_data[stack]['dft']
    apgnn = energy_data[stack]['apgnn']
    dft_o = dft[(dft['dx'].abs() < 0.05) &
                 (dft['dy'].abs() < 0.05)].sort_values('dz')
    apgnn_o = apgnn[(apgnn['dx'].abs() < 0.05) &
                 (apgnn['dy'].abs() < 0.05)].sort_values('dz')
    dft_dz = dft_o['dz'].values
    dft_E  = dft_o['interlayer_energy'].values * E_CONV
    apgnn_dz = apgnn_o['dz'].values
    apgnn_E  = apgnn_o['predict_mean'].values * E_CONV

    if FIT_APGNN and len(dft_o) >= 4:
        dz_df, E_df, dz_eq_dft, E_eq_dft, fn_dft = _fit_curve(dft_dz, dft_E)
        ax.plot(dz_df, E_df, '-', color=COLORS['DFT'], lw=1.5, zorder=3)
        ax.plot(dft_dz, fn_dft(dft_dz), 'o', color=COLORS['DFT'],
                ms=4.5, mfc='white', mew=1.0, zorder=5, label='DFT')
    else:
        ax.plot(dft_dz, dft_E, 'o-', color=COLORS['DFT'],
                ms=4.5, lw=1.5, label='DFT')
        idx_min = np.argmin(dft_E)
        dz_eq_dft = dft_dz[idx_min]

    if FIT_APGNN and len(apgnn_o) >= 4:
        dz_gf, E_gf, dz_eq_apgnn, E_eq_apgnn, fn_apgnn = _fit_curve(apgnn_dz, apgnn_E)
        ax.plot(dz_gf, E_gf, '-', color=COLORS['APGNN'], lw=1.5, zorder=3)
        ax.plot(apgnn_dz, fn_apgnn(apgnn_dz), 's', color=COLORS['APGNN'],
                ms=4.5, mfc='white', mew=1.0, zorder=5, label='APGNN')
    else:
        ax.plot(apgnn_dz, apgnn_E, 's-', color=COLORS['APGNN'],
                ms=4.5, lw=1.5, label='APGNN')
        idx_min = np.argmin(apgnn_E)
        dz_eq_apgnn = apgnn_dz[idx_min]

    dz_eq_dft_r = round(dz_eq_dft, 1)
    dz_eq_apgnn_r = round(dz_eq_apgnn, 1)
    ax.axvline(dz_eq_dft_r, color=COLORS['DFT'],
               ls=CB_EQ_LS, lw=CB_EQ_LW, alpha=CB_EQ_ALPHA)
    ax.axvline(dz_eq_apgnn_r, color=COLORS['APGNN'],
               ls=CB_EQ_LS, lw=CB_EQ_LW, alpha=CB_EQ_ALPHA)
    ax.axhline(0, color='0.6', ls='--', lw=0.5, zorder=0)

    ax.set_xlabel(r'$d_z$ (Å)', fontsize=FS_CB_LABEL)
    if show_ylabel:
        ax.set_ylabel(r'$E_{\mathrm{bind}}$ (meV/atom)', fontsize=FS_CB_LABEL)
    else:
        ax.set_ylabel('')
        ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=FS_CB_TICK)
    ax.legend(loc='upper right', fontsize=FS_CB_LEGEND)

    from matplotlib.offsetbox import AnchoredOffsetbox, VPacker, TextArea
    ta_dft = TextArea(f'$d_{{eq}}$ = {dz_eq_dft_r:.1f} Å',
                      textprops=dict(color=COLORS['DFT'],
                                     fontsize=FS_CB_DEQ,
                                     fontweight='bold'))
    ta_apgnn = TextArea(f'$d_{{eq}}$ = {dz_eq_apgnn_r:.1f} Å',
                      textprops=dict(color=COLORS['APGNN'],
                                     fontsize=FS_CB_DEQ,
                                     fontweight='bold'))
    vp = VPacker(children=[ta_dft, ta_apgnn], pad=1, sep=2, align='right')
    ab = AnchoredOffsetbox(loc='upper right', child=vp,
                           bbox_to_anchor=deq_pos,
                           bbox_transform=ax.transAxes,
                           frameon=True, pad=0.3)
    ab.patch.set(boxstyle='round,pad=0.3', facecolor='white',
                 edgecolor='0.75', linewidth=0.5, alpha=0.9)
    ax.add_artist(ab)

    dz_rng = DZ_RANGE.get(stack, DZ_RANGE.get('_default', (None, None)))
    if dz_rng[0] is not None:
        ax.set_xlim(dz_rng)
    if DZ_TICK_MAJOR is not None:
        ax.xaxis.set_major_locator(mticker.MultipleLocator(DZ_TICK_MAJOR))
    if DZ_TICK_MINOR is not None:
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(DZ_TICK_MINOR))


def _draw_barrier_panel(ax, all_stats, stack, show_ylabel=True):
    """绘制单个势垒子图"""
    st = all_stats[stack]
    dz_b = st['dz'].values
    dft_b = st['dft_barrier'].values * E_CONV
    apgnn_b = st['apgnn_barrier'].values * E_CONV

    if FIT_BARRIER and len(dz_b) >= 4:
        dz_f, B_dft_f, fn_dft_b = _fit_barrier(dz_b, dft_b)
        ax.plot(dz_f, B_dft_f, '-', color=COLORS['DFT'], lw=1.5, zorder=3)
        ax.plot(dz_b, fn_dft_b(dz_b), 'o', color=COLORS['DFT'],
                ms=4.5, mfc='white', mew=1.0, zorder=5, label='DFT')
    else:
        ax.plot(dz_b, dft_b, 'o-', color=COLORS['DFT'],
                ms=4.5, lw=1.5, label='DFT')

    if FIT_BARRIER and len(dz_b) >= 4:
        dz_f, B_apgnn_f, fn_apgnn_b = _fit_barrier(dz_b, apgnn_b)
        ax.plot(dz_f, B_apgnn_f, '-', color=COLORS['APGNN'], lw=1.5, zorder=3)
        ax.plot(dz_b, fn_apgnn_b(dz_b), 's', color=COLORS['APGNN'],
                ms=4.5, mfc='white', mew=1.0, zorder=5, label='APGNN')
    else:
        ax.plot(dz_b, apgnn_b, 's-', color=COLORS['APGNN'],
                ms=4.5, lw=1.5, label='APGNN')

    ax.set_xlabel(r'$d_z$ (Å)', fontsize=FS_CB_LABEL)
    if show_ylabel:
        ax.set_ylabel(r'Barrier (meV/atom)', fontsize=FS_CB_LABEL)
    else:
        ax.set_ylabel('')
        ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=FS_CB_TICK)
    ax.legend(loc='upper right', fontsize=FS_CB_LEGEND)
    ax.axhline(0, color='0.6', ls='--', lw=0.5, zorder=0)

    dz_rng = DZ_RANGE.get(stack, DZ_RANGE.get('_default', (None, None)))
    if dz_rng[0] is not None:
        ax.set_xlim(dz_rng)
    if DZ_TICK_MAJOR is not None:
        ax.xaxis.set_major_locator(mticker.MultipleLocator(DZ_TICK_MAJOR))
    if DZ_TICK_MINOR is not None:
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(DZ_TICK_MINOR))


def plot_combined_energy_barrier(energy_data, all_stats, save_dir):
    """2×2 合并图: 上排=结合能(按 stack), 下排=势垒(按 stack)"""
    n_stk = len(STACKS)
    fig, axes = plt.subplots(2, n_stk,
                             figsize=(CB_FIG_WIDTH, CB_FIG_HEIGHT_PER * 2))
    if n_stk == 1:
        axes = axes[:, np.newaxis]
    fig.subplots_adjust(wspace=CB_WSPACE, hspace=CB_HSPACE)

    ytick_map = {(0, 0): CB_YTICK_A, (0, 1): CB_YTICK_B,
                 (1, 0): CB_YTICK_C, (1, 1): CB_YTICK_D}

    for col, stack in enumerate(STACKS):
        title_mat = _format_title(MATERIAL, stack)
        is_right = (col > 0)

        # ── 上排: 结合能 ──
        ax_e = axes[0, col]
        deq_pos = CB_DEQ_POS_A if col == 0 else CB_DEQ_POS_B
        _draw_energy_panel(ax_e, energy_data, stack,
                           show_ylabel=not is_right, deq_pos=deq_pos)
        ax_e.set_title(title_mat, fontsize=FS_CB_TITLE, pad=8)
        panel_e = chr(97 + col)
        _label(ax_e, f'({panel_e})', x=-0.18 if not is_right else -0.08,
               y=1.06, fs=FS_CB_PANEL)
        yt = ytick_map[(0, col)]
        if yt is not None:
            ax_e.yaxis.set_major_locator(mticker.MultipleLocator(yt))

        # ── 下排: 势垒 ──
        ax_b = axes[1, col]
        _draw_barrier_panel(ax_b, all_stats, stack, show_ylabel=not is_right)
        ax_b.set_title(title_mat, fontsize=FS_CB_TITLE, pad=8)
        panel_b = chr(97 + n_stk + col)
        _label(ax_b, f'({panel_b})', x=-0.18 if not is_right else -0.08,
               y=1.06, fs=FS_CB_PANEL)
        yt = ytick_map[(1, col)]
        if yt is not None:
            ax_b.yaxis.set_major_locator(mticker.MultipleLocator(yt))

    _save(fig, save_dir, 'fig_energy_barrier_combined')


def plot_barrier_envelope(data, all_stats, save_dir):
    """Min/max 能量包络 vs dz"""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = ['(a)', '(b)']

    for ax, stack, panel in zip(axes, STACKS, panels):
        title_mat = _format_title(MATERIAL, stack)
        st = all_stats[stack]
        dz = st['dz'].values

        # DFT envelope (换算至 meV/atom)
        if FIT_BARRIER and len(dz) >= 4:
            dz_f, Emin_dft, _, _, _ = _fit_curve(
                dz, st['dft_min'].values * E_CONV)
            _, Emax_dft, _, _, _ = _fit_curve(
                dz, st['dft_max'].values * E_CONV)
            ax.plot(dz_f, Emin_dft, '-', color=COLORS['DFT'], lw=1.2,
                    label=r'$E_{\min}^{\mathrm{DFT}}$')
            ax.plot(dz_f, Emax_dft, '--', color=COLORS['DFT'], lw=0.9,
                    label=r'$E_{\max}^{\mathrm{DFT}}$')
            ax.fill_between(dz_f, Emin_dft, Emax_dft,
                            alpha=0.10, color=COLORS['DFT'])
        else:
            dft_min_c = st['dft_min'].values * E_CONV
            dft_max_c = st['dft_max'].values * E_CONV
            ax.plot(dz, dft_min_c, '-', color=COLORS['DFT'], lw=1.2,
                    label=r'$E_{\min}^{\mathrm{DFT}}$')
            ax.plot(dz, dft_max_c, '--', color=COLORS['DFT'], lw=0.9,
                    label=r'$E_{\max}^{\mathrm{DFT}}$')
            ax.fill_between(dz, dft_min_c, dft_max_c,
                            alpha=0.10, color=COLORS['DFT'])

        # APGNN envelope + uncertainty (换算至 meV/atom)
        if FIT_BARRIER and len(dz) >= 4:
            dz_f, Emin_apgnn, _, _, fn_min = _fit_curve(
                dz, st['apgnn_min'].values * E_CONV)
            _, Emax_apgnn, _, _, fn_max = _fit_curve(
                dz, st['apgnn_max'].values * E_CONV)
            ax.plot(dz_f, Emin_apgnn, '-', color=COLORS['APGNN'], lw=1.2,
                    label=r'$E_{\min}^{\mathrm{APGNN}}$')
            ax.plot(dz_f, Emax_apgnn, '--', color=COLORS['APGNN'], lw=0.9,
                    label=r'$E_{\max}^{\mathrm{APGNN}}$')
            ax.fill_between(dz_f, Emin_apgnn, Emax_apgnn,
                            alpha=0.10, color=COLORS['APGNN'])

            if SHOW_APGNN_SIGMA:
                sorted_idx = np.argsort(dz)
                for E_f, sig_col in [(Emin_apgnn, 'apgnn_sigma_min'),
                                     (Emax_apgnn, 'apgnn_sigma_max')]:
                    sig = st[sig_col].values * E_CONV
                    spl_s = UnivariateSpline(
                        dz[sorted_idx], sig[sorted_idx],
                        s=len(dz) * 0.3, k=min(3, len(dz) - 1))
                    sig_f = np.maximum(spl_s(dz_f), 0)
                    ax.fill_between(dz_f, E_f - sig_f, E_f + sig_f,
                                    alpha=0.06, color=COLORS['APGNN'])
        else:
            apgnn_min_c = st['apgnn_min'].values * E_CONV
            apgnn_max_c = st['apgnn_max'].values * E_CONV
            ax.plot(dz, apgnn_min_c, '-', color=COLORS['APGNN'], lw=1.2,
                    label=r'$E_{\min}^{\mathrm{APGNN}}$')
            ax.plot(dz, apgnn_max_c, '--', color=COLORS['APGNN'], lw=0.9,
                    label=r'$E_{\max}^{\mathrm{APGNN}}$')
            ax.fill_between(dz, apgnn_min_c, apgnn_max_c,
                            alpha=0.10, color=COLORS['APGNN'])

        dz_rng = DZ_RANGE.get(stack, DZ_RANGE.get('_default', (None, None)))
        if dz_rng[0] is not None:
            ax.set_xlim(dz_rng)

        ax.set_xlabel(r'$d_z$ (Å)')
        ax.set_ylabel(r'Binding energy (meV/atom)')
        ax.set_title(title_mat, pad=8)
        ax.legend(loc='upper right', fontsize=6.5, ncol=2,
                  columnspacing=1.0, handlelength=1.8)
        ax.axhline(0, color='0.6', ls='--', lw=0.5, zorder=0)
        if DZ_TICK_MAJOR is not None:
            ax.xaxis.set_major_locator(mticker.MultipleLocator(DZ_TICK_MAJOR))
        if DZ_TICK_MINOR is not None:
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(DZ_TICK_MINOR))
        _label(ax, panel, x=-0.18, y=1.06)

    plt.tight_layout()
    _save(fig, save_dir, 'fig_barrier_envelope')


# ═══════════════════════════════════════════════════════════════
#  Part C — 2D 势能面 (PES)
# ═══════════════════════════════════════════════════════════════

def _interp_surface(xy, z, Xi, Yi, hull_mask=None):
    pts_query = np.column_stack([Xi.ravel(), Yi.ravel()])

    if INTERP_METHOD == 'rbf':
        rbf = RBFInterpolator(xy, z, kernel=RBF_KERNEL,
                              smoothing=RBF_SMOOTHING)
        Zi = rbf(pts_query).reshape(Xi.shape)
    else:
        Zi = griddata(xy, z, (Xi, Yi), method='cubic')

    if hull_mask is not None:
        Zi[~hull_mask] = np.nan

    if SMOOTH_SIGMA > 0:
        valid = ~np.isnan(Zi)
        if valid.all():
            Zi = gaussian_filter(Zi, sigma=SMOOTH_SIGMA)
        else:
            tmp = Zi.copy()
            tmp[~valid] = 0
            Zi = gaussian_filter(tmp, sigma=SMOOTH_SIGMA)
            norm = gaussian_filter(valid.astype(float), sigma=SMOOTH_SIGMA)
            norm[norm == 0] = 1
            Zi = Zi / norm
            Zi[~valid] = np.nan
    return Zi


def _interpolate_to_common_grid(dft_sub, apgnn_sub):
    if len(dft_sub) < 4 or len(apgnn_sub) < 4:
        return None
    x_min = max(dft_sub['dx'].min(), apgnn_sub['dx'].min())
    x_max = min(dft_sub['dx'].max(), apgnn_sub['dx'].max())
    y_min = max(dft_sub['dy'].min(), apgnn_sub['dy'].min())
    y_max = min(dft_sub['dy'].max(), apgnn_sub['dy'].max())
    if x_min >= x_max or y_min >= y_max:
        return None

    xi = np.linspace(x_min, x_max, N_GRID)
    yi = np.linspace(y_min, y_max, N_GRID)
    Xi, Yi = np.meshgrid(xi, yi)
    pts_query = np.column_stack([Xi.ravel(), Yi.ravel()])

    hull_dft = Delaunay(dft_sub[['dx', 'dy']].values)
    hull_apgnn = Delaunay(apgnn_sub[['dx', 'dy']].values)
    inside = ((hull_dft.find_simplex(pts_query) >= 0) &
              (hull_apgnn.find_simplex(pts_query) >= 0))
    hull_mask = inside.reshape(Xi.shape)

    Zi_dft = _interp_surface(
        dft_sub[['dx', 'dy']].values,
        dft_sub['interlayer_energy'].values, Xi, Yi, hull_mask)
    Zi_apgnn = _interp_surface(
        apgnn_sub[['dx', 'dy']].values,
        apgnn_sub['predict_mean'].values, Xi, Yi, hull_mask)
    return Xi, Yi, Zi_dft, Zi_apgnn


def _find_local_extrema(Zi):
    """检测真正封闭的局部极值, 过滤边缘伪极值."""
    valid = ~np.isnan(Zi)
    if not valid.any():
        return (np.zeros_like(valid, dtype=bool),
                np.zeros_like(valid, dtype=bool))
    interior = binary_erosion(valid, iterations=EXTREMA_EROSION)

    Zi_pad_min = np.where(valid, Zi, np.inf)
    is_min = ((minimum_filter(Zi_pad_min, size=EXTREMA_NEIGHBORHOOD) ==
               Zi_pad_min) & interior)

    Zi_pad_max = np.where(valid, Zi, -np.inf)
    is_max = ((maximum_filter(Zi_pad_max, size=EXTREMA_NEIGHBORHOOD) ==
               Zi_pad_max) & interior)

    # 过滤: 8 方向检查, 确保极值点四周形成封闭等高线
    r = EXTREMA_NEIGHBORHOOD // 2
    ny, nx = Zi.shape
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
            (0, 1), (1, -1), (1, 0), (1, 1)]

    is_min_filtered = is_min.copy()
    for iy, ix in zip(*np.where(is_min)):
        z0 = Zi[iy, ix]
        n_higher = 0
        for dy, dx in dirs:
            ny2, nx2 = iy + dy * r, ix + dx * r
            if 0 <= ny2 < ny and 0 <= nx2 < nx and valid[ny2, nx2]:
                if Zi[ny2, nx2] > z0:
                    n_higher += 1
        if n_higher < 6:
            is_min_filtered[iy, ix] = False

    is_max_filtered = is_max.copy()
    for iy, ix in zip(*np.where(is_max)):
        z0 = Zi[iy, ix]
        n_lower = 0
        for dy, dx in dirs:
            ny2, nx2 = iy + dy * r, ix + dx * r
            if 0 <= ny2 < ny and 0 <= nx2 < nx and valid[ny2, nx2]:
                if Zi[ny2, nx2] < z0:
                    n_lower += 1
        if n_lower < 6:
            is_max_filtered[iy, ix] = False

    return is_min_filtered, is_max_filtered


MAX_EXTREMA_MIN = 2   # 最多标注的极小值个数
MAX_EXTREMA_MAX = 1   # 最多标注的极大值个数


def _mark_local_extrema(ax, Xi, Yi, Zi):
    is_min, is_max = _find_local_extrema(Zi)

    # 收集极小值, 按 z 升序取最显著的几个
    mins = []
    for iy, ix in zip(*np.where(is_min)):
        mins.append((Zi[iy, ix], iy, ix))
    mins.sort(key=lambda t: t[0])
    for z, iy, ix in mins[:MAX_EXTREMA_MIN]:
        x, y = Xi[iy, ix], Yi[iy, ix]
        ax.plot(x, y, 'v', color='white', ms=5, mew=0.8,
                mec='#0D47A1', zorder=6)
        va_min = 'top' if PES_EXTREMA_MIN_OFFSET[1] < 0 else 'bottom'
        ax.annotate(
            f'{z:.1f}', (x, y), textcoords='offset points',
            xytext=PES_EXTREMA_MIN_OFFSET,
            fontsize=FS_PES_EXTREMA, ha='center', va=va_min, color='#0D47A1',
            fontweight='bold', annotation_clip=True,
            bbox=dict(boxstyle='round,pad=0.1', fc='white',
                      ec='#0D47A1', lw=0.4, alpha=0.85))

    # 收集极大值, 按 z 降序取最显著的几个
    maxs = []
    for iy, ix in zip(*np.where(is_max)):
        maxs.append((Zi[iy, ix], iy, ix))
    maxs.sort(key=lambda t: -t[0])
    for z, iy, ix in maxs[:MAX_EXTREMA_MAX]:
        x, y = Xi[iy, ix], Yi[iy, ix]
        ax.plot(x, y, '^', color='white', ms=5, mew=0.8,
                mec='#B71C1C', zorder=6)
        va_max = 'top' if PES_EXTREMA_MAX_OFFSET[1] < 0 else 'bottom'
        ax.annotate(
            f'{z:.1f}', (x, y), textcoords='offset points',
            xytext=PES_EXTREMA_MAX_OFFSET,
            fontsize=FS_PES_EXTREMA, ha='center', va=va_max, color='#B71C1C',
            fontweight='bold', annotation_clip=True,
            bbox=dict(boxstyle='round,pad=0.1', fc='white',
                      ec='#B71C1C', lw=0.4, alpha=0.85))


def _add_colorbar(fig, ax, mappable, label, fmt='%.1f'):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.08)
    cbar = fig.colorbar(mappable, cax=cax, format=fmt)
    cbar.set_label(label, fontsize=FS_PES_CBLABEL)
    cbar.ax.tick_params(labelsize=FS_PES_CBTICK)
    return cbar


def _setup_pes_ax(ax):
    ax.set_aspect('equal')
    ax.xaxis.set_major_locator(mticker.MaxNLocator(6))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(6))
    ax.set_xlabel(r'$d_x$ (Å)', fontsize=FS_PES_LABEL)
    ax.set_ylabel(r'$d_y$ (Å)', fontsize=FS_PES_LABEL)
    ax.tick_params(labelsize=FS_PES_TICK)


def _plot_single_pes(Xi, Yi, Zi_dft, Zi_apgnn, Zi_diff,
                     mae, material, stack, dz):
    """单个 dz 切面, PES_SHOW_DIFF 控制是否显示差值面板"""
    title_mat = _format_title(material, stack)

    vmin = np.nanmin([np.nanmin(Zi_dft), np.nanmin(Zi_apgnn)])
    vmax = np.nanmax([np.nanmax(Zi_dft), np.nanmax(Zi_apgnn)])
    levels_e = np.linspace(vmin, vmax, N_CONTOURF)

    if PES_SHOW_DIFF:
        # ── 三列: [DFT][APGNN][cb_ab]  gap  [Diff][cb_c] ──
        diff_abs = max(abs(np.nanmin(Zi_diff)), abs(np.nanmax(Zi_diff)), 0.1)
        norm_diff = TwoSlopeNorm(vmin=-diff_abs, vcenter=0, vmax=diff_abs)
        levels_d = np.linspace(-diff_abs, diff_abs, N_CONTOURF)

        fig = plt.figure(figsize=(PES_FIG_W3, PES_FIG_H))
        gs_left = gridspec.GridSpec(1, 3, figure=fig,
                                    width_ratios=[1, 1, 0.05], wspace=0.05)
        gs_left.update(left=0.05, right=0.58, top=0.88, bottom=0.08)
        gs_right = gridspec.GridSpec(1, 2, figure=fig,
                                     width_ratios=[1, 0.05], wspace=0.05)
        gs_right.update(left=0.64, right=0.97, top=0.88, bottom=0.08)

        ax_dft = fig.add_subplot(gs_left[0, 0])
        ax_apgnn = fig.add_subplot(gs_left[0, 1])
        cax_ab = fig.add_subplot(gs_left[0, 2])
        ax_diff = fig.add_subplot(gs_right[0, 0])
        cax_c  = fig.add_subplot(gs_right[0, 1])
    else:
        # ── 两列: [DFT][APGNN][cb] ──
        fig = plt.figure(figsize=(PES_FIG_W2, PES_FIG_H))
        gs = gridspec.GridSpec(1, 3, figure=fig,
                               width_ratios=[1, 1, 0.05], wspace=0.08)
        gs.update(left=0.07, right=0.95, top=0.88, bottom=0.08)
        ax_dft = fig.add_subplot(gs[0, 0])
        ax_apgnn = fig.add_subplot(gs[0, 1])
        cax_ab = fig.add_subplot(gs[0, 2])

    # (a) DFT
    im0 = ax_dft.contourf(Xi, Yi, Zi_dft, levels=levels_e,
                           cmap='RdYlBu_r', extend='both')
    if CONTOUR_LINE:
        ax_dft.contour(Xi, Yi, Zi_dft, levels=levels_e[::CONTOUR_STEP],
                       colors='k', linewidths=CONTOUR_LW, alpha=CONTOUR_ALPHA)
    ax_dft.set_title('DFT', fontsize=FS_PES_TITLE, pad=6)
    _mark_local_extrema(ax_dft, Xi, Yi, Zi_dft)
    _setup_pes_ax(ax_dft)
    _label(ax_dft, '(a)', x=-0.15, y=1.04, fs=FS_PES_PANEL)

    # (b) APGNN
    im1 = ax_apgnn.contourf(Xi, Yi, Zi_apgnn, levels=levels_e,
                           cmap='RdYlBu_r', extend='both')
    if CONTOUR_LINE:
        ax_apgnn.contour(Xi, Yi, Zi_apgnn, levels=levels_e[::CONTOUR_STEP],
                       colors='k', linewidths=CONTOUR_LW, alpha=CONTOUR_ALPHA)
    ax_apgnn.set_title('APGNN', fontsize=FS_PES_TITLE, pad=6)
    _mark_local_extrema(ax_apgnn, Xi, Yi, Zi_apgnn)
    _setup_pes_ax(ax_apgnn)
    ax_apgnn.set_ylabel('')
    ax_apgnn.tick_params(labelleft=False)
    _label(ax_apgnn, '(b)', x=-0.08, y=1.04, fs=FS_PES_PANEL)

    # (a)(b) shared colorbar
    cb_ab = fig.colorbar(im1, cax=cax_ab)
    cb_ab.set_label(r'$E$ (meV/Å$^2$)', fontsize=FS_PES_CBLABEL)
    cb_ab.ax.tick_params(labelsize=FS_PES_CBTICK)

    # (c) Difference (optional)
    if PES_SHOW_DIFF:
        im2 = ax_diff.contourf(Xi, Yi, Zi_diff, levels=levels_d,
                                cmap='RdBu_r', norm=norm_diff, extend='both')
        if CONTOUR_LINE:
            ax_diff.contour(Xi, Yi, Zi_diff, levels=levels_d[::CONTOUR_STEP],
                            colors='k', linewidths=CONTOUR_LW,
                            alpha=CONTOUR_ALPHA)
        mae_str = f'MAE={mae:.1f}' if not np.isnan(mae) else ''
        ax_diff.set_title(f'APGNN $-$ DFT ({mae_str})',
                          fontsize=FS_PES_TITLE, pad=6)
        _setup_pes_ax(ax_diff)
        ax_diff.set_ylabel('')
        ax_diff.tick_params(labelleft=False)
        _label(ax_diff, '(c)', x=-0.08, y=1.04, fs=FS_PES_PANEL)

        cb_c = fig.colorbar(im2, cax=cax_c)
        cb_c.set_label(r'$\Delta E$ (meV/Å$^2$)', fontsize=FS_PES_CBLABEL)
        cb_c.ax.tick_params(labelsize=FS_PES_CBTICK)

    return fig


def plot_pes_comparison(df_dft, df_apgnn, material, stack, dz_list, save_dir):
    error_records = []

    for dz in dz_list:
        dft_sub = df_dft[np.isclose(df_dft['dz'], dz, atol=0.01)]
        apgnn_sub = df_apgnn[np.isclose(df_apgnn['dz'], dz, atol=0.01)]

        result = _interpolate_to_common_grid(dft_sub, apgnn_sub)
        if result is None:
            print(f'  [WARN] dz={dz:.1f} 数据不足, 跳过')
            continue

        Xi, Yi, Zi_dft, Zi_apgnn = result
        Zi_diff = Zi_apgnn - Zi_dft

        valid = ~(np.isnan(Zi_dft) | np.isnan(Zi_apgnn))
        mae = np.mean(np.abs(Zi_diff[valid])) if valid.any() else np.nan
        rmse = np.sqrt(np.mean(Zi_diff[valid] ** 2)) if valid.any() else np.nan
        if valid.any():
            error_records.append({
                'material': material, 'stack': stack,
                'dz': dz, 'MAE': mae, 'RMSE': rmse})

        fig = _plot_single_pes(Xi, Yi, Zi_dft, Zi_apgnn, Zi_diff,
                               mae, material, stack, dz)
        dz_tag = f'{dz:.1f}'.replace('.', 'p')
        _save(fig, save_dir, f'fig_pes_{material}_{stack}_dz{dz_tag}')

    return error_records


def plot_pes_uncertainty(df_apgnn, material, stack, dz_list, save_dir):
    n_dz = len(dz_list)
    fig, axes = plt.subplots(1, n_dz, figsize=(2.4 * n_dz + 0.8, 2.6))
    if n_dz == 1:
        axes = [axes]

    for i, dz in enumerate(dz_list):
        sub = df_apgnn[np.isclose(df_apgnn['dz'], dz, atol=0.01)]
        if len(sub) < 4:
            continue
        xi = np.linspace(sub['dx'].min(), sub['dx'].max(), N_GRID)
        yi = np.linspace(sub['dy'].min(), sub['dy'].max(), N_GRID)
        Xi, Yi = np.meshgrid(xi, yi)
        Zi = griddata(sub[['dx', 'dy']].values,
                      sub['predict_std'].values,
                      (Xi, Yi), method='cubic')

        im = axes[i].contourf(Xi, Yi, Zi, levels=20, cmap='YlOrRd')
        axes[i].contour(Xi, Yi, Zi, levels=8, colors='k',
                        linewidths=0.25, alpha=0.3)
        axes[i].set_title(f'$d_z$={dz:.1f} Å', fontsize=8)
        _add_colorbar(fig, axes[i], im, r'$\sigma$ (meV/Å$^2$)')
        axes[i].set_aspect('equal')
        axes[i].set_xlabel(r'$d_x$ (Å)', fontsize=8)
        if i == 0:
            axes[i].set_ylabel(r'$d_y$ (Å)', fontsize=8)
        else:
            axes[i].tick_params(labelleft=False)

    title_mat = _format_title(material, stack)
    fig.suptitle(
        f'{title_mat} — APGNN Prediction Uncertainty ($\\sigma$)',
        fontsize=9, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, save_dir, f'fig_pes_uncertainty_{material}_{stack}')


# ═══════════════════════════════════════════════════════════════
#  写作辅助摘要
# ═══════════════════════════════════════════════════════════════

def write_summary_txt(energy_metrics, barrier_metrics, pes_errors, save_dir):
    lines = []
    w = lines.append

    w('=' * 70)
    w('  DFT-APGNN 验证 — 写作辅助摘要')
    w('=' * 70)

    if energy_metrics:
        w('\n■ 高对称点 E(dz) 拟合比较 (meV/atom)')
        for m in energy_metrics:
            lbl = f"{MATERIAL} ({_stack_angle(m['stack'])})"
            w(f"  [{lbl}]  MAE = {m['MAE']:.2f}, "
              f"RMSE = {m['RMSE']:.2f}, R² = {m['R2']:.4f}")
            w(f"          Δd_eq = {m['Delta_d_eq']:.3f} Å, "
              f"ΔE_eq = {m['Delta_E_eq']:.2f} meV/atom")

    if barrier_metrics:
        w('\n■ 滑移势垒比较 (meV/atom)')
        for m in barrier_metrics:
            lbl = f"{MATERIAL} ({_stack_angle(m['stack'])})"
            w(f"  [{lbl}]  MAE = {m['MAE']:.2f}, "
              f"RMSE = {m['RMSE']:.2f}, "
              f"Rel. Err = {m['MeanRelErr%']:.1f}%")

    if pes_errors:
        w('\n■ 2D PES 对比误差 (meV/Å²)')
        for e in pes_errors:
            lbl = f"{e['material']} ({_stack_angle(e['stack'])})"
            w(f"  [{lbl}  dz={e['dz']:.1f}]  "
              f"MAE = {e['MAE']:.2f}, RMSE = {e['RMSE']:.2f}")

    w('\n' + '=' * 70)
    w('  建议论文图名 (Figure Captions)')
    w('=' * 70)

    stk_labels = [_format_title(MATERIAL, s) for s in STACKS]
    panel_desc = ' and '.join(
        f'({chr(97+i)}) {lbl}' for i, lbl in enumerate(stk_labels))

    w('\nfig_energy_vs_dz.pdf')
    w('  Figure X. Interlayer binding energy at the high-symmetry point')
    w('  (dx = dy = 0) as a function of interlayer distance dz for')
    w(f'  {panel_desc}.')
    w('  Solid curves: Morse potential fit; open symbols: fitted data points.')
    w('  Blue = DFT, red = APGNN; shaded band = APGNN ±σ uncertainty.')

    w('\nfig_energy_parity.pdf')
    w('  Figure X. Parity plot of APGNN-predicted vs DFT-calculated interlayer')
    w(f'  energies for all matched grid points of {panel_desc}.')
    w('  Points colored by dz.')

    w('\nfig_barrier_vs_dz.pdf')
    w('  Figure X. Sliding energy barrier as a function of')
    w(f'  interlayer distance dz for {panel_desc}.')

    w('\nfig_energy_barrier_combined.pdf')
    stk_row_desc = ', '.join(
        f'row {i+1}: {_format_title(MATERIAL, s)}' for i, s in enumerate(STACKS))
    w(f'  Figure X. Combined view of binding energy (left) and sliding barrier')
    w(f'  (right) vs interlayer distance dz ({stk_row_desc}).')
    w('  Blue = DFT, red = APGNN.')

    w('\nfig_barrier_envelope.pdf')
    w('  Figure X. Energy envelope (min/max across all lateral displacements)')
    w(f'  as a function of dz for {panel_desc}.')

    w('\n' + '=' * 70)
    w('  [END]')
    w('=' * 70)

    txt_path = os.path.join(save_dir, 'writing_notes.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  写作辅助摘要已保存: {txt_path}')


# ═══════════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    # 固定随机种子，确保 curve_fit / RBF / spline 结果可复现
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    os.chdir(os.path.join(os.path.dirname(__file__), '..'))
    print(f'工作目录: {os.getcwd()}')

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)

    # ── Part A: Energy vs dz ──────────────────────────────────
    print('\n[1/8] 绘制高对称点 E(dz) 对比 ...')
    energy_data = load_energy_data()
    for stack in STACKS:
        n_dft = len(energy_data[stack]['dft'])
        n_apgnn = len(energy_data[stack]['apgnn'])
        print(f'  [{stack}] DFT: {n_dft} 条, APGNN: {n_apgnn} 条')
    energy_metrics = plot_energy_vs_dz(energy_data, SAVE_DIR)

    print('[2/8] 绘制 parity plot ...')
    plot_energy_parity(energy_data, SAVE_DIR)

    print('[3/8] 绘制误差 vs dz ...')
    plot_error_vs_dz(energy_data, SAVE_DIR)

    # ── Part B: Barrier ───────────────────────────────────────
    print('\n[4/8] 绘制滑移势垒 vs dz ...')
    barrier_data = load_barrier_data()
    all_stats = {}
    for stack in STACKS:
        st = compute_barrier_stats(barrier_data[stack]['dft'],
                                   barrier_data[stack]['apgnn'])
        all_stats[stack] = st
        print(f'  [{stack}] {len(st)} 个 dz 切面, '
              f'DFT barrier: {st["dft_barrier"].min():.2f}~'
              f'{st["dft_barrier"].max():.2f} meV/Å²')
    barrier_metrics = plot_barrier_vs_dz(barrier_data, all_stats, SAVE_DIR)

    print('[5/8] 绘制 min/max 能量包络 ...')
    plot_barrier_envelope(barrier_data, all_stats, SAVE_DIR)

    print('[6/8] 绘制能量+势垒合并图 ...')
    plot_combined_energy_barrier(energy_data, all_stats, SAVE_DIR)

    # ── Part C: 2D PES ────────────────────────────────────────
    print('\n[7/8] 绘制 2D PES 对比图 ...')
    all_pes_errors = []
    for material, stack, dz_list in PES_TASKS:
        print(f'  [{material}_{stack}] ...')
        df_dft, df_apgnn = load_pes_data(material, stack, dz_list)
        print(f'    DFT: {len(df_dft)} 条, APGNN: {len(df_apgnn)} 条')
        errors = plot_pes_comparison(df_dft, df_apgnn, material, stack,
                                    dz_list, SAVE_DIR)
        all_pes_errors.extend(errors)
        plot_pes_uncertainty(df_apgnn, material, stack, dz_list, SAVE_DIR)

    if all_pes_errors:
        pd.DataFrame(all_pes_errors).to_csv(
            os.path.join(CSV_DIR, 'pes_error_summary.csv'),
            index=False, float_format='%.4f')

    # ── 写作辅助摘要 ──────────────────────────────────────────
    print('\n[8/8] 生成写作辅助摘要 ...')
    write_summary_txt(energy_metrics, barrier_metrics,
                      all_pes_errors, SAVE_DIR)

    print(f'\n全部完成! 输出目录: {SAVE_DIR}')
