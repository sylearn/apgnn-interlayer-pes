"""
TOC 封面用 PES 热力图 — 平行四边形区域, 纯展示, 无文字

依据 APGNN 对 MoS2 的预测数据 (固定 dz 切面), 在晶格平行四边形
区域内绘制 2D 填充等高线 + 黑色等高线 + 黑色边框。
同时输出 PDF 与 PNG, 可直接插入 LaTeX。

用法:
  cd 项目根目录
  python 08_toc/make_toc_pes.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, zoom

# ═══════════════════════════════════════════════════════════════
#  配置
# ═══════════════════════════════════════════════════════════════
DFT_FILE = os.path.join('result', 'valid',
                        'interlayer_energy_grid_0.5_2_5_0.1.csv')

INFO     = 'C_AA_0'     # DFT 数据 info 字段
DZ       = 2.8

SAVE_DIR = 'result/toc'
OUT_NAME = 'fig_toc_pes'

# ─── 晶格顶点 (None=自动从数据推断) ──────────────────────────
PARA_VERTS = None

# ─── 渲染 ─────────────────────────────────────────────────────
N_GRID        = 100     # 插值网格密度
SMOOTH        = 4.0     # 高斯平滑
PDF_DPI       = 600
PNG_DPI       = 600

# ─── 外观 ─────────────────────────────────────────────────────
CMAP          = 'RdYlBu_r'
N_CONTOURF    = 256     # 填充分级数
N_CONTOUR     = 0      # 黑色等高线条数 (0=关闭)
CONTOUR_LW    = 0.2
CONTOUR_ALPHA = 0.35
BORDER_LW     = 0.5     # 平行四边形边框线宽
BORDER_COLOR  = 'black'
MARGIN        = 0.3     # 四周留白 (Å)
BG_COLOR      = 'white' # 背景色


# ═══════════════════════════════════════════════════════════════
#  数据 → 平滑势能面
# ═══════════════════════════════════════════════════════════════
def load_surface():
    global PARA_VERTS
    df = pd.read_csv(DFT_FILE)
    sub = df[(df['info'] == INFO) & (np.isclose(df['dz'], DZ, atol=0.01))]
    if len(sub) < 4:
        raise ValueError(f'{INFO} dz={DZ} 切面数据不足: {len(sub)} 点')
    xy = sub[['dx', 'dy']].values
    E = sub['interlayer_energy'].values

    if PARA_VERTS is None:
        row0 = sub[sub['dy'].abs() < 0.01]
        ymax = sub['dy'].max()
        rowmax = sub[np.isclose(sub['dy'], ymax, atol=0.01)]
        PARA_VERTS = np.array([
            [row0['dx'].min(), 0],
            [row0['dx'].max(), 0],
            [rowmax['dx'].max(), ymax],
            [rowmax['dx'].min(), ymax],
        ])
        print(f'  自动推断晶格顶点: {PARA_VERTS.tolist()}')
    return xy, E


def build_grid(xy, E):
    verts = PARA_VERTS
    x0 = verts[:, 0].min() - MARGIN
    x1 = verts[:, 0].max() + MARGIN
    y0 = verts[:, 1].min() - MARGIN
    y1 = verts[:, 1].max() + MARGIN

    dx_vals = np.sort(np.unique(xy[:, 0]))
    dy_vals = np.sort(np.unique(xy[:, 1]))
    nx, ny = len(dx_vals), len(dy_vals)

    is_rect = (nx * ny == len(xy))

    if is_rect:
        Z_raw = np.full((ny, nx), np.nan)
        for (x, y), e in zip(xy, E):
            ix = np.searchsorted(dx_vals, x)
            iy = np.searchsorted(dy_vals, y)
            Z_raw[iy, ix] = e
        factor = N_GRID / max(nx, ny)
        Z = zoom(Z_raw, factor, order=3, mode='nearest')
        xi = np.linspace(x0, x1, Z.shape[1])
        yi = np.linspace(y0, y1, Z.shape[0])
        Xi, Yi = np.meshgrid(xi, yi)
    else:
        xi = np.linspace(x0, x1, N_GRID)
        yi = np.linspace(y0, y1, N_GRID)
        Xi, Yi = np.meshgrid(xi, yi)
        Z = griddata(xy, E, (Xi, Yi), method='cubic')
        mask_nan = np.isnan(Z)
        if mask_nan.any():
            Z[mask_nan] = griddata(xy, E, (Xi, Yi), method='nearest')[mask_nan]

    if SMOOTH > 0:
        Z = gaussian_filter(Z, sigma=SMOOTH, mode='nearest')
    return Xi, Yi, Z


# ═══════════════════════════════════════════════════════════════
#  绘制
# ═══════════════════════════════════════════════════════════════
def plot_toc(Xi, Yi, Z):
    verts = PARA_VERTS

    # 画布尺寸按真实比例 + 留白
    xspan = verts[:, 0].max() - verts[:, 0].min() + 2 * MARGIN
    yspan = verts[:, 1].max() - verts[:, 1].min() + 2 * MARGIN
    scale = 4.5 / max(xspan, yspan)
    fig, ax = plt.subplots(figsize=(xspan * scale, yspan * scale))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    # 平行四边形裁剪路径
    clip_poly = Polygon(verts, closed=True, transform=ax.transData,
                        fc='none', ec='none')
    ax.add_patch(clip_poly)

    # 填充等高线
    levels_f = np.linspace(np.nanmin(Z), np.nanmax(Z), N_CONTOURF)
    cf = ax.contourf(Xi, Yi, Z, levels=levels_f, cmap=CMAP, extend='both')
    cf.set_edgecolor('face')
    for coll in cf.get_paths() if hasattr(cf, 'get_paths') else []:
        pass
    # 裁剪到平行四边形
    for artist in ax.collections:
        artist.set_clip_path(clip_poly)

    # 黑色等高线
    if N_CONTOUR > 0:
        cs = ax.contour(Xi, Yi, Z, levels=N_CONTOUR, colors='black',
                        linewidths=CONTOUR_LW, alpha=CONTOUR_ALPHA,
                        linestyles='dashed')
        for artist in cs.collections if hasattr(cs, 'collections') else [cs]:
            try:
                artist.set_clip_path(clip_poly)
            except Exception:
                pass

    # 平行四边形边框
    border = Polygon(verts, closed=True, fc='none',
                     ec=BORDER_COLOR, lw=BORDER_LW, zorder=10)
    ax.add_patch(border)

    # 显示范围 = 平行四边形 + 留白
    ax.set_xlim(verts[:, 0].min() - MARGIN, verts[:, 0].max() + MARGIN)
    ax.set_ylim(verts[:, 1].min() - MARGIN, verts[:, 1].max() + MARGIN)
    ax.set_aspect('equal')
    ax.axis('off')

    os.makedirs(SAVE_DIR, exist_ok=True)
    pdf = os.path.join(SAVE_DIR, f'{OUT_NAME}.pdf')
    png = os.path.join(SAVE_DIR, f'{OUT_NAME}.png')
    kw = dict(bbox_inches='tight', pad_inches=0.05, facecolor=BG_COLOR)
    fig.savefig(pdf, dpi=PDF_DPI, backend='pdf', **kw)
    fig.savefig(png, dpi=PNG_DPI, **kw)
    plt.close(fig)
    print(f'  已保存: {pdf}')
    print(f'  已保存: {png}')


# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..'))
    print(f'工作目录: {os.getcwd()}')
    print(f'数据: {INFO}  dz={DZ} Å (DFT)')

    xy, E = load_surface()
    print(f'  原始网格点: {len(xy)}, E 范围: {E.min():.2f} ~ {E.max():.2f}')

    Xi, Yi, Z = build_grid(xy, E)
    plot_toc(Xi, Yi, Z)
    print('\n完成!')
