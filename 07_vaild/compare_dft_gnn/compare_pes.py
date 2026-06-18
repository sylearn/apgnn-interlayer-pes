"""
比较 DFT 与 GNN 预测的势能面 (PES) 差异

对指定的 (材料, 堆叠, dz 列表) 组合绘制:
  - DFT 2D PES 等高线
  - GNN 2D PES 等高线 (共享色标)
  - GNN − DFT 差值图 (以零为中心的发散色标)
  - DFT / GNN 面板标注所有局部极值点

因 DFT 和 GNN 的 (dx, dy) 网格不同, 使用 scipy.interpolate.griddata
在重叠区域插值到统一的规则网格后进行比较。

生成图表 (每个 dz 切面单独一张):
  - pes_{material}_{stack}_dz{X}p{Y}.png   (对比图)
  - pes_uncertainty_{material}_{stack}.png  (不确定度)
  - pes_error_summary.csv

输入:
  - result/valid/interlayer_energy_grid_0.5_2_5_0.1.csv
  - result/pred/.../results_{material}_{stack}_detailed.csv

输出:
  - result/valid/compare_dft_gnn/03_pes/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import griddata, RBFInterpolator
from scipy.spatial import Delaunay
from scipy.ndimage import minimum_filter, maximum_filter, binary_erosion
from scipy.ndimage import gaussian_filter
import os

# ══════════════════════════════════════════════════════════
#  参数设置 (按需修改)
# ══════════════════════════════════════════════════════════

PES_TASKS = [
    ("MoS2", "AA_0",   [2.5, 2.6, 2.7, 2.8, 2.9, 3.0,3.1,3.2,3.3]),
    ("MoS2", "AA_180", [3, 3.3, 3.6]),
]

N_GRID = 200
EXTREMA_NEIGHBORHOOD = 15   # 局部极值检测邻域 (像素)
EXTREMA_EROSION = 4         # 排除边界内侧的像素数

# ── 插值方法 ──
#   "cubic"  : griddata 分片三次插值 (快，但可能不够光滑)
#   "rbf"    : RBF 径向基函数插值 (全局光滑，更适合势能面)
INTERP_METHOD = "cubic"
RBF_KERNEL = "thin_plate_spline"  # RBF 核: thin_plate_spline / gaussian / multiquadric
RBF_SMOOTHING = 1.0               # 0 = 精确插值; >0 = 允许一定平滑 (降噪, 推荐 0.3~2.0)
SMOOTH_SIGMA = 2.5                # 插值后高斯平滑 sigma (像素); 0 = 不做; 推荐 1.0~2.5

# ── 等高线控制 ──
N_CONTOURF = 200             # contourf 填色分级数
CONTOUR_LINE = True         # 是否叠加黑色等高线
CONTOUR_STEP = 5            # 每隔几个 level 画一条等高线 (越大越稀疏)
CONTOUR_LW = 0.3            # 等高线线宽
CONTOUR_ALPHA = 0.3         # 等高线透明度

# ══════════════════════════════════════════════════════════
#  路径配置
# ══════════════════════════════════════════════════════════
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DFT_FILE = os.path.join(PROJ_ROOT, "result", "valid",
                        "interlayer_energy_grid_0.5_2_5_0.1.csv")
GNN_RUN_ID = "20260303_155328_9463cf99" #10个样本
#GNN_RUN_ID = "20260305_143943_0f0e43ad" #20个样本，训练比例0.5
GNN_DIR = os.path.join(PROJ_ROOT, "result", "pred",
                       GNN_RUN_ID, "results")
OUTPUT_DIR = os.path.join(PROJ_ROOT, "result", "valid", "compare_dft_gnn",GNN_RUN_ID, "03_pes")


# ── 全局绘图风格 ─────────────────────────────────────────
_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
}


# ── 数据加载 ─────────────────────────────────────────────
def load_task_data(material, stack, dz_list):
    df_dft_all = pd.read_csv(DFT_FILE)
    info_key = f"{material}_{stack}"
    df_dft = df_dft_all[df_dft_all["info"] == info_key].copy()

    gnn_path = os.path.join(GNN_DIR, f"results_{info_key}_detailed.csv")
    df_gnn = pd.read_csv(gnn_path)

    dz_set = set(round(d, 2) for d in dz_list)
    df_dft = df_dft[df_dft["dz"].round(2).isin(dz_set)]
    df_gnn = df_gnn[df_gnn["dz"].round(2).isin(dz_set)]
    return df_dft, df_gnn


def _interp_surface(xy, z, Xi, Yi, hull_mask=None):
    """根据 INTERP_METHOD 对散点数据插值到规则网格，凸包外置 NaN"""
    pts_query = np.column_stack([Xi.ravel(), Yi.ravel()])

    if INTERP_METHOD == "rbf":
        rbf = RBFInterpolator(
            xy, z,
            kernel=RBF_KERNEL,
            smoothing=RBF_SMOOTHING,
        )
        Zi = rbf(pts_query).reshape(Xi.shape)
    else:
        Zi = griddata(xy, z, (Xi, Yi), method="cubic")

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


def interpolate_to_common_grid(dft_sub, gnn_sub):
    if len(dft_sub) < 4 or len(gnn_sub) < 4:
        return None
    x_min = max(dft_sub["dx"].min(), gnn_sub["dx"].min())
    x_max = min(dft_sub["dx"].max(), gnn_sub["dx"].max())
    y_min = max(dft_sub["dy"].min(), gnn_sub["dy"].min())
    y_max = min(dft_sub["dy"].max(), gnn_sub["dy"].max())
    if x_min >= x_max or y_min >= y_max:
        return None
    xi = np.linspace(x_min, x_max, N_GRID)
    yi = np.linspace(y_min, y_max, N_GRID)
    Xi, Yi = np.meshgrid(xi, yi)
    pts_query = np.column_stack([Xi.ravel(), Yi.ravel()])

    hull_dft = Delaunay(dft_sub[["dx", "dy"]].values)
    hull_gnn = Delaunay(gnn_sub[["dx", "dy"]].values)
    inside = ((hull_dft.find_simplex(pts_query) >= 0) &
              (hull_gnn.find_simplex(pts_query) >= 0))
    hull_mask = inside.reshape(Xi.shape)

    Zi_dft = _interp_surface(
        dft_sub[["dx", "dy"]].values,
        dft_sub["interlayer_energy"].values, Xi, Yi, hull_mask)
    Zi_gnn = _interp_surface(
        gnn_sub[["dx", "dy"]].values,
        gnn_sub["predict_mean"].values, Xi, Yi, hull_mask)
    return Xi, Yi, Zi_dft, Zi_gnn


# ── 局部极值检测与标注 ───────────────────────────────────
def _find_local_extrema(Zi):
    """
    在 2D 插值面上检测所有局部极小和极大值。
    通过 binary_erosion 排除数据边界, 避免伪极值。
    """
    valid = ~np.isnan(Zi)
    if not valid.any():
        return np.zeros_like(valid, dtype=bool), np.zeros_like(valid, dtype=bool)
    interior = binary_erosion(valid, iterations=EXTREMA_EROSION)

    Zi_pad_min = np.where(valid, Zi, np.inf)
    is_min = (minimum_filter(Zi_pad_min, size=EXTREMA_NEIGHBORHOOD) == Zi_pad_min) & interior

    Zi_pad_max = np.where(valid, Zi, -np.inf)
    is_max = (maximum_filter(Zi_pad_max, size=EXTREMA_NEIGHBORHOOD) == Zi_pad_max) & interior

    return is_min, is_max


def _mark_local_extrema(ax, Xi, Yi, Zi):
    """在 PES 面板上标注所有局部极小值 (▽) 和局部极大值 (△)"""
    is_min, is_max = _find_local_extrema(Zi)

    for iy, ix in zip(*np.where(is_min)):
        x, y, z = Xi[iy, ix], Yi[iy, ix], Zi[iy, ix]
        ax.plot(x, y, "v", color="white", ms=7, mew=1.0, mec="#0D47A1", zorder=6)
        ax.annotate(
            f"{z:.1f}", (x, y), textcoords="offset points", xytext=(0, -11),
            fontsize=8, ha="center", va="top", color="#0D47A1",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#0D47A1",
                      lw=0.6, alpha=0.88))

    for iy, ix in zip(*np.where(is_max)):
        x, y, z = Xi[iy, ix], Yi[iy, ix], Zi[iy, ix]
        ax.plot(x, y, "^", color="white", ms=7, mew=1.0, mec="#B71C1C", zorder=6)
        ax.annotate(
            f"{z:.1f}", (x, y), textcoords="offset points", xytext=(0, 8),
            fontsize=8, ha="center", va="bottom", color="#B71C1C",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#B71C1C",
                      lw=0.6, alpha=0.88))


# ── 辅助: 添加 colorbar ─────────────────────────────────
def _add_colorbar(fig, ax, mappable, label, fmt="%.1f"):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.08)
    cbar = fig.colorbar(mappable, cax=cax, format=fmt)
    cbar.set_label(label, fontsize=11)
    cbar.ax.tick_params(labelsize=9)
    return cbar


# ── PES 对比图 (每个 dz 单独一张, 2 行布局) ──────────────
def _setup_ax(ax):
    """统一设置子图样式"""
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(6))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(6))
    ax.set_xlabel(r"$d_x$ (Å)", fontsize=13)
    ax.set_ylabel(r"$d_y$ (Å)", fontsize=13)


def _plot_single_dz(Xi, Yi, Zi_dft, Zi_gnn, Zi_diff,
                    mae, material, stack, dz):
    """绘制单个 dz 切面: 第一行 DFT+GNN, 第二行 Difference 居中"""
    import matplotlib.gridspec as gridspec

    title_mat = material.replace("2", "$_2$") if "2" in material else material

    # ── 势垒 (corrugation) ──
    barrier_dft = np.nanmax(Zi_dft) - np.nanmin(Zi_dft)
    barrier_gnn = np.nanmax(Zi_gnn) - np.nanmin(Zi_gnn)

    # ── 色标范围 ──
    vmin = np.nanmin([np.nanmin(Zi_dft), np.nanmin(Zi_gnn)])
    vmax = np.nanmax([np.nanmax(Zi_dft), np.nanmax(Zi_gnn)])
    levels_e = np.linspace(vmin, vmax, N_CONTOURF)

    diff_abs = max(abs(np.nanmin(Zi_diff)), abs(np.nanmax(Zi_diff)), 0.1)
    norm_diff = TwoSlopeNorm(vmin=-diff_abs, vcenter=0, vmax=diff_abs)
    levels_d = np.linspace(-diff_abs, diff_abs, N_CONTOURF)

    # ── 布局: 上方两列, 下方居中一列 ──
    fig = plt.figure(figsize=(12, 11))
    gs = gridspec.GridSpec(2, 4, figure=fig,
                           hspace=0.25, wspace=0.15,
                           height_ratios=[1, 1])
    ax_dft  = fig.add_subplot(gs[0, 0:2])
    ax_gnn  = fig.add_subplot(gs[0, 2:4])
    ax_diff = fig.add_subplot(gs[1, 1:3])

    # ── DFT ──
    im0 = ax_dft.contourf(Xi, Yi, Zi_dft, levels=levels_e,
                           cmap="RdYlBu_r", extend="both")
    if CONTOUR_LINE:
        ax_dft.contour(Xi, Yi, Zi_dft, levels=levels_e[::CONTOUR_STEP],
                       colors="k", linewidths=CONTOUR_LW, alpha=CONTOUR_ALPHA)
    ax_dft.set_title(f"DFT   (barrier = {barrier_dft:.1f} meV/Å$^2$)",
                     fontsize=13, pad=10)
    _mark_local_extrema(ax_dft, Xi, Yi, Zi_dft)
    _setup_ax(ax_dft)
    # 隐形占位，使 DFT 与 GNN 绘图区等宽
    _spacer = make_axes_locatable(ax_dft).append_axes("right", size="5%", pad=0.08)
    _spacer.set_visible(False)

    # ── GNN ──
    im1 = ax_gnn.contourf(Xi, Yi, Zi_gnn, levels=levels_e,
                           cmap="RdYlBu_r", extend="both")
    if CONTOUR_LINE:
        ax_gnn.contour(Xi, Yi, Zi_gnn, levels=levels_e[::CONTOUR_STEP],
                       colors="k", linewidths=CONTOUR_LW, alpha=CONTOUR_ALPHA)
    _add_colorbar(fig, ax_gnn, im1, r"$E$ (meV/Å$^2$)")
    ax_gnn.set_title(f"GNN   (barrier = {barrier_gnn:.1f} meV/Å$^2$)",
                     fontsize=13, pad=10)
    _mark_local_extrema(ax_gnn, Xi, Yi, Zi_gnn)
    _setup_ax(ax_gnn)
    ax_gnn.set_ylabel("")
    ax_gnn.tick_params(labelleft=False)

    # ── Difference ──
    im2 = ax_diff.contourf(Xi, Yi, Zi_diff, levels=levels_d,
                            cmap="RdBu_r", norm=norm_diff, extend="both")
    if CONTOUR_LINE:
        ax_diff.contour(Xi, Yi, Zi_diff, levels=levels_d[::CONTOUR_STEP],
                        colors="k", linewidths=CONTOUR_LW, alpha=CONTOUR_ALPHA)
    mae_str = f"MAE = {mae:.1f}" if not np.isnan(mae) else ""
    ax_diff.set_title(f"GNN $-$ DFT   ({mae_str})",
                      fontsize=13, pad=10)
    _add_colorbar(fig, ax_diff, im2, r"$\Delta E$ (meV/Å$^2$)")
    _setup_ax(ax_diff)

    fig.suptitle(f"{title_mat}  {stack}     $d_z$ = {dz:.1f} Å",
                 fontsize=15, fontweight="bold", y=0.98)
    return fig


def plot_pes_comparison(df_dft, df_gnn, material, stack, dz_list):
    error_records = []

    with plt.rc_context(_RC):
        for dz in dz_list:
            dft_sub = df_dft[np.isclose(df_dft["dz"], dz, atol=0.01)]
            gnn_sub = df_gnn[np.isclose(df_gnn["dz"], dz, atol=0.01)]

            result = interpolate_to_common_grid(dft_sub, gnn_sub)
            if result is None:
                print(f"  [WARN] dz={dz:.1f} 数据不足, 跳过")
                continue

            Xi, Yi, Zi_dft, Zi_gnn = result
            Zi_diff = Zi_gnn - Zi_dft

            valid = ~(np.isnan(Zi_dft) | np.isnan(Zi_gnn))
            mae = np.mean(np.abs(Zi_diff[valid])) if valid.any() else np.nan
            rmse = np.sqrt(np.mean(Zi_diff[valid] ** 2)) if valid.any() else np.nan
            if valid.any():
                error_records.append({
                    "material": material, "stack": stack,
                    "dz": dz, "MAE": mae, "RMSE": rmse})

            fig = _plot_single_dz(Xi, Yi, Zi_dft, Zi_gnn, Zi_diff,
                                  mae, material, stack, dz)

            dz_tag = f"{dz:.1f}".replace(".", "p")
            out = os.path.join(
                OUTPUT_DIR,
                f"pes_{material}_{stack}_dz{dz_tag}.png")
            fig.savefig(out, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"[INFO] 已保存: {out}")

    return error_records


# ── GNN 不确定度图 ───────────────────────────────────────
def plot_uncertainty(df_gnn, material, stack, dz_list):
    n_dz = len(dz_list)

    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, n_dz, figsize=(2.6 * n_dz + 0.8, 2.8))
        if n_dz == 1:
            axes = [axes]

        for i, dz in enumerate(dz_list):
            sub = df_gnn[np.isclose(df_gnn["dz"], dz, atol=0.01)]
            if len(sub) < 4:
                continue
            xi = np.linspace(sub["dx"].min(), sub["dx"].max(), N_GRID)
            yi = np.linspace(sub["dy"].min(), sub["dy"].max(), N_GRID)
            Xi, Yi = np.meshgrid(xi, yi)
            Zi = griddata(sub[["dx", "dy"]].values,
                          sub["predict_std"].values,
                          (Xi, Yi), method="cubic")

            im = axes[i].contourf(Xi, Yi, Zi, levels=20, cmap="YlOrRd")
            axes[i].contour(Xi, Yi, Zi, levels=8, colors="k",
                            linewidths=0.25, alpha=0.3)
            axes[i].set_title(f"$d_z$={dz:.1f} Å", fontsize=10)
            _add_colorbar(fig, axes[i], im, r"$\sigma$ (meV/Å$^2$)")

            axes[i].set_aspect("equal")
            axes[i].set_xlabel(r"$d_x$ (Å)")
            if i == 0:
                axes[i].set_ylabel(r"$d_y$ (Å)")
            else:
                axes[i].tick_params(labelleft=False)

        title_mat = material.replace("2", "$_2$") if "2" in material else material
        fig.suptitle(
            f"{title_mat}  {stack} — GNN Prediction Uncertainty ($\\sigma$)",
            fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        out = os.path.join(OUTPUT_DIR, f"pes_uncertainty_{material}_{stack}.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] 已保存: {out}")


# ── 主流程 ───────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 60)
    print("比较 DFT 与 GNN: 势能面 (PES)")
    print("=" * 60)
    print(f"  共 {len(PES_TASKS)} 组任务:")
    for mat, stk, dzs in PES_TASKS:
        print(f"    {mat} {stk}  dz = {dzs}")

    all_errors = []
    for material, stack, dz_list in PES_TASKS:
        print(f"\n[{material}_{stack}] 加载数据...")
        df_dft, df_gnn = load_task_data(material, stack, dz_list)
        print(f"  DFT: {len(df_dft)} 条, GNN: {len(df_gnn)} 条")

        errors = plot_pes_comparison(df_dft, df_gnn, material, stack, dz_list)
        all_errors.extend(errors)
        plot_uncertainty(df_gnn, material, stack, dz_list)

    if all_errors:
        df_err = pd.DataFrame(all_errors)
        out_csv = os.path.join(OUTPUT_DIR, "pes_error_summary.csv")
        df_err.to_csv(out_csv, index=False, float_format="%.4f")
        print(f"\n[INFO] PES 误差汇总:")
        print(df_err.to_string(index=False))
        print(f"[INFO] 已保存: {out_csv}")

    print("[DONE] PES 比较完成")


if __name__ == "__main__":
    main()
