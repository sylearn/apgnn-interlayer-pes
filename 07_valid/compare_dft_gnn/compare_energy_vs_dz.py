"""
比较 DFT 与 GNN 预测的层间能量随层间距 (dz) 的变化

材料: MoS2, 堆叠方式: AA_0, AA_180

生成图表:
  1. energy_vs_dz_origin.png  — 高对称点 (dx=0, dy=0) 处的能量 vs dz
  2. energy_error_vs_dz.png   — 匹配网格点后的预测误差 (MAE/RMSE) vs dz
  3. energy_parity.png        — DFT vs GNN 散点对比 (parity plot)

输入:
  - result/valid/interlayer_energy_grid_0.5_2_5_0.1.csv
  - result/pred/20260303_155328_9463cf99/results/results_MoS2_AA_{0,180}_detailed.csv

输出:
  - result/valid/compare_dft_gnn/01_energy/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline
import os

# ══════════════════════════════════════════════════════════
#  参数设置 (按需修改)
# ══════════════════════════════════════════════════════════
DZ_MIN = 2.5          # dz 分析下限 (Å)
DZ_MAX = 4.5         # dz 分析上限 (Å)
STACKS = ["AA_0", "AA_180"]
MATCH_TOL = 0.15      # (dx,dy) 网格匹配容差 (Å)

# ── GNN 曲线拟合 ──
FIT_GNN = True                # 是否对 GNN 数据进行势能曲线拟合
#   "morse"  : Morse 势  E(r) = D*[1 - exp(-a*(r-r0))]^2 + E0
#   "spline" : 平滑样条 (更灵活, 不假设函数形式)
FIT_METHOD = "morse"
FIT_NPTS = 200                # 拟合曲线的插值点数

# ── 平衡距离标注位置 (offset points, 按 stack 独立配置) ──
#   格式: { "stack名": {"DFT": (x, y), "GNN": (x, y)} }
#   (x偏移, y偏移), 正=右/上, 负=左/下
EQ_OFFSETS = {
    "AA_0":   {"DFT": (50, 50), "GNN": (-50, 50)},
    "AA_180": {"DFT": (-50, 100), "GNN": (50, 80)},
}

# ── 拟合曲线量化比较 ──
SHOW_FIT_METRICS = True       # 是否在图中显示拟合比较指标

# ── 坐标轴刻度间距 ──
#   None = 自动; 设数值则固定间距, 如 0.5, 1.0
DZ_TICK_MAJOR = 0.2           # x 轴 (dz) 主刻度间距
E_TICK_MAJOR = None           # y 轴 (energy) 主刻度间距, None=自动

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
OUTPUT_DIR = os.path.join(PROJ_ROOT, "result", "valid", "compare_dft_gnn",GNN_RUN_ID, "01_energy")

COLORS = {"DFT": "#2962FF", "GNN": "#D50000"}

# ── 全局绘图风格 ──
_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.size": 2.5,
    "ytick.minor.size": 2.5,
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.8,
    "legend.frameon": True,
    "legend.edgecolor": "0.8",
    "legend.fontsize": 10,
}


# ── 数据加载与匹配 ───────────────────────────────────────
def load_data():
    """加载并按堆叠方式组织 DFT 和 GNN 数据, 按 dz 范围过滤"""
    df_dft_all = pd.read_csv(DFT_FILE)
    data = {}
    for stack in STACKS:
        df_dft = df_dft_all[df_dft_all["info"] == f"MoS2_{stack}"].copy()
        df_gnn = pd.read_csv(
            os.path.join(GNN_DIR, f"results_MoS2_{stack}_detailed.csv"))
        df_dft = df_dft[(df_dft["dz"] >= DZ_MIN) & (df_dft["dz"] <= DZ_MAX)]
        df_gnn = df_gnn[(df_gnn["dz"] >= DZ_MIN) & (df_gnn["dz"] <= DZ_MAX)]
        data[stack] = {"dft": df_dft, "gnn": df_gnn}
    return data


def match_grid_points(df_dft, df_gnn):
    """
    基于最近邻匹配 DFT 与 GNN 的 (dx, dy) 网格点,
    在相同 dz 上合并为点对点比较数据集。

    两组数据的 (dx, dy) 网格来自同一晶格但精度不同 (DFT 四舍五入到 1 位小数),
    使用 KD-Tree 进行空间匹配。
    """
    dft_xy = df_dft[["dx", "dy"]].drop_duplicates().values
    gnn_xy = df_gnn[["dx", "dy"]].drop_duplicates().values

    tree = cKDTree(dft_xy)
    dists, idxs = tree.query(gnn_xy)

    records = []
    for i, (gnn_dx, gnn_dy) in enumerate(gnn_xy):
        if dists[i] >= MATCH_TOL:
            continue
        dft_dx, dft_dy = dft_xy[idxs[i]]
        dft_sub = df_dft[(df_dft["dx"] == dft_dx) & (df_dft["dy"] == dft_dy)]
        gnn_sub = df_gnn[(df_gnn["dx"] == gnn_dx) & (df_gnn["dy"] == gnn_dy)]
        merged = pd.merge(
            dft_sub[["dz", "interlayer_energy"]],
            gnn_sub[["dz", "predict_mean", "predict_std"]],
            on="dz", how="inner")
        records.append(merged)

    if not records:
        return pd.DataFrame()
    df = pd.concat(records, ignore_index=True)
    df["error"] = df["predict_mean"] - df["interlayer_energy"]
    df["abs_error"] = df["error"].abs()
    return df


# ── GNN 曲线拟合 ─────────────────────────────────────────
def _morse(r, D, a, r0, E0):
    """Morse 势: E(r) = D * [1 - exp(-a*(r - r0))]^2 + E0"""
    return D * (1 - np.exp(-a * (r - r0))) ** 2 + E0


def fit_curve(dz, energy):
    """
    对 energy(dz) 数据进行拟合。
    返回 (dz_fine, E_fine, dz_eq, E_eq, func):
        dz_fine, E_fine — 拟合曲线 (密采样)
        dz_eq, E_eq     — 平衡距离 (能量最小值位置)
        func            — 可调用拟合函数 func(dz_array) -> E_array
    """
    sort_idx = np.argsort(dz)
    dz_s, E_s = np.asarray(dz)[sort_idx], np.asarray(energy)[sort_idx]

    dz_fine = np.linspace(dz_s.min(), dz_s.max(), FIT_NPTS)
    func = None

    if FIT_METHOD == "morse":
        idx_min = np.argmin(E_s)
        p0 = [E_s.max() - E_s.min(), 2.0, dz_s[idx_min], E_s.min()]
        try:
            popt, _ = curve_fit(_morse, dz_s, E_s, p0=p0, maxfev=10000)
            func = lambda r, _p=popt: _morse(r, *_p)
        except RuntimeError:
            print("    [WARN] Morse 拟合未收敛, 回退到 spline")

    if func is None:
        spl = UnivariateSpline(dz_s, E_s, s=len(dz_s) * 0.5)
        func = spl

    E_fine = func(dz_fine)
    idx_eq = np.argmin(E_fine)
    return dz_fine, E_fine, dz_fine[idx_eq], E_fine[idx_eq], func


# ── 标注平衡距离的辅助函数 ───────────────────────────────
def _annotate_eq(ax, dz_eq, E_eq, color, label, offset_pt=(0, 16)):
    """在曲线最低点画点线竖标 + 文字标注"""
    ax.axvline(dz_eq, color=color, ls=(0, (1, 3)), lw=0.9, alpha=0.45)
    ax.annotate(
        f"{label}  $d_{{eq}}$={dz_eq:.2f} Å",
        xy=(dz_eq, E_eq), xytext=offset_pt,
        textcoords="offset points", fontsize=9,
        ha="center", va="bottom", color=color, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                  ec=color, lw=0.6, alpha=0.9))


# ── 拟合曲线量化比较 ─────────────────────────────────────
def _compute_fit_metrics(dz_common, fn_dft, fn_gnn,
                         dz_eq_dft, E_eq_dft, dz_eq_gnn, E_eq_gnn):
    """在公共 dz 网格上比较 DFT 与 GNN 拟合曲线, 返回指标字典"""
    E_dft = fn_dft(dz_common)
    E_gnn = fn_gnn(dz_common)
    diff = E_gnn - E_dft

    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    max_err = np.max(np.abs(diff))
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((E_dft - np.mean(E_dft)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MaxErr": max_err,
        "R2": r2,
        "d_eq_DFT": dz_eq_dft,
        "E_eq_DFT": E_eq_dft,
        "d_eq_GNN": dz_eq_gnn,
        "E_eq_GNN": E_eq_gnn,
        "Delta_d_eq": dz_eq_gnn - dz_eq_dft,
        "Delta_E_eq": E_eq_gnn - E_eq_dft,
    }


# ── Figure 1: 高对称点能量 vs dz ─────────────────────────
def plot_energy_at_origin(data):
    all_metrics = []

    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        for ax, stack in zip(axes, STACKS):
            dft = data[stack]["dft"]
            gnn = data[stack]["gnn"]

            dft_o = dft[(dft["dx"].abs() < 0.05) & (dft["dy"].abs() < 0.05)].sort_values("dz")
            gnn_o = gnn[(gnn["dx"].abs() < 0.05) & (gnn["dy"].abs() < 0.05)].sort_values("dz")

            # ── DFT: 拟合曲线 + 拟合后的数据点 ──
            dft_dz = dft_o["dz"].values
            dft_E = dft_o["interlayer_energy"].values
            fn_dft = None
            if FIT_GNN and len(dft_o) >= 4:
                dz_df, E_df, dz_eq_dft, E_eq_dft, fn_dft = fit_curve(dft_dz, dft_E)
                E_dft_pts = fn_dft(dft_dz)
                ax.plot(dz_df, E_df, "-", color=COLORS["DFT"],
                        lw=1.5, zorder=3)
                ax.plot(dft_dz, E_dft_pts, "o", color=COLORS["DFT"],
                        ms=5, mfc="white", mew=1.2, zorder=5, label="DFT")
            else:
                ax.plot(dft_dz, dft_E, "o-", color=COLORS["DFT"],
                        ms=5, lw=1.5, label="DFT")
                idx_min = np.argmin(dft_E)
                dz_eq_dft, E_eq_dft = dft_dz[idx_min], dft_E[idx_min]

            # ── GNN: 拟合曲线 + 拟合后的数据点 ──
            gnn_dz = gnn_o["dz"].values
            gnn_E = gnn_o["predict_mean"].values
            fn_gnn = None
            if FIT_GNN and len(gnn_o) >= 4:
                dz_gf, E_gf, dz_eq_gnn, E_eq_gnn, fn_gnn = fit_curve(gnn_dz, gnn_E)
                E_gnn_pts = fn_gnn(gnn_dz)
                ax.plot(dz_gf, E_gf, "-", color=COLORS["GNN"],
                        lw=1.5, zorder=3)
                ax.plot(gnn_dz, E_gnn_pts, "s", color=COLORS["GNN"],
                        ms=5, mfc="white", mew=1.2, zorder=5, label="GNN")
            else:
                ax.plot(gnn_dz, gnn_E, "s-", color=COLORS["GNN"],
                        ms=5, lw=1.5, label="GNN")
                idx_min = np.argmin(gnn_E)
                dz_eq_gnn, E_eq_gnn = gnn_dz[idx_min], gnn_E[idx_min]

            # ── 不确定度带 (围绕拟合曲线) ──
            if FIT_GNN and len(gnn_o) >= 4:
                sorted_idx = np.argsort(gnn_dz)
                spl_std = UnivariateSpline(
                    gnn_dz[sorted_idx],
                    gnn_o["predict_std"].values[sorted_idx],
                    s=len(gnn_dz) * 0.3, k=3)
                std_fine = np.maximum(spl_std(dz_gf), 0)
                ax.fill_between(dz_gf, E_gf - std_fine, E_gf + std_fine,
                                alpha=0.12, color=COLORS["GNN"],
                                label=r"GNN $\pm\sigma$")
            else:
                ax.fill_between(
                    gnn_o["dz"],
                    gnn_o["predict_mean"] - gnn_o["predict_std"],
                    gnn_o["predict_mean"] + gnn_o["predict_std"],
                    alpha=0.12, color=COLORS["GNN"],
                    label=r"GNN $\pm\sigma$")

            # ── 量化比较 ──
            if fn_dft is not None and fn_gnn is not None:
                dz_lo = max(dz_df.min(), dz_gf.min())
                dz_hi = min(dz_df.max(), dz_gf.max())
                dz_common = np.linspace(dz_lo, dz_hi, FIT_NPTS)
                metrics = _compute_fit_metrics(
                    dz_common, fn_dft, fn_gnn,
                    dz_eq_dft, E_eq_dft, dz_eq_gnn, E_eq_gnn)
                metrics["stack"] = stack
                all_metrics.append(metrics)

                if SHOW_FIT_METRICS:
                    txt = (f"MAE = {metrics['MAE']:.2f} meV/Å²\n"
                           f"RMSE = {metrics['RMSE']:.2f} meV/Å²\n"
                           f"$R^2$ = {metrics['R2']:.4f}\n"
                           f"$\\Delta d_{{eq}}$ = {metrics['Delta_d_eq']:.3f} Å\n"
                           f"$\\Delta E_{{eq}}$ = {metrics['Delta_E_eq']:.2f} meV/Å²")
                    ax.text(0.97, 0.55, txt, transform=ax.transAxes,
                            fontsize=8.5, ha="right", va="top",
                            family="monospace",
                            bbox=dict(boxstyle="round,pad=0.4",
                                      fc="#F5F5F5", ec="0.7", lw=0.5,
                                      alpha=0.92))

            # ── 标注平衡距离 ──
            offsets = EQ_OFFSETS.get(stack, {"DFT": (-50, 20), "GNN": (50, 20)})
            _annotate_eq(ax, dz_eq_dft, E_eq_dft, COLORS["DFT"],
                         "DFT", offset_pt=offsets["DFT"])
            _annotate_eq(ax, dz_eq_gnn, E_eq_gnn, COLORS["GNN"],
                         "GNN", offset_pt=offsets["GNN"])

            # ── 轴与装饰 ──
            ax.set_xlabel(r"$d_z$ (Å)")
            ax.set_ylabel(r"$E_{\mathrm{inter}}$ (meV/Å$^2$)")
            ax.set_title(f"MoS$_2$  {stack}", pad=10)
            ax.legend(loc="upper right")
            ax.axhline(0, color="0.6", ls="--", lw=0.5, zorder=0)
            if DZ_TICK_MAJOR is not None:
                ax.xaxis.set_major_locator(mticker.MultipleLocator(DZ_TICK_MAJOR))
            if E_TICK_MAJOR is not None:
                ax.yaxis.set_major_locator(mticker.MultipleLocator(E_TICK_MAJOR))

        fig.tight_layout()
        out = os.path.join(OUTPUT_DIR, "energy_vs_dz_origin.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] 已保存: {out}")

    # ── 保存量化指标到 CSV ──
    if all_metrics:
        df_m = pd.DataFrame(all_metrics)
        cols = ["stack", "MAE", "RMSE", "MaxErr", "R2",
                "d_eq_DFT", "E_eq_DFT", "d_eq_GNN", "E_eq_GNN",
                "Delta_d_eq", "Delta_E_eq"]
        df_m = df_m[cols]
        csv_out = os.path.join(OUTPUT_DIR, "fit_comparison_metrics.csv")
        df_m.to_csv(csv_out, index=False, float_format="%.4f")
        print(f"[INFO] 拟合比较指标已保存: {csv_out}")
        print(df_m.to_string(index=False))


# ── Figure 2: 预测误差 vs dz ─────────────────────────────
def plot_error_vs_dz(data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, stack in zip(axes, STACKS):
        df_m = match_grid_points(data[stack]["dft"], data[stack]["gnn"])
        if df_m.empty:
            ax.set_title(f"MoS$_2$ {stack}: 无匹配点")
            continue

        stats = df_m.groupby("dz").agg(
            mae=("abs_error", "mean"),
            rmse=("error", lambda x: np.sqrt((x**2).mean())),
            n=("error", "count"),
        ).reset_index()

        ax.plot(stats["dz"], stats["mae"], "o-", color="#FF9800",
                ms=4, lw=1.5, label="MAE")
        ax.plot(stats["dz"], stats["rmse"], "s-", color="#9C27B0",
                ms=4, lw=1.5, label="RMSE")

        overall_mae = df_m["abs_error"].mean()
        overall_rmse = np.sqrt((df_m["error"] ** 2).mean())
        ax.axhline(overall_mae, color="#FF9800", ls=":", lw=1, alpha=0.5)
        ax.axhline(overall_rmse, color="#9C27B0", ls=":", lw=1, alpha=0.5)

        ax.set_xlabel(r"$d_z$ (Å)", fontsize=12)
        ax.set_ylabel(r"Error (meV/Å$^2$)", fontsize=12)
        ax.set_title(
            f"MoS$_2$ {stack}  |  MAE={overall_mae:.2f}  RMSE={overall_rmse:.2f} meV/Å²",
            fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        print(f"  [{stack}] 匹配 {len(df_m)} 点, "
              f"MAE={overall_mae:.3f}, RMSE={overall_rmse:.3f} meV/Å²")

    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "energy_error_vs_dz.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] 已保存: {out}")


# ── Figure 3: Parity plot (DFT vs GNN) ──────────────────
def plot_parity(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax, stack in zip(axes, STACKS):
        df_m = match_grid_points(data[stack]["dft"], data[stack]["gnn"])
        if df_m.empty:
            continue

        sc = ax.scatter(
            df_m["interlayer_energy"], df_m["predict_mean"],
            c=df_m["dz"], cmap="viridis", s=8, alpha=0.6, edgecolors="none")
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"$d_z$ (Å)", fontsize=10)

        lo = min(df_m["interlayer_energy"].min(), df_m["predict_mean"].min())
        hi = max(df_m["interlayer_energy"].max(), df_m["predict_mean"].max())
        margin = (hi - lo) * 0.05
        ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
                "k--", lw=0.8, alpha=0.5)
        ax.set_xlim(lo - margin, hi + margin)
        ax.set_ylim(lo - margin, hi + margin)

        ax.set_xlabel(r"DFT Energy (meV/Å$^2$)", fontsize=11)
        ax.set_ylabel(r"GNN Energy (meV/Å$^2$)", fontsize=11)
        ax.set_title(f"MoS$_2$ {stack}", fontsize=13)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "energy_parity.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] 已保存: {out}")


# ── 主流程 ───────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 60)
    print("比较 DFT 与 GNN: 能量 vs 层间距 (dz)")
    print(f"  dz 范围: [{DZ_MIN}, {DZ_MAX}] Å")
    print("=" * 60)

    data = load_data()
    for stack in STACKS:
        n_dft = len(data[stack]["dft"])
        n_gnn = len(data[stack]["gnn"])
        print(f"  [{stack}] DFT: {n_dft} 条, GNN: {n_gnn} 条")

    plot_energy_at_origin(data)
    plot_error_vs_dz(data)
    plot_parity(data)
    print("[DONE] 能量比较完成")


if __name__ == "__main__":
    main()
