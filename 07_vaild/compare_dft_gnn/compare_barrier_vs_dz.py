"""
比较 DFT 与 GNN 预测的滑移势垒 (corrugation) 随层间距 (dz) 的变化

材料: MoS2, 堆叠方式: AA_0, AA_180

势垒定义:
  corrugation = max(E) − min(E)  (对所有 dx, dy 取极值)
  表征层间滑动所需克服的能量势垒上界。

GNN 不确定度传播:
  σ_barrier ≈ sqrt(σ²_max + σ²_min)
  其中 σ_max / σ_min 分别取自能量最大/最小处的 predict_std。

生成图表:
  1. barrier_corrugation_vs_dz.png — corrugation vs dz (拟合 + 不确定度)
  2. barrier_envelope_vs_dz.png   — min/max 能量包络 (势垒来源分解)
  3. barrier_metrics.csv          — 量化比较指标

输入:
  - result/valid/interlayer_energy_grid_0.5_2_5_0.1.csv
  - result/pred/.../results_MoS2_AA_{0,180}_detailed.csv

输出:
  - result/valid/compare_dft_gnn/{RUN_ID}/02_barrier/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline
import os

# ══════════════════════════════════════════════════════════
#  参数设置 (按需修改)
# ══════════════════════════════════════════════════════════
DZ_MIN = 2.6          # dz 分析下限 (Å)
DZ_MAX = 4.2          # dz 分析上限 (Å)
STACKS = ["AA_0", "AA_180"]

# ── 拟合 ──
FIT_BARRIER = True            # 是否对 barrier 曲线进行拟合
FIT_METHOD = "morse"          # "morse" / "spline"
FIT_NPTS = 200

# ── 坐标刻度 ──
DZ_TICK_MAJOR = 0.2           # x 轴主刻度; None=自动
BARRIER_TICK_MAJOR = None     # y 轴 (corrugation) 主刻度; None=自动
E_TICK_MAJOR = None           # y 轴 (energy) 主刻度; None=自动

# ── 显示 ──
SHOW_METRICS = True           # 是否在图中显示量化指标

# ══════════════════════════════════════════════════════════
#  路径配置
# ══════════════════════════════════════════════════════════
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DFT_FILE = os.path.join(PROJ_ROOT, "result", "valid",
                        "interlayer_energy_grid_0.5_2_5_0.1.csv")
GNN_RUN_ID = "20260303_155328_9463cf99"
GNN_DIR = os.path.join(PROJ_ROOT, "result", "pred",
                       GNN_RUN_ID, "results")
OUTPUT_DIR = os.path.join(PROJ_ROOT, "result", "valid", "compare_dft_gnn",
                          GNN_RUN_ID, "02_barrier")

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


# ── 数据加载 ─────────────────────────────────────────────
def load_data():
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


def compute_barrier_stats(df_dft, df_gnn):
    """
    对每个 dz 计算势垒及 GNN 不确定度。
    返回 DataFrame: dz, dft_min, dft_max, dft_barrier,
                     gnn_min, gnn_max, gnn_barrier,
                     gnn_sigma_min, gnn_sigma_max, gnn_sigma_barrier
    """
    dft_g = df_dft.groupby("dz")["interlayer_energy"]
    dft_stats = pd.DataFrame({
        "dft_min": dft_g.min(),
        "dft_max": dft_g.max(),
    })
    dft_stats["dft_barrier"] = dft_stats["dft_max"] - dft_stats["dft_min"]

    records = []
    for dz, grp in df_gnn.groupby("dz"):
        idx_min = grp["predict_mean"].idxmin()
        idx_max = grp["predict_mean"].idxmax()
        records.append({
            "dz": dz,
            "gnn_min": grp.loc[idx_min, "predict_mean"],
            "gnn_max": grp.loc[idx_max, "predict_mean"],
            "gnn_sigma_min": grp.loc[idx_min, "predict_std"],
            "gnn_sigma_max": grp.loc[idx_max, "predict_std"],
        })
    gnn_stats = pd.DataFrame(records).set_index("dz")
    gnn_stats["gnn_barrier"] = gnn_stats["gnn_max"] - gnn_stats["gnn_min"]
    gnn_stats["gnn_sigma_barrier"] = np.sqrt(
        gnn_stats["gnn_sigma_min"] ** 2 + gnn_stats["gnn_sigma_max"] ** 2)

    df = dft_stats.join(gnn_stats, how="inner")
    df = df.reset_index()
    return df.sort_values("dz")


# ── 拟合 ─────────────────────────────────────────────────
def _morse(r, D, a, r0, E0):
    return D * (1 - np.exp(-a * (r - r0))) ** 2 + E0


def _exp_decay(r, A, alpha, C):
    """指数衰减: barrier 随 dz 增大而衰减"""
    return A * np.exp(-alpha * r) + C


def fit_barrier(dz, barrier):
    """拟合 barrier(dz) 曲线, 返回 (dz_fine, B_fine, func)"""
    sort_idx = np.argsort(dz)
    dz_s = np.asarray(dz)[sort_idx]
    B_s = np.asarray(barrier)[sort_idx]
    dz_fine = np.linspace(dz_s.min(), dz_s.max(), FIT_NPTS)

    if FIT_METHOD == "morse":
        # exp_decay: A * exp(-alpha * r) + C
        # 从数据两端估算 alpha, 再反推 A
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
                                    bounds=bounds_fn(), maxfev=20000)
                func = lambda r, _f=fit_fn, _p=popt: _f(r, *_p)
                B_fit = func(dz_fine)
                # 检查拟合质量
                ss_res = np.sum((func(dz_s) - B_s) ** 2)
                ss_tot = np.sum((B_s - B_s.mean()) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                if r2 > 0.9:
                    return dz_fine, B_fit, func
                print(f"    [WARN] {fit_fn.__name__} R²={r2:.3f} 太低, 尝试下一个")
            except RuntimeError:
                continue
        print("    [WARN] 参数拟合未收敛, 回退到 spline")

    spl = UnivariateSpline(dz_s, B_s, s=len(dz_s) * 0.5)
    return dz_fine, spl(dz_fine), spl


def fit_energy_curve(dz, energy):
    """拟合 min/max energy(dz) 曲线"""
    sort_idx = np.argsort(dz)
    dz_s = np.asarray(dz)[sort_idx]
    E_s = np.asarray(energy)[sort_idx]
    dz_fine = np.linspace(dz_s.min(), dz_s.max(), FIT_NPTS)

    idx_min = np.argmin(E_s)
    p0 = [E_s.max() - E_s.min(), 2.0, dz_s[idx_min], E_s.min()]
    try:
        popt, _ = curve_fit(_morse, dz_s, E_s, p0=p0, maxfev=10000)
        func = lambda r, _p=popt: _morse(r, *_p)
        return dz_fine, func(dz_fine), func
    except RuntimeError:
        pass
    spl = UnivariateSpline(dz_s, E_s, s=len(dz_s) * 0.5)
    return dz_fine, spl(dz_fine), spl


def _apply_ticks(ax, x_major=None, y_major=None):
    if x_major is not None:
        ax.xaxis.set_major_locator(mticker.MultipleLocator(x_major))
    if y_major is not None:
        ax.yaxis.set_major_locator(mticker.MultipleLocator(y_major))


# ── Figure 1: Corrugation (Barrier) vs dz ────────────────
def plot_corrugation(data, all_stats):
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        metrics_list = []

        for ax, stack in zip(axes, STACKS):
            st = all_stats[stack]
            dz = st["dz"].values

            # ── DFT ──
            dft_b = st["dft_barrier"].values
            if FIT_BARRIER and len(dz) >= 4:
                dz_f, B_dft_f, fn_dft = fit_barrier(dz, dft_b)
                ax.plot(dz_f, B_dft_f, "-", color=COLORS["DFT"],
                        lw=1.5, zorder=3)
                ax.plot(dz, fn_dft(dz), "o", color=COLORS["DFT"],
                        ms=5, mfc="white", mew=1.2, zorder=5, label="DFT")
            else:
                ax.plot(dz, dft_b, "o-", color=COLORS["DFT"],
                        ms=5, lw=1.5, label="DFT")

            # ── GNN + 不确定度带 ──
            gnn_b = st["gnn_barrier"].values
            gnn_sig = st["gnn_sigma_barrier"].values
            if FIT_BARRIER and len(dz) >= 4:
                dz_f, B_gnn_f, fn_gnn = fit_barrier(dz, gnn_b)
                ax.plot(dz_f, B_gnn_f, "-", color=COLORS["GNN"],
                        lw=1.5, zorder=3)
                ax.plot(dz, fn_gnn(dz), "s", color=COLORS["GNN"],
                        ms=5, mfc="white", mew=1.2, zorder=5, label="GNN")
                # 不确定度插值到拟合网格
                sorted_idx = np.argsort(dz)
                spl_sig = UnivariateSpline(
                    dz[sorted_idx], gnn_sig[sorted_idx],
                    s=len(dz) * 0.3, k=min(3, len(dz) - 1))
                sig_fine = np.maximum(spl_sig(dz_f), 0)
                ax.fill_between(dz_f, B_gnn_f - sig_fine, B_gnn_f + sig_fine,
                                alpha=0.12, color=COLORS["GNN"],
                                label=r"GNN $\pm\sigma$")
            else:
                ax.plot(dz, gnn_b, "s-", color=COLORS["GNN"],
                        ms=5, lw=1.5, label="GNN")
                ax.fill_between(dz, gnn_b - gnn_sig, gnn_b + gnn_sig,
                                alpha=0.12, color=COLORS["GNN"],
                                label=r"GNN $\pm\sigma$")

            # ── 量化指标 ──
            diff = gnn_b - dft_b
            mae = np.mean(np.abs(diff))
            rmse = np.sqrt(np.mean(diff ** 2))
            rel_err = np.mean(np.abs(diff) / np.where(dft_b > 0, dft_b, 1)) * 100
            metrics_list.append({
                "stack": stack, "MAE": mae, "RMSE": rmse,
                "MeanRelErr%": rel_err,
            })

            if SHOW_METRICS:
                txt = (f"MAE = {mae:.2f} meV/Å²\n"
                       f"RMSE = {rmse:.2f} meV/Å²\n"
                       f"Rel. Err = {rel_err:.1f}%")
                ax.text(0.97, 0.97, txt, transform=ax.transAxes,
                        fontsize=9, ha="right", va="top",
                        family="monospace",
                        bbox=dict(boxstyle="round,pad=0.4",
                                  fc="#F5F5F5", ec="0.7", lw=0.5,
                                  alpha=0.92))

            ax.set_xlabel(r"$d_z$ (Å)")
            ax.set_ylabel(r"Corrugation (meV/Å$^2$)")
            ax.set_title(f"MoS$_2$  {stack}", pad=10)
            ax.legend(loc="best")
            ax.axhline(0, color="0.6", ls="--", lw=0.5, zorder=0)
            _apply_ticks(ax, DZ_TICK_MAJOR, BARRIER_TICK_MAJOR)

        fig.tight_layout()
        out = os.path.join(OUTPUT_DIR, "barrier_corrugation_vs_dz.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] 已保存: {out}")
    return metrics_list


# ── Figure 2: Min/Max Energy Envelope ────────────────────
def plot_envelope(data, all_stats):
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        for ax, stack in zip(axes, STACKS):
            st = all_stats[stack]
            dz = st["dz"].values

            # ── DFT 包络 ──
            if FIT_BARRIER and len(dz) >= 4:
                dz_f, Emin_dft, _ = fit_energy_curve(dz, st["dft_min"].values)
                _, Emax_dft, _ = fit_energy_curve(dz, st["dft_max"].values)
                ax.plot(dz_f, Emin_dft, "-", color=COLORS["DFT"], lw=1.3)
                ax.plot(dz_f, Emax_dft, "--", color=COLORS["DFT"], lw=1.0)
                ax.fill_between(dz_f, Emin_dft, Emax_dft,
                                alpha=0.10, color=COLORS["DFT"],
                                label="DFT  [min, max]")
            else:
                ax.fill_between(dz, st["dft_min"], st["dft_max"],
                                alpha=0.10, color=COLORS["DFT"],
                                label="DFT  [min, max]")
                ax.plot(dz, st["dft_min"], "-", color=COLORS["DFT"], lw=1.3)
                ax.plot(dz, st["dft_max"], "--", color=COLORS["DFT"], lw=1.0)

            # ── GNN 包络 + 不确定度 ──
            if FIT_BARRIER and len(dz) >= 4:
                dz_f, Emin_gnn, fn_min = fit_energy_curve(
                    dz, st["gnn_min"].values)
                _, Emax_gnn, fn_max = fit_energy_curve(
                    dz, st["gnn_max"].values)
                ax.plot(dz_f, Emin_gnn, "-", color=COLORS["GNN"], lw=1.3)
                ax.plot(dz_f, Emax_gnn, "--", color=COLORS["GNN"], lw=1.0)
                ax.fill_between(dz_f, Emin_gnn, Emax_gnn,
                                alpha=0.10, color=COLORS["GNN"],
                                label="GNN  [min, max]")

                # min/max 各自的 σ 带
                sorted_idx = np.argsort(dz)
                for E_f, sig_col in [(Emin_gnn, "gnn_sigma_min"),
                                     (Emax_gnn, "gnn_sigma_max")]:
                    sig = st[sig_col].values
                    spl_s = UnivariateSpline(
                        dz[sorted_idx], sig[sorted_idx],
                        s=len(dz) * 0.3, k=min(3, len(dz) - 1))
                    sig_f = np.maximum(spl_s(dz_f), 0)
                    ax.fill_between(dz_f, E_f - sig_f, E_f + sig_f,
                                    alpha=0.06, color=COLORS["GNN"])
            else:
                ax.fill_between(dz, st["gnn_min"], st["gnn_max"],
                                alpha=0.10, color=COLORS["GNN"],
                                label="GNN  [min, max]")
                ax.plot(dz, st["gnn_min"], "-", color=COLORS["GNN"], lw=1.3)
                ax.plot(dz, st["gnn_max"], "--", color=COLORS["GNN"], lw=1.0)

            ax.set_xlabel(r"$d_z$ (Å)")
            ax.set_ylabel(r"$E_{\mathrm{inter}}$ (meV/Å$^2$)")
            ax.set_title(f"MoS$_2$  {stack}", pad=10)
            ax.legend(loc="upper right")
            ax.axhline(0, color="0.6", ls="--", lw=0.5, zorder=0)
            _apply_ticks(ax, DZ_TICK_MAJOR, E_TICK_MAJOR)

        fig.tight_layout()
        out = os.path.join(OUTPUT_DIR, "barrier_envelope_vs_dz.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] 已保存: {out}")


# ── 主流程 ───────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 60)
    print("比较 DFT 与 GNN: 势垒 / Corrugation vs 层间距 (dz)")
    print(f"  dz 范围: [{DZ_MIN}, {DZ_MAX}] Å")
    print("=" * 60)

    data = load_data()
    all_stats = {}
    for stack in STACKS:
        st = compute_barrier_stats(data[stack]["dft"], data[stack]["gnn"])
        all_stats[stack] = st
        print(f"\n  [{stack}] {len(st)} 个 dz 切面")
        print(f"    DFT barrier 范围: "
              f"{st['dft_barrier'].min():.2f} ~ {st['dft_barrier'].max():.2f} meV/Å²")
        print(f"    GNN barrier 范围: "
              f"{st['gnn_barrier'].min():.2f} ~ {st['gnn_barrier'].max():.2f} meV/Å²")

    metrics = plot_corrugation(data, all_stats)
    plot_envelope(data, all_stats)

    if metrics:
        df_m = pd.DataFrame(metrics)
        csv_out = os.path.join(OUTPUT_DIR, "barrier_metrics.csv")
        df_m.to_csv(csv_out, index=False, float_format="%.4f")
        print(f"\n[INFO] 量化指标已保存: {csv_out}")
        print(df_m.to_string(index=False))

    print("\n[DONE] 势垒比较完成")


if __name__ == "__main__":
    main()
