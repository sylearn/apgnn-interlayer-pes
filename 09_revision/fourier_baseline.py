"""Same-budget Fourier-harmonic baseline for the MoS2 few-shot case (SI Section S10).

A first-star Fourier-harmonic PES with exponential out-of-plane dependence,

  E(r, z) = a0 e^{-2 alpha (z - z1)} - 2 a0 e^{-alpha (z - z1)} + c
            + [ac f1(r) + as g1(r)] e^{-kappa (z - z0)},
  f1(r) = sum_i cos(G_i . r),   g1(r) = sum_i sin(G_i . r),

is fitted by bounded nonlinear least squares to exactly the same n = 10 (or
20) energy-stratified configurations used for APGNN fine-tuning (run
reproduce_sampling.py first), then evaluated on the full 1,920-point
reference grid. Robustness: two-stage initialization (isotropic Morse fit,
then linear corrugation amplitudes on a kappa grid) plus leave-one-out
selection between the two-stage and jointly refined solutions.

Usage: python reproduce_sampling.py && python corrugation_analysis.py &&
       python fourier_baseline.py
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
DFT_FILE = os.path.join(HERE, "data", "interlayer_energy_grid_0.5_2_5_0.1.csv")
POINTS_FILE = os.path.join(HERE, "results", "finetune_points.csv")
CORR_CSV = os.path.join(HERE, "results", "corrugation_by_dz.csv")
OUT_DIR = os.path.join(HERE, "results")

STACKS = ["MoS2_AA_0", "MoS2_AA_180"]
A1 = np.array([3.19622328, 0.0])
A2 = np.array([-1.59811164, 2.76800985])

# APGNN few-shot (n=10) full-grid MAE on the identical grids
APGNN_REF = {"MoS2_AA_0": 6.74, "MoS2_AA_180": 7.60}


def apgnn_mae_near(stack):
    df = pd.read_csv(CORR_CSV)
    df = df[(df["stack"] == stack) & (df["dz"] >= 2.5)]
    return df["mae_slice"].mean()


def reciprocal_star(a1, a2):
    lat = np.column_stack([a1, a2])
    b = 2 * np.pi * np.linalg.inv(lat).T
    b1, b2 = b[:, 0], b[:, 1]
    return [b1, b2, b1 + b2]


GSTAR = reciprocal_star(A1, A2)


def lateral_basis(xy):
    phases = [xy @ g for g in GSTAR]
    f1 = np.sum([np.cos(p) for p in phases], axis=0)
    g1 = np.sum([np.sin(p) for p in phases], axis=0)
    return f1, g1


def model(X, a0, alpha, z1, c, ac, as_, kappa):
    x, y, z = X
    f1, g1 = lateral_basis(np.column_stack([x, y]))
    iso = a0 * np.exp(-2 * alpha * (z - z1)) - 2 * a0 * np.exp(-alpha * (z - z1)) + c
    corr = (ac * f1 + as_ * g1) * np.exp(-kappa * (z - 3.0))
    return iso + corr


BOUNDS = ([0.1, 0.5, 2.5, -30.0, -60.0, -60.0, 0.3],
          [500.0, 4.0, 4.5, 30.0, 60.0, 60.0, 5.0])


def robust_fit(X_fit, y_fit):
    """Two-stage fit: Morse isotropic part, then linear corrugation
    amplitudes on a kappa grid, followed by a bounded joint refinement."""
    x, y, z = X_fit

    def iso(zv, a0, alpha, z1, c):
        return a0 * np.exp(-2 * alpha * (zv - z1)) - 2 * a0 * np.exp(-alpha * (zv - z1)) + c

    p_iso, _ = curve_fit(iso, z, y_fit, p0=[5.0, 1.5, 3.3, 0.0],
                         bounds=([0.1, 0.5, 2.5, -30], [500, 4.0, 4.5, 30]),
                         maxfev=100000)
    resid = y_fit - iso(z, *p_iso)

    f1, g1 = lateral_basis(np.column_stack([x, y]))
    best = None
    for kappa in np.linspace(0.3, 5.0, 48):
        basis = np.column_stack([f1, g1]) * np.exp(-kappa * (z - 3.0))[:, None]
        coef, _, _, _ = np.linalg.lstsq(basis, resid, rcond=None)
        sse = np.sum((basis @ coef - resid) ** 2)
        if best is None or sse < best[0]:
            best = (sse, kappa, coef)
    _, kappa0, (ac0, as0) = best

    p0 = np.clip([*p_iso, ac0, as0, kappa0], BOUNDS[0], BOUNDS[1])

    def loo_rmse(params):
        errs = []
        n = len(y_fit)
        for k in range(n):
            mask = np.arange(n) != k
            Xk = tuple(v[mask] for v in X_fit)
            try:
                pk, _ = curve_fit(model, Xk, y_fit[mask], p0=params,
                                  bounds=BOUNDS, maxfev=50000)
            except RuntimeError:
                pk = params
            pred = model(tuple(v[[k]] for v in X_fit), *pk)[0]
            errs.append(pred - y_fit[k])
        return float(np.sqrt(np.mean(np.square(errs))))

    candidates = [np.array(p0)]
    try:
        popt, _ = curve_fit(model, X_fit, y_fit, p0=p0, bounds=BOUNDS, maxfev=200000)
        candidates.append(popt)
    except RuntimeError:
        pass
    scores = [loo_rmse(c) for c in candidates]
    return candidates[int(np.argmin(scores))]


def fit_and_eval(stack, n_fit, points, grid):
    sel = points[(points["info"] == stack) & (points["n_finetune"] == n_fit)]
    X_fit = (sel["dx"].to_numpy(), sel["dy"].to_numpy(), sel["dz"].to_numpy())
    y_fit = sel["E_bind_meV_A2"].to_numpy()

    popt = robust_fit(X_fit, y_fit)

    g = grid[grid["info"] == stack]
    X_all = (g["dx"].to_numpy(), g["dy"].to_numpy(), g["dz"].to_numpy())
    y_all = g["interlayer_energy"].to_numpy()
    pred = model(X_all, *popt)

    resid = pred - y_all
    mae = np.abs(resid).mean()
    near = g["dz"].to_numpy() >= 2.5
    mae_near = np.abs(resid[near]).mean()
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_all - y_all.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    out = {"stack": stack, "n_fit": n_fit, "grid_mae": mae,
           "grid_mae_dz2.5": mae_near, "grid_r2": r2}
    for dz in (3.0, 3.3, 3.7):
        s = g["dz"].round(2) == dz
        if s.any():
            corr_d = y_all[s].max() - y_all[s].min()
            corr_f = pred[s].max() - pred[s].min()
            out[f"corr_dft_{dz}"] = corr_d
            out[f"corr_fit_{dz}"] = corr_f
            out[f"rel_corr_err_{dz}"] = abs(corr_f - corr_d) / corr_d
    return out, popt


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    points = pd.read_csv(POINTS_FILE)
    grid = pd.read_csv(DFT_FILE)

    rows = []
    for stack in STACKS:
        for n_fit in (10, 20):
            out, popt = fit_and_eval(stack, n_fit, points, grid)
            out["apgnn_n10_grid_mae"] = APGNN_REF[stack]
            out["apgnn_n10_mae_dz2.5"] = apgnn_mae_near(stack)
            rows.append(out)
            print(f"{stack} n={n_fit}: grid MAE {out['grid_mae']:.2f} "
                  f"(dz>=2.5: {out['grid_mae_dz2.5']:.2f}) meV/A^2, R2 {out['grid_r2']:.3f}, "
                  f"corr@3.0 rel err {out['rel_corr_err_3.0'] * 100:.1f}% | "
                  f"APGNN n=10: {APGNN_REF[stack]:.2f} (dz>=2.5: {out['apgnn_n10_mae_dz2.5']:.2f})")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "fourier_baseline.csv"), index=False, float_format="%.4f")
    print("wrote results/fourier_baseline.csv")


if __name__ == "__main__":
    main()
