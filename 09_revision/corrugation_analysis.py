"""Corrugation-resolved error analysis for the MoS2 few-shot case (SI Section S8).

All quantities are computed on the raw reference and prediction grids, without
interpolation or smoothing:

  - per-dz corrugation Delta = max(E) - min(E), relative corrugation error,
    slice MAE, and the splitting of the two lowest distinct local minima
    (periodic detection on the folded lateral grid);
  - Morse fits (dz >= 2.5 A) of the binding-energy curves at the
    high-symmetry origin registry and at the optimal registry hosting the
    global PES minimum, cross-checked with local quadratic fits.

Inputs (data/): interlayer_energy_grid_0.5_2_5_0.1.csv (DFT reference),
results_MoS2_AA_{0,180}_detailed.csv (APGNN predictions, n = 10 fine-tuning).
Outputs (results/): corrugation_by_dz.csv, morse_fit.csv, reviewer_check.txt,
summary.txt.

Usage: python corrugation_analysis.py
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
DFT_FILE = os.path.join(HERE, "data", "interlayer_energy_grid_0.5_2_5_0.1.csv")
GNN_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "results")

STACKS = ["MoS2_AA_0", "MoS2_AA_180"]
AREA = 8.847177521839308  # A^2 per primitive cell
NATOMS = 6

# In-plane lattice vectors of the MoS2 bilayer cell (A), from the dataset
LATTICE = {
    "MoS2_AA_0": (np.array([3.19622328, 0.0]), np.array([-1.59811164, 2.76800985])),
    "MoS2_AA_180": (np.array([3.19622328, 0.0]), np.array([-1.59811164, 2.76800985])),
}


def load_merged(stack):
    """Match DFT and APGNN grids by nearest lateral neighbor.

    The DFT reference stores (dx, dy) rounded to one decimal while the
    prediction file keeps full precision; the lateral grids are identical up
    to that rounding (spacing ~0.4 A).
    """
    dft = pd.read_csv(DFT_FILE)
    dft = dft[dft["info"] == stack].copy()
    gnn = pd.read_csv(os.path.join(GNN_DIR, f"results_{stack}_detailed.csv"))
    for df in (dft, gnn):
        df["dz"] = df["dz"].round(2)

    dft_xy = dft[["dx", "dy"]].drop_duplicates().to_numpy()
    gnn_xy = gnn[["dx", "dy"]].drop_duplicates().to_numpy()
    tree = cKDTree(dft_xy)
    dists, idxs = tree.query(gnn_xy)
    assert dists.max() < 0.15, f"lateral match failed: max dist {dists.max():.3f}"

    key_map = {tuple(g): tuple(dft_xy[i]) for g, i in zip(gnn_xy, idxs)}
    gnn = gnn.copy()
    gnn[["mx", "my"]] = [key_map[(r.dx, r.dy)] for r in gnn.itertuples()]
    dft = dft.rename(columns={"dx": "mx", "dy": "my"})

    merged = dft.merge(gnn[["mx", "my", "dz", "dx", "dy", "predict_mean"]],
                       on=["mx", "my", "dz"], how="inner")
    merged = merged.rename(columns={"interlayer_energy": "E_dft", "predict_mean": "E_gnn"})
    n_lat = len(dft_xy)
    assert len(merged) == merged["dz"].nunique() * n_lat, "incomplete merge"
    return merged


def local_minima(points, energies, a1, a2, k_neigh=6, merge_tol=0.06, e_tol=0.02):
    """Periodic local-minimum detection on a scattered lateral grid.

    The sampled grid extends beyond one primitive cell, so points are first
    folded into fractional coordinates and symmetry-duplicate points (within
    merge_tol A after folding) are merged. A merged point is a local minimum
    if its energy lies below its k_neigh nearest periodic neighbors within
    e_tol (meV/A^2). Returns the sorted energies of distinct minima.
    """
    lat = np.column_stack([a1, a2])
    frac = np.linalg.solve(lat, points.T).T % 1.0
    cart = frac @ lat.T

    merged_pts, merged_e = [], []
    for p, e in zip(cart, energies):
        for i, q in enumerate(merged_pts):
            dfrac = np.linalg.solve(lat, (p - q)) % 1.0
            dfrac = np.minimum(dfrac, 1.0 - dfrac)
            if np.linalg.norm(dfrac @ lat.T) < merge_tol:
                merged_e[i].append(e)
                break
        else:
            merged_pts.append(p)
            merged_e.append([e])
    pts = np.array(merged_pts)
    e_arr = np.array([np.mean(v) for v in merged_e])

    shifts = [i * a1 + j * a2 for i in (-1, 0, 1) for j in (-1, 0, 1)]
    all_pts = np.vstack([pts + s for s in shifts])
    all_e = np.tile(e_arr, len(shifts))

    d2 = np.sum((pts[:, None, :] - all_pts[None, :, :]) ** 2, axis=2)
    d2[d2 < 1e-10] = np.inf

    minima_vals = []
    for k in range(len(pts)):
        order = np.argsort(d2[k])[:k_neigh]
        if np.all(e_arr[k] <= all_e[order] + e_tol):
            minima_vals.append(e_arr[k])
    return sorted(minima_vals)


def morse(dz, D, alpha, d0, c):
    return D * (np.exp(-2 * alpha * (dz - d0)) - 2 * np.exp(-alpha * (dz - d0))) + c


def fit_morse(dz, e):
    p0 = [max(e.max() - e.min(), 1.0), 1.5, dz[np.argmin(e)], e.min()]
    popt, _ = curve_fit(morse, dz, e, p0=p0, maxfev=20000)
    D, alpha, d0, c = popt
    curvature = 2 * D * alpha ** 2
    return d0, curvature, popt


def quad5_min(dz, e):
    """Local quadratic through the 5 points around the grid minimum."""
    i0 = int(np.argmin(e))
    lo, hi = max(0, i0 - 2), min(len(e), i0 + 3)
    p = np.polyfit(dz[lo:hi], e[lo:hi], 2)
    return -p[1] / (2 * p[0])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    morse_rows = []
    summary = []
    reviewer_lines = []

    for stack in STACKS:
        m = load_merged(stack)
        a1, a2 = LATTICE[stack]
        n_dz = m["dz"].nunique()
        summary.append(f"{stack}: merged {len(m)} points over {n_dz} dz slices")

        grid_mae = np.abs(m["E_gnn"] - m["E_dft"]).mean()
        summary.append(f"  full-grid MAE = {grid_mae:.2f} meV/A^2 "
                       f"({grid_mae * AREA / NATOMS:.2f} meV/atom)")

        for dz, grp in m.groupby("dz"):
            e_d = grp["E_dft"].to_numpy()
            e_g = grp["E_gnn"].to_numpy()
            pts = grp[["dx", "dy"]].to_numpy()

            corr_d = e_d.max() - e_d.min()
            corr_g = e_g.max() - e_g.min()
            eps = abs(corr_g - corr_d) / corr_d if corr_d > 0 else np.nan

            mins_d = local_minima(pts, e_d, a1, a2)
            mins_g = local_minima(pts, e_g, a1, a2)
            split_d = mins_d[1] - mins_d[0] if len(mins_d) >= 2 else np.nan
            split_g = mins_g[1] - mins_g[0] if len(mins_g) >= 2 else np.nan

            rows.append({
                "stack": stack, "dz": dz, "n": len(grp),
                "mae_slice": np.abs(e_g - e_d).mean(),
                "dft_min": e_d.min(), "dft_max": e_d.max(), "dft_corr": corr_d,
                "gnn_min": e_g.min(), "gnn_max": e_g.max(), "gnn_corr": corr_g,
                "rel_corr_err": eps,
                "err_min": e_g.min() - e_d.min(), "err_max": e_g.max() - e_d.max(),
                "n_min_dft": len(mins_d), "n_min_gnn": len(mins_g),
                "split2min_dft": split_d, "split2min_gnn": split_g,
            })

        # Morse fits over dz >= 2.5 A at the origin and optimal registries
        origin_dist = np.hypot(m["mx"], m["my"])
        ox, oy = m.loc[origin_dist.idxmin(), ["mx", "my"]]
        gx, gy = m.loc[m["E_dft"].idxmin(), ["mx", "my"]]
        for label, rx, ry in (("origin", ox, oy), ("optimal", gx, gy)):
            reg = m[(m["mx"] == rx) & (m["my"] == ry) & (m["dz"] >= 2.5)].sort_values("dz")
            dzv = reg["dz"].to_numpy()
            e_dft, e_gnn = reg["E_dft"].to_numpy(), reg["E_gnn"].to_numpy()
            d_eq_d, k_d, _ = fit_morse(dzv, e_dft)
            d_eq_g, k_g, _ = fit_morse(dzv, e_gnn)
            curve_mae = np.abs(e_gnn - e_dft).mean()
            morse_rows.append({
                "stack": stack, "registry": label,
                "registry_dx": rx, "registry_dy": ry,
                "d_eq_dft": d_eq_d, "d_eq_gnn": d_eq_g, "d_eq_err": d_eq_g - d_eq_d,
                "d_eq_dft_quad5": quad5_min(dzv, e_dft),
                "d_eq_gnn_quad5": quad5_min(dzv, e_gnn),
                "E_min_dft": reg["E_dft"].min(), "E_min_gnn": reg["E_gnn"].min(),
                "curv_dft": k_d, "curv_gnn": k_g,
                "curv_rel_err": abs(k_g - k_d) / k_d,
                "curve_mae_meVA2": curve_mae,
                "curve_mae_meVatom": curve_mae * AREA / NATOMS,
            })

        if stack == "MoS2_AA_0":
            s = m[m["dz"] == 3.0]
            reviewer_lines += [
                f"raw grid at dz=3.0, {stack}:",
                f"  DFT  min={s['E_dft'].min():.2f}  max={s['E_dft'].max():.2f}  "
                f"corr={s['E_dft'].max() - s['E_dft'].min():.2f} meV/A^2",
                f"  GNN  min={s['E_gnn'].min():.2f}  max={s['E_gnn'].max():.2f}  "
                f"corr={s['E_gnn'].max() - s['E_gnn'].min():.2f} meV/A^2",
                f"  corrugation underestimate = "
                f"{(1 - (s['E_gnn'].max() - s['E_gnn'].min()) / (s['E_dft'].max() - s['E_dft'].min())) * 100:.1f} %",
            ]

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "corrugation_by_dz.csv"), index=False, float_format="%.4f")
    pd.DataFrame(morse_rows).to_csv(os.path.join(OUT_DIR, "morse_fit.csv"),
                                    index=False, float_format="%.4f")

    with open(os.path.join(OUT_DIR, "reviewer_check.txt"), "w") as f:
        f.write("\n".join(reviewer_lines) + "\n")

    for stack, d_eq in (("MoS2_AA_0", 3.7), ("MoS2_AA_180", 3.3)):
        for dz in (3.0, d_eq):
            r = df[(df["stack"] == stack) & (np.isclose(df["dz"], dz))]
            if len(r):
                r = r.iloc[0]
                summary.append(
                    f"{stack} dz={dz:.1f}: corr DFT {r['dft_corr']:.2f} vs GNN {r['gnn_corr']:.2f} "
                    f"meV/A^2, rel err {r['rel_corr_err'] * 100:.1f}%, slice MAE {r['mae_slice']:.2f}, "
                    f"2-min split DFT {r['split2min_dft']:.2f} vs GNN {r['split2min_gnn']:.2f}")
    for mr in morse_rows:
        summary.append(
            f"{mr['stack']} [{mr['registry']} registry ({mr['registry_dx']:.1f},{mr['registry_dy']:.1f})] "
            f"Morse: d_eq DFT {mr['d_eq_dft']:.3f} A vs GNN {mr['d_eq_gnn']:.3f} A "
            f"(err {mr['d_eq_err'] * 1000:.0f} mA), E_min DFT {mr['E_min_dft']:.2f} vs GNN {mr['E_min_gnn']:.2f}, "
            f"curvature rel err {mr['curv_rel_err'] * 100:.1f}%, "
            f"1D curve MAE (dz>=2.5) {mr['curve_mae_meVA2']:.2f} meV/A^2 = {mr['curve_mae_meVatom']:.2f} meV/atom")

    text = "\n".join(summary)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    print("\n".join(reviewer_lines))


if __name__ == "__main__":
    main()
