"""Corrugation-normalized errors for all 42 held-out stackings (SI Section S8).

The per-stacking test MAE of the transfer scan (pretrained and from-scratch,
data/transfer_scan_all_results.csv) is normalized by two exactly computed
reference scales of each stacking: the full PES range Delta_full and the
sliding corrugation Delta_slide of the dz slice hosting the global minimum.

Computing Delta requires the full per-configuration label table
(data_grid_0.5_2_5_0.1.csv, ~318 MB), which is not tracked in this
repository; it is available from the corresponding authors on request. Set
DATA_FILE below to its location. The precomputed output of this script is
provided in results/heldout_normalized_errors.csv.

Usage: python heldout_normalized.py /path/to/data_grid_0.5_2_5_0.1.csv
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ZERO_FILE = os.path.join(HERE, "data", "zero_energy_results.csv")
SCAN_FILE = os.path.join(HERE, "data", "transfer_scan_all_results.csv")
OUT_DIR = os.path.join(HERE, "results")

SIZES = [10, 20]


def main(data_file):
    if not os.path.exists(data_file):
        raise SystemExit(f"label table not found: {data_file}\n"
                         "The full per-configuration label table is available "
                         "from the corresponding authors on request.")

    zero = pd.read_csv(ZERO_FILE).set_index("material")
    scan = pd.read_csv(SCAN_FILE)
    heldout = sorted(scan["info"].unique())
    print(f"{len(heldout)} held-out stackings in the transfer scan")

    usecols = ["material_name", "stack_type", "dz", "Energy_DFT"]
    parts = []
    for chunk in pd.read_csv(data_file, usecols=usecols, chunksize=400000):
        chunk["info"] = chunk["material_name"] + "_" + chunk["stack_type"]
        parts.append(chunk[chunk["info"].isin(heldout)])
    lab = pd.concat(parts, ignore_index=True)
    e2 = lab["material_name"].map(zero["energy*2"])
    area = lab["material_name"].map(zero["area"])
    lab["E_bind"] = (lab["Energy_DFT"] - e2) / area * 1000.0

    rows = []
    for info in heldout:
        grp = lab[lab["info"] == info]
        lo, hi = grp["E_bind"].min(), grp["E_bind"].max()
        delta = hi - lo
        dz_eq = grp.loc[grp["E_bind"].idxmin(), "dz"]
        sl = grp[np.isclose(grp["dz"], dz_eq)]["E_bind"]
        delta_slide = sl.max() - sl.min()
        row = {"info": info, "E_min": lo, "E_max": hi, "delta_dft": delta,
               "dz_eq": dz_eq, "delta_slide_eq": delta_slide}
        for n in SIZES:
            for mt, tag in (("pretrained", "pre"), ("random", "scratch")):
                sel = scan[(scan["info"] == info) & (scan["sample_size"] == n)
                           & (scan["model_type"] == mt)]
                if len(sel):
                    mae = sel["mae_test"].iloc[0]
                    row[f"mae_n{n}_{tag}"] = mae
                    row[f"mae_over_delta_n{n}_{tag}"] = mae / delta
                    row[f"mae_over_slide_n{n}_{tag}"] = mae / delta_slide
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "heldout_normalized_errors.csv"),
              index=False, float_format="%.4f")

    for n in SIZES:
        for norm in ("delta", "slide"):
            for tag in ("pre", "scratch"):
                col = f"mae_over_{norm}_n{n}_{tag}"
                c = df[col].dropna()
                print(f"n={n} {tag:8s} MAE/{norm:5s}: median {c.median() * 100:6.2f}%  "
                      f"mean {c.mean() * 100:6.2f}%  max {c.max() * 100:7.2f}%")


if __name__ == "__main__":
    default = os.path.join(HERE, "data", "data_grid_0.5_2_5_0.1.csv")
    main(sys.argv[1] if len(sys.argv) > 1 else default)
