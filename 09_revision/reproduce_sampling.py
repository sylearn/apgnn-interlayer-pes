"""Reproduce the MoS2 fine-tuning sample coordinates (SI Section S7).

The transfer scans select fine-tuning configurations with a deterministic,
energy-stratified uniform rule: configurations are ranked by the stored
binding-energy label and picked at evenly spaced ranks,

    interval = N / n
    rank_i   = int(i * interval + interval / 2),  i = 0..n-1.

No random seed is involved. This script replays the selection on the MoS2
reference grids (data/interlayer_energy_grid_0.5_2_5_0.1.csv) and writes the
selected (dx, dy, dz, E_bind) for n = 10 and n = 20 to results/.

Usage: python reproduce_sampling.py
"""

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DFT_FILE = os.path.join(HERE, "data", "interlayer_energy_grid_0.5_2_5_0.1.csv")
OUT_DIR = os.path.join(HERE, "results")

STACKS = ["MoS2_AA_0", "MoS2_AA_180"]
SIZES = [10, 20]


def uniform_ranks(n_total, n_pick):
    interval = n_total / n_pick
    return [min(int(i * interval + interval / 2), n_total - 1) for i in range(n_pick)]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(DFT_FILE)
    frames = []
    for stack in STACKS:
        sub = df[df["info"] == stack].reset_index(drop=True)
        sub_sorted = sub.sort_values("interlayer_energy", kind="stable").reset_index(drop=True)
        for n in SIZES:
            ranks = uniform_ranks(len(sub_sorted), n)
            sel = sub_sorted.loc[ranks, ["info", "dx", "dy", "dz", "interlayer_energy"]].copy()
            sel.insert(1, "n_finetune", n)
            sel.insert(2, "energy_rank", ranks)
            frames.append(sel)
            print(f"{stack} n={n}: E from {sel['interlayer_energy'].min():.2f} "
                  f"to {sel['interlayer_energy'].max():.2f} meV/A^2, "
                  f"dz from {sel['dz'].min():.1f} to {sel['dz'].max():.1f} A")

    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={"interlayer_energy": "E_bind_meV_A2"})
    out.to_csv(os.path.join(OUT_DIR, "finetune_points.csv"), index=False, float_format="%.4f")
    print(f"wrote {len(out)} rows -> results/finetune_points.csv")


if __name__ == "__main__":
    main()
