"""
后处理验证集数据，计算层间势能 (Interlayer Potential Energy)

输入:
  - result/valid/val_grid_0.5_2_5_0.1.csv        : 包含 DFT 计算能量的原始验证数据
  - result/valid/zero_energy_grid_0.5_2_5_0.1.csv : 各材料单层零点能 (energy*2) 与面积

处理逻辑:
  层间势能 = (Energy_DFT - energy*2) / area * 1000
  其中 energy*2 和 area 按材料名称从零点能文件中匹配

输出:
  - result/valid/interlayer_energy_grid_0.5_2_5_0.1.csv
    列: info (材料名_堆叠方式, 如 MoS2_AA_0), dx, dy, dz, interlayer_energy (meV/Å²)
"""

import pandas as pd
import os

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALID_DIR = os.path.join(PROJ_ROOT, "result", "valid")

VAL_FILE = os.path.join(VALID_DIR, "val_grid_0.5_2_5_0.1.csv")
ZERO_FILE = os.path.join(VALID_DIR, "zero_energy_grid_0.5_2_5_0.1.csv")
OUTPUT_FILE = os.path.join(VALID_DIR, "interlayer_energy_grid_0.5_2_5_0.1.csv")


def main():
    df_val = pd.read_csv(VAL_FILE)
    df_zero = pd.read_csv(ZERO_FILE)

    zero_lookup = df_zero.set_index("material")[["energy*2", "area"]].to_dict(orient="index")

    records = []
    for _, row in df_val.iterrows():
        mat = row["material_name"]
        if mat not in zero_lookup:
            print(f"[WARNING] 材料 '{mat}' 在零点能文件中未找到，跳过")
            continue
        e_zero = zero_lookup[mat]["energy*2"]
        area = zero_lookup[mat]["area"]
        interlayer_e = (row["Energy_DFT"] - e_zero) / area * 1000
        records.append({
            "info": f"{mat}_{row['stack_type']}",
            "dx": round(row["dx"], 1),
            "dy": round(row["dy"], 1),
            "dz": round(row["dz"], 1),
            "interlayer_energy": interlayer_e,
        })

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUTPUT_FILE, index=False)
    print(f"[INFO] 共处理 {len(df_out)} 条数据，已保存至 {OUTPUT_FILE}")

    for info in df_out["info"].unique():
        sub = df_out[df_out["info"] == info]
        print(f"  {info}: {len(sub)} 条, "
              f"interlayer_energy 范围 [{sub['interlayer_energy'].min():.4f}, {sub['interlayer_energy'].max():.4f}] meV/Å²")


if __name__ == "__main__":
    main()
