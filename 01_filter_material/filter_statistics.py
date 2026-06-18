import json
import argparse
import os
from dotenv import load_dotenv

load_dotenv()


ACTINIDES = [
    'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf',
    'Es', 'Fm', 'Md', 'No', 'Lr', 'Xe'
]


def _contains_actinide(data: dict) -> bool:
    return any(el in ACTINIDES for el in data["chemsys"].split("-"))


def count_filter_layers(database_path: str):
    """
    逐层筛选材料数据，并统计每层筛选后剩余的材料数量。

    筛选顺序:
        第0层: 去除锕系元素后的总数据量
        第1层: nelements <= 2
        第2层: 原子数 <= 5
        第3层: decomposition_energy < 0.6
    """
    total_raw = 0
    after_no_actinide = 0
    after_layer1 = 0
    after_layer2 = 0
    after_layer3 = 0

    with open(database_path, "r") as f:
        for line in f:
            data = json.loads(line)
            total_raw += 1

            if _contains_actinide(data):
                continue
            after_no_actinide += 1

            if data["nelements"] > 2:
                continue
            after_layer1 += 1

            total_atoms = len(data["structure"]["sites"])
            if total_atoms > 5:
                continue
            after_layer2 += 1

            if "decomposition_energy" not in data or data["decomposition_energy"] >= 0.6:
                continue
            after_layer3 += 1

    print("=" * 55)
    print(f"{'筛选层':^16} {'条件':^24} {'剩余数量':>8}")
    print("-" * 55)
    print(f"{'原始数据':^16} {'-':^24} {total_raw:>8}")
    print(f"{'预处理':^16} {'去除锕系元素':^24} {after_no_actinide:>8}")
    print(f"{'第1层':^16} {'nelements <= 2':^24} {after_layer1:>8}")
    print(f"{'第2层':^16} {'原子数 <= 5':^24} {after_layer2:>8}")
    print(f"{'第3层':^16} {'decomp_energy < 0.6':^24} {after_layer3:>8}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="逐层筛选材料并统计每层剩余数量")
    parser.add_argument(
        "--database_path",
        type=str,
        required=False,
        default=os.environ.get("MATERIAL_DATABASE_PATH"),
        help="材料数据库路径，默认为环境变量 MATERIAL_DATABASE_PATH",
    )
    args = parser.parse_args()
    count_filter_layers(args.database_path)
