import json
import os
import shutil
from typing import Dict, Any
from dotenv import load_dotenv
import argparse

import numpy as np
from pymatgen.core.structure import Structure

from utils.utils import read_poscar_data, save_json_data, write_poscar, dir_name

np.set_printoptions(suppress=True)
load_dotenv()

def filter_data(data: Dict[str, Any], filter_conditions: Dict[str, Any]) -> bool:
    """
    根据预定义的条件筛选材料数据。

    Args:
        data (Dict[str, Any]): 材料数据字典。

    Returns:
        bool: 如果数据满足所有筛选条件则返回True，否则返回False。
    """
    total_elenum = len(data["structure"]["sites"])
    
    # 检查各项筛选条件
    if not (filter_conditions["min_nelements_num"] <= data["nelements"] <= filter_conditions["max_nelements_num"]):
        return False
    if not (filter_conditions["min_atoms"] <= total_elenum <= filter_conditions["max_atoms"]):
        return False
    if data["bandgap"] < filter_conditions["band_min"]:
        return False
    if "decomposition_energy" not in data or data["decomposition_energy"] >= filter_conditions["decomposition_energy"]:
        return False
    if data['formula_pretty'] not in filter_conditions["formula_pretty"]:
        return False
    return True

def ensure_dir_empty(dir_path: str) -> None:
    """
    确保目录为空。如果目录存在，则询问用户是否删除。如果用户同意，删除目录及其所有内容；否则，退出程序。

    Args:
        dir_path (str): 目录路径。
    """
    if os.path.exists(dir_path):
        response = input(f"目录已存在：{dir_path}。是否删除并继续？(y/n): ").strip().lower()
        if response != 'y':
            print("程序已退出。")
            exit(0)
        print(f"删除已存在的目录：{dir_path}")
        shutil.rmtree(dir_path)
    os.makedirs(dir_path)
    print(f"创建新的空目录：{dir_path}")

def process_material_data(data: Dict[str, Any], save_dir: str) -> None:
    """
    处理单个材料数据，创建目录并保存相关文件。

    Args:
        data (Dict[str, Any]): 材料数据字典。
        save_dir (str): 保存目录的路径。
    """
    formula_pretty, lattice, chemsys, numele, total_elenum, elepos, I_AC = read_poscar_data(data)
    
    if I_AC:
        return  # 跳过锕系元素
    
    # 创建材料专属目录
    formula_pretty_path = dir_name(os.path.join(save_dir, formula_pretty))
    os.mkdir(formula_pretty_path)
    
    # 写入POSCAR文件
    poscar_path = os.path.join(formula_pretty_path, "POSCAR")
    write_poscar(poscar_path, formula_pretty, lattice, chemsys, numele, elepos)
    Structure.from_file(poscar_path).to(poscar_path)
    
    # 保存其他数据
    save_json_data(data, os.path.join(formula_pretty_path, "data.json"))

def main(filter_conditions: Dict[str, Any]):
    parser = argparse.ArgumentParser(
        description="根据预定义的条件筛选材料数据。"
    )
    parser.add_argument('--database_path', type=str, required=True, help='材料数据库路径')
    parser.add_argument('--save_path', type=str, required=True, help='筛选后材料的保存路径')
    args = parser.parse_args()
    
    database_path = args.database_path
    save_filter_material_path = args.save_path
    
    # 准备保存目录
    ensure_dir_empty(save_filter_material_path)
    
    filtered_count = 0
    
    # 读取和处理数据库文件
    with open(database_path, "r") as f:
        for line in f:
            data = json.loads(line)
            if filter_data(data, filter_conditions):
                process_material_data(data, save_filter_material_path)
                filtered_count += 1
    
    print(f"筛选完成，共筛选出{filtered_count}个结构，已删除锕系元素，保存位置：\n{save_filter_material_path}")

if __name__ == "__main__":
    # 定义筛选条件
    filter_conditions = {
        "band_min": 0,  # 带隙最小值
        "max_atoms": 5,  # 最大原子数(包含）
        "min_atoms": 1,  # 最小原子数(包含）
        "max_nelements_num": 2,  # 最大元素数(包含）
        "min_nelements_num": 1,  # 最小元素数(包含）
        "decomposition_energy": 0.6,  # 分解能阈值
        
        "formula_pretty": ["MoS2","BN","C","I","PtN2","Zn3Bi","Se","Hg3P","Tl2Te3","B2S3"
                        ],  # 化学式
        #"decomposition_energy_threshold": 0.5  # 分解能阈值
    }
    main(filter_conditions)

