import numpy as np
import json
import os
from typing import Dict, List, Tuple, Union

# 锕系元素和氙气列表
Ac = [
    'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf',
    'Es', 'Fm', 'Md', 'No', 'Lr', 'Xe'
]

def read_poscar_data(data: Dict) -> Tuple[str, List[List[float]], List[str], np.ndarray, int, List[List[List[float]]], bool]:
    """
    读取POSCAR数据并提取相关信息。

    参数:
        data (Dict): 包含POSCAR文件数据的字典。

    返回:
        Tuple: 包含以下元素的元组：
            - formula_pretty (str): 美化后的化学式
            - lattice (List[List[float]]): 晶格矩阵
            - chemsys (List[str]): 化学系统中的元素列表
            - numele (np.ndarray): 每种元素的数量
            - total_elenum (int): 原子总数
            - elepos (List[List[List[float]]]): 每种元素的原子位置列表
            - I_Ac (bool): 是否包含锕系元素
    """
    formula_pretty = data["formula_pretty"]
    lattice = data["structure"]["lattice"]["matrix"]
    chemsys = data["chemsys"].split("-")
    
    I_Ac = any(element in Ac for element in chemsys)
    
    numele = np.zeros(data["nelements"], dtype=int)
    total_elenum = len(data["structure"]["sites"])
    elepos = [[] for _ in range(len(chemsys))]
    
    for site in data["structure"]["sites"]:
        element_index = chemsys.index(site["label"])
        numele[element_index] += 1
        elepos[element_index].append(site["xyz"])

    return formula_pretty, lattice, chemsys, numele, total_elenum, elepos, I_Ac

def save_json_data(data: Union[Dict, str], filename: str) -> None:
    """
    将数据保存为格式化的JSON文件。

    参数:
        data (Union[Dict, str]): 要保存的数据，可以是字典或JSON字符串。
        filename (str): 保存文件的路径。
    """
    if isinstance(data, dict):
        parsed_data = data
    else:
        parsed_data = json.loads(data)
    
    with open(filename, 'w') as file:
        json.dump(parsed_data, file, indent=4)

def read_poscar(filename: str) -> Tuple[str, float, np.ndarray, List[str], List[int], str, np.ndarray]:
    """
    读取POSCAR文件，返回POSCAR文件中的信息。

    参数:
        filename (str): POSCAR文件路径

    返回:
        Tuple: 包含以下元素的元组：
            - name (str): POSCAR文件的第一行注释
            - scale (float): 比例因子
            - lattice (np.ndarray): 晶格矢量
            - elements (List[str]): 元素符号列表
            - num_elements (List[int]): 每种元素的个数列表
            - coordinates_sys (str): 坐标系类型
            - coordinates (np.ndarray): 原子坐标
    """
    with open(filename) as f:
        lines = f.readlines()
        
    name = lines[0].strip()
    try:
        scale = float(lines[1])
        lattice = np.array([line.split() for line in lines[2:5]], dtype=float)
        elements = lines[5].split()
        num_elements = list(map(int, lines[6].split()))
    except ValueError:
        scale = 1.0
        lattice = np.array([line.split() for line in lines[1:4]], dtype=float)
        elements = lines[4].split()
        num_elements = list(map(int, lines[5].split()))
    num_atoms = sum(num_elements)
    
    if lines[7].strip().lower() == "selective dynamics":
        coordinates_sys = lines[8].strip()
        coordinates = np.array([line.split()[:3] for line in lines[9:9 + num_atoms]], dtype=float)
    else:
        coordinates_sys = lines[7].strip()
        coordinates = np.array([line.split()[:3] for line in lines[8:8 + num_atoms]], dtype=float)

    return name, scale, lattice, elements, num_elements, coordinates_sys, coordinates

def write_poscar(filename: str, formula_pretty: str, lattice: List[List[float]], chemsys: List[str], numele: List[int], elepos: List[List[List[float]]], scale: float = 1.0) -> None:
    """
    将结构信息写入POSCAR文件。

    参数:
        filename (str): 输出文件路径
        formula_pretty (str): 美化后的化学式
        lattice (List[List[float]]): 晶格矢量
        chemsys (List[str]): 化学系统中的元素列表
        numele (List[int]): 每种元素的数量列表
        elepos (List[List[List[float]]]): 每种元素的原子位置列表
        scale (float, optional): 比例因子，默认为1.0
    """
    with open(filename, "w") as f:
        f.write(f"{formula_pretty}\n")
        f.write(f"{scale:.10f}\n")
        
        for row in lattice:
            f.write(f"{row[0]:.10f} {row[1]:.10f} {row[2]:.10f}\n")
        f.write(" ".join(chemsys) + "\n")
        f.write(" ".join(map(str, numele)) + "\n")
        f.write("Cartesian\n")
        for element_positions in elepos:
            for pos in element_positions:
                f.write(f"{pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}\n")

def write_full_poscar(filename: str, name: str, lattice: np.ndarray, elements: List[str], num_elements: List[int], coordinates_sys: str, coordinates: np.ndarray, scale: float = 1.0, selective: bool = False, selective_type: Union[List[List[str]], List[str]] = None) -> None:
    """
    写入POSCAR文件

    参数:
        filename (str): 写入的文件路径
        name (str): POSCAR文件的第一行:注释
        lattice (np.ndarray): POSCAR文件的第三行到第五行:晶格矢量
        elements (List[str]): POSCAR文件的第六行:元素符号
        num_elements (List[int]): POSCAR文件的第七行:每种元素的个数
        coordinates_sys (str): POSCAR文件的第八行或第九行:坐标系
        coordinates (np.ndarray): POSCAR文件的后续行:原子坐标
        scale (float, optional): POSCAR文件的第二行:比例因子 默认为1.0
        selective (bool, optional): POSCAR文件是否包含Selective dynamics
        selective_type (Union[List[List[str]], List[str]], optional): POSCAR文件的原子的T/F
    """
    with open(filename, "w") as f:
        f.write(f"{name}\n")
        f.write(f"{scale:.10f}\n")

        for i in range(3):
            f.write(" ".join([f"{x:.10f}" for x in lattice[i]]) + "\n")

        f.write(" ".join(elements) + "\n")
        f.write(" ".join([str(x) for x in num_elements]) + "\n")

        if selective:
            f.write("Selective dynamics\n")
        f.write(f"{coordinates_sys}\n")

        for i, coord in enumerate(coordinates):
            f.write(" ".join([f"{x:.10f}" for x in coord]))
            if selective:
                if isinstance(selective_type[0], list):
                    f.write(" " + " ".join(selective_type[i]))
                else:
                    f.write(" " + " ".join(selective_type))
            f.write("\n")

def dir_name(dirname: str, extension: int = 0) -> str:
    """
    文件命名函数

    参数:
        dirname (str): 文件夹名称
        extension (int, optional): 如果文件夹名存在，后缀名

    返回:
        str: 文件名
    """
    if not os.path.exists(dirname):
        return dirname
    else:
        extension += 1
        if extension == 1:
            dirname = dirname + "_" + str(extension)
        else:
            dirname = dirname[:-1] + str(extension)
        return dir_name(dirname, extension)

def rotation_matrix_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """
    计算绕轴旋转的旋转矩阵,是一个3*3的矩阵，旋转是逆时针方向

    参数:
        axis (np.ndarray): 旋转轴,是通过两个向量的叉乘得到的。
        angle (float): 旋转角度,是弧度制，通过两个向量的点乘得到的。

    返回:
        np.ndarray: 旋转矩阵

    特殊情况：
        1.若axis=0，且angle=0 则返回单位矩阵
        2.若axis=0，且angle=pi 则返回绕001轴旋转180度的矩阵(本质上任意轴旋转180度的矩阵都是一样的)
    """
    if np.linalg.norm(axis) == 0 and (angle - 0) < 1e-6:
        return np.eye(3)
    if np.linalg.norm(axis) == 0 and (angle - np.pi) < 1e-6:
        return np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])

    axis = np.array(axis)
    axis = axis / np.linalg.norm(axis)
    a = axis[0]
    b = axis[1]
    c = axis[2]
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    rotation_matrix = np.array(
        [
            [
                cos_angle + a**2 * (1 - cos_angle),
                a * b * (1 - cos_angle) - c * sin_angle,
                a * c * (1 - cos_angle) + b * sin_angle,
            ],
            [
                a * b * (1 - cos_angle) + c * sin_angle,
                cos_angle + b**2 * (1 - cos_angle),
                b * c * (1 - cos_angle) - a * sin_angle,
            ],
            [
                a * c * (1 - cos_angle) - b * sin_angle,
                b * c * (1 - cos_angle) + a * sin_angle,
                cos_angle + c**2 * (1 - cos_angle),
            ],
        ]
    )
    return rotation_matrix

def pos_normalize(coordinates: np.ndarray) -> np.ndarray:
    """
    将分数坐标归一化到 [0, 1) 区间。

    参数:
        coordinates (np.ndarray): 原子坐标数组

    返回:
        np.ndarray: 归一化后的坐标数组
    注释：很好的方法，通过取余数的方法，将分数坐标归一化到 [0, 1) 区间。
    原理：a%b=a-b*floor(a/b)，余数值得定义范围是0到|b|，所以通过取余数的方法，将分数坐标归一化到 [0, 1) 区间。
    """
    return coordinates % 1.0
