import numpy as np
import os
import pymatgen.core as pt
import re
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from functools import partial

def generate_grid_points(a, b, m, n):
    """
    生成网格点:
    将一个单位正方形区域划分为m*n个小正方形区域，每个小正方形的顶点坐标为(i/m, j/n)，其中i,j为整数。
    然后将每个小正方形的顶点坐标映射到原始坐标系中。
    """
    a = np.array(a)
    b = np.array(b)
    # 生成网格点
    M = np.linspace(0, 1, m)
    N = np.linspace(0, 1, n)
    dM, dN = np.meshgrid(M, N)
    # 将网格点转换为原始坐标系
    DX = a[0] * dM + b[0] * dN
    DY = a[1] * dM + b[1] * dN
    return np.array(DX), np.array(DY)

def get_stack_samples_list(samples_name: str) -> list:
    """
    获取所有样本的路径

    :param samples_name: 母文件夹名称
    :return: 所有最底层文件夹的路径的列表
    """
    sample_path_list = []
    for root, dirs, files in os.walk(samples_name):
        if len(dirs) == 0:
            # 如果最后的目录包含energy 则不加入，跳过（之前的代码中因为存在零点能路径，因此加了这一判断）
            if "energy" in root.split("/")[-1]:
                continue
            sample_path_list.append(root)
    return sample_path_list

def get_stack_samples_list_optimized(samples_name: str, num_workers: int = 4) -> list:
    """
    获取所有样本的路径的优化版本，使用多进程加速处理

    :param samples_name: 母文件夹名称
    :param num_workers: 并行处理的工作进程数，默认为4
    :return: 所有最底层文件夹的路径的列表
    """
    def _process_directory(root_dir):
        """处理单个目录的辅助函数"""
        result = []
        try:
            for root, dirs, files in os.walk(root_dir):
                if len(dirs) == 0:
                    if "energy" in root.split("/")[-1]:
                        continue
                    result.append(root)
                # 提前终止条件：如果目录名包含特定关键字，跳过该目录
                dirs[:] = [d for d in dirs if not d.startswith('.')]  # 跳过隐藏目录
        except Exception as e:
            print(f"处理目录 {root_dir} 时发生错误: {str(e)}")
        return result

    # 获取顶层目录列表
    try:
        top_level_dirs = [os.path.join(samples_name, d) for d in os.listdir(samples_name)
                         if os.path.isdir(os.path.join(samples_name, d))]
    except Exception as e:
        print(f"读取目录 {samples_name} 失败: {str(e)}")
        return []

    if not top_level_dirs:
        return [samples_name] if os.path.isdir(samples_name) else []

    # 使用进程池并行处理
    num_workers = min(num_workers, len(top_level_dirs), mp.cpu_count())
    all_paths = []
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # 并行处理每个顶层目录
        results = list(executor.map(_process_directory, top_level_dirs))
        
    # 合并结果
    for result in results:
        all_paths.extend(result)
    
    return sorted(all_paths)  # 排序以保持结果一致性

def get_stack_samples_list_generator(samples_name: str):
    """
    获取所有样本的路径的生成器版本，适用于需要逐个处理路径的场景

    :param samples_name: 母文件夹名称
    :yield: 每个最底层文件夹的路径
    """
    for root, dirs, files in os.walk(samples_name):
        if len(dirs) == 0:
            if "energy" in root.split("/")[-1]:
                continue
            yield root

def get_energy_0_samples_pd(samples_name):
    """
    获取所有0能量样本的路径

    :param samples_name: 母文件夹名称
    :return: 包含材料信息的DataFrame，如果出错则返回空DataFrame
    """
    
    # 生成空pd   
    sample_path_of_energy_0 = pd.DataFrame(columns=["material", "area", "energy*2", "barrier"])

    for root, dirs, files in os.walk(samples_name):
        if len(dirs) == 0:
            # 如果最后的目录包含energy 则加入，否则跳过
            if "energy_0" in root.split("/")[-1]:
                try:
                    # 获取材料名称
                    material_name = root.split("/")[-2]
                    
                    # 获取能量
                    outcar_path = os.path.join(root, "OUTCAR")
                    energy = read_OUTCAR(outcar_path)
                    if np.isnan(energy[0]):
                        print(f"警告：跳过样本 {material_name}，因为无法读取能量")
                        continue
                        
                    # 获取poscar信息并计算面积
                    poscar_path = os.path.join(root, "POSCAR")
                    try:
                        poscar_data = read_POSCAR(poscar_path)
                        name, scale, lattice, elements, num_elements, coordinates_type, coordinates_d, coordinates_c = poscar_data
                    except Exception as e:
                        print(f"警告：读取POSCAR文件失败 {poscar_path}: {str(e)}")
                        continue
                        
                    # 计算面积
                    area = np.linalg.norm(np.cross(lattice[0], lattice[1]))  # x,y平面的面积
                    if area <= 0:
                        print(f"警告：样本 {material_name} 的面积计算结果异常: {area}")
                        continue
                        
                    # 计算势垒
                    barrier = energy[0] * 2 / area
                    
                    # 将数据加入到sample_path_of_energy_0
                    new_row = pd.DataFrame([{
                        "material": material_name, 
                        "area": area, 
                        "energy*2": energy[0] * 2, 
                        "barrier": barrier
                    }])
                    sample_path_of_energy_0 = pd.concat([sample_path_of_energy_0, new_row], ignore_index=True)
                    
                except Exception as e:
                    print(f"警告：处理样本 {root} 时发生错误: {str(e)}")
                    continue
   
    return sample_path_of_energy_0


def normal_coordinates(lattice, coordinates_type, coordinates):
    """
    将坐标全部归一化到-0.5~0.5

    Parameters
    ----------
    lattice : numpy.ndarray
        晶格矢量(3 × 3)
    coordinates_type : str
        坐标系的种类(Cartesian或Direct)
    coordinates : numpy.ndarray
        原子坐标(Atoms_num × 3)

    Returns
    -------
    coordinates_d : numpy.ndarray
        归一化后的相对坐标(Atoms_num × 3)
    coordinates_c : numpy.ndarray
        归一化后的绝对坐标(Atoms_num × 3)
    """
    # 1. 将坐标系转换到Direct坐标系
    if coordinates_type.lower()[0] == "d":
        coordinates_d = coordinates
    elif coordinates_type.lower()[0] == "c":
        # Cartesian坐标系转换到Direct坐标系
        coordinates_d = np.dot(coordinates, np.linalg.inv(lattice))
    else:
        raise ValueError("coordinates_type must be 'Cartesian' or 'Direct'")

    # 2. 归一化坐标
    # 只归一x,y
    coordinates_d[:, 0:2] = (coordinates_d[:, 0:2] + 10.5) % 1 - 0.5
    # z方向不归一
    coordinates_c = np.dot(coordinates_d, lattice)

    return coordinates_d, coordinates_c

def read_POSCAR(filename: str='POSCAR'):
    """
    读取POSCAR文件中的数据

    参数:
        filename (str): POSCAR文件的路径，默认为POSCAR文件

    返回值:
        tuple: 包含以下数据的元组
            - name (str): POSCAR文件的第一行:注释
            - scale (float): POSCAR文件的第二行:比例因子
            - lattice (numpy.ndarray): POSCAR文件的第二行到第四行:晶格矢量
            - elements (List[str]): POSCAR文件的第五行:元素符号
            - num_elements (List[int]): POSCAR文件的第六行:每种元素的个数
            - coordinates_type (str): POSCAR文件的第七行或第八行:坐标系
            - coordinates_d (numpy.ndarray): 原子位置（独立坐标）
            - coordinates_c (numpy.ndarray): 原子位置（直角坐标）
    """
    with open(filename) as f:
        lines = f.readlines()

        # 读取第一行 POSCAR文件的第一行:注释
        name = lines[0].strip()
        # 比例因子
        scale = float(lines[1].strip())

        # 晶格矢量
        lattice = np.array([[float(i) for i in line.split()] for line in lines[2:5]], dtype=float)

        # 元素符号
        elements = [line.strip() for line in lines[5].split()]

        # 每种元素的个数
        num_elements = [int(i) for i in lines[6].split()]

        # 总原子数
        num_atoms = sum(num_elements)

        # 第七行可能是Selective dynamics，也可能是Cartesian或Direct
        coordinates_type = lines[7].split()[0].lower()

        # 第九行开始:原子位置
        coordinates = np.array([[float(i) for i in line.split()[:3]] for line in lines[8: 8 + num_atoms]], dtype=float)

        coordinates_d, coordinates_c = normal_coordinates(lattice, coordinates_type, coordinates)

    return name, scale, lattice, elements, num_elements, coordinates_type, coordinates_d, coordinates_c


def read_OUTCAR(outcar_path: str = "OUTCAR"):
    """
    读取OUTCAR文件中的数据

    该函数读取OUTCAR文件中的能量值，并将其作为列表形式返回。
    如果文件不存在或读取失败，返回包含 np.nan 的列表。

    :param outcar_path: OUTCAR文件的路径，缺省值为当前路径下的OUTCAR文件
    :return: OUTCAR文件中的能量值，返回值是一个列表，每个元素是一个能量值。如果读取失败，返回 [np.nan]
    """
    try:
        # 能量
        with open(outcar_path, "r") as f:
            outcar_data = f.readlines()
            # 反向读取,搜索"free  energy   TOTEN"
            outcar_data = outcar_data[::-1]
            for i in range(len(outcar_data)):
                if "free  energy   TOTEN" in outcar_data[i]:
                    # 使用正则表达式提取该行中的能量值
                    pattern = r"[-\.\d]+"  # 匹配数字和小数点
                    energy_match = re.findall(pattern, outcar_data[i])
                    # 将能量值转换为浮点数
                    energy_match = [float(i) for i in energy_match]
                    break
            else:  # 如果没有找到能量值
                print(f"警告：在文件 {outcar_path} 中没有找到能量值")
                return [np.nan]
            
            # 将能量值作为列表形式返回
            return energy_match if energy_match else [np.nan]
            
    except FileNotFoundError:
        print(f"警告：文件不存在 {outcar_path}")
        return [np.nan]
    except Exception as e:
        print(f"警告：读取文件 {outcar_path} 时发生错误: {str(e)}")
        return [np.nan]

def positions_to_list(coordinates_c: np.ndarray, Max_Atom_num: int):
    """
    将原子的绝对坐标转换为一维列表

    :param coordinates_c: 原子的绝对坐标
    :return: 一维列表,每个原子的绝对坐标

    该函数将原子的绝对坐标分成下层和上层，然后分别将每个层的x、y、z坐标提取出来，并将其拼接成一个一维列表
    """

    coordinates_c_down = coordinates_c[:int(len(coordinates_c) / 2), :]
    coordinates_c_up = coordinates_c[int(len(coordinates_c) / 2):, :]


    # 下层原子数不够，再填充 np.nan
    if len(coordinates_c_down) < Max_Atom_num:
        for i in range(Max_Atom_num - len(coordinates_c_down)):
            # 填充np.nan
            coordinates_c_down = np.vstack((coordinates_c_down, np.array([np.nan, np.nan, np.nan])))

    # 上层原子数不够，再填充 np.nan
    if len(coordinates_c_up) < Max_Atom_num:
        for i in range(Max_Atom_num - len(coordinates_c_up)):
            # 填充 np.nan
            coordinates_c_up = np.vstack((coordinates_c_up, np.array([np.nan, np.nan, np.nan])))

    # down_list X_D_1,X_D_2,...,Y_D_1,...,Z_D_1,...
    # 分别获取每层的 x, y, z 坐标并拼接成一维列表
    down_list = np.concatenate([coordinates_c_down[:, i] for i in range(3)])
    up_list = np.concatenate([coordinates_c_up[:, i] for i in range(3)])
    pos_xyz = np.concatenate((down_list, up_list)).tolist()
    return pos_xyz

def atoms_proportion(ATOMS_list: list, Max_Atom_num: int):
    """
    计算每个原子的范德华半径属性
    :param ATOMS_list: 原子列表
    :param Max_Atom_num: 最大原子数
    :return: 范德华半径属性列表
    """
    # 创建一个空列表，用于存储每个原子的范德华半径属性
    ATOMS_property_list = []

    # 遍历原子列表
    for index, atom in enumerate(ATOMS_list):
        # 如果当前原子有范德华半径属性
        if pt.Element(atom).van_der_waals_radius is not None:
            # 将范德华半径属性添加到列表中
            ATOMS_property_list.append(float(pt.Element(atom).van_der_waals_radius))
        else:
            # 如果当前原子没有范德华半径属性，打印提示信息并添加NaN
            print(f"没有原子： {atom} 的范德华半径数据。")
            ATOMS_property_list.append(np.nan)  # 修改：将 np.NAN 改为 np.nan

    # 如果范德华半径属性列表长度小于最大原子数，用NaN填充列表，直到达到最大原子数长度
    if len(ATOMS_property_list) < Max_Atom_num:
        for i in range(Max_Atom_num - len(ATOMS_property_list)):
            ATOMS_property_list.append(np.nan)  # 修改：将 np.NAN 改为 np.nan

    # 返回范德华半径属性列表
    return ATOMS_property_list

