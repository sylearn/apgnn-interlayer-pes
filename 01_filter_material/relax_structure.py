import os
import sys
import numpy as np
from dotenv import load_dotenv
from pymatgen.io.vasp.inputs import Poscar
from utils.utils import read_poscar, write_full_poscar, rotation_matrix_axis_angle, pos_normalize
import argparse

# 加载环境变量
load_dotenv()

# 设置numpy打印选项，抑制科学计数法
np.set_printoptions(suppress=True)

class StructureOptimizer:
    """
    结构优化器类，用于读取、旋转和调整晶体结构。
    """

    @staticmethod
    def read_and_rotate_poscar(filename):
        """
        读取POSCAR文件，优化晶格方向，使a轴与x轴平行，b轴在xy平面内，c轴垂直于xy平面。

        Args:
            filename (str): POSCAR文件路径
        """
        # 读取POSCAR文件
        Structure = Poscar.from_file(filename)
        Structure.structure.to(fmt="poscar", filename=filename)
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = read_poscar(filename)
        if coordinates_sys.lower()[0] == "c":
            raise ValueError(f'{name} 坐标系为Cartesian，请先转换为分数坐标')

        # 检查a轴方向
        a, b, c = lattice
        # 第一次旋转：将a轴调整到x轴
        a_target = np.array([np.linalg.norm(a), 0, 0])
        axis = np.cross(a, a_target) #从a轴到x轴的旋转轴
        
        # 如果a轴方向与a_target方向不平行，则需要旋转
        if np.linalg.norm(axis) != 0:
            print(f"\n{name} 的a轴方向为{a}, 需要旋转")
            axis = axis / np.linalg.norm(axis)  # 归一化旋转轴
            angle = np.arccos(np.dot(a, a_target) / (np.linalg.norm(a) * np.linalg.norm(a_target)))
            # 计算旋转矩阵
            rotation_matrix_a = rotation_matrix_axis_angle(axis, angle)
        # 如果a指向x轴负方向，则绕001轴旋转180度
        elif np.dot(a, a_target) == -np.linalg.norm(a) * np.linalg.norm(a_target):
            print(f"\n{name} 的a轴方向为{a}, 需要绕001轴旋转180度")
            rotation_matrix_a = np.array([[-1, 0, 0], 
                                         [0, -1, 0], 
                                         [0, 0, 1]])
        else:
            print(f"\n{name} 的a轴方向为{a}, 不需要旋转")
            rotation_matrix_a = np.identity(3)   


        # 同时旋转b和c轴
        a = np.dot(rotation_matrix_a, a)
        b = np.dot(rotation_matrix_a, b)
        c = np.dot(rotation_matrix_a, c)

        # 更新晶格参数
        lattice[0] = a
        lattice[1] = b
        lattice[2] = c

        # 第二次旋转：将b轴调整到xy平面(沿着x轴旋转,这样保证a轴与x轴平行)
        b_yz = np.array([0, b[1], b[2]])
        yz_axis = np.array([0, 1, 0])
        axis = np.cross(b_yz, yz_axis) #这个axis是沿着x轴旋转的旋转轴

        # 如果b轴方向与yz_axis方向不平行，则需要旋转
        if np.linalg.norm(axis) != 0:
            print(f"\n{name} 的b轴方向为{b}, 需要沿着x轴旋转到xy平面")
            axis = axis / np.linalg.norm(axis)  # 归一化旋转轴
            angle = np.arccos(np.dot(b_yz, yz_axis) / (np.linalg.norm(b_yz) * np.linalg.norm(yz_axis)))
            #计算旋转矩阵
            rotation_matrix_b = rotation_matrix_axis_angle(axis, angle)
        else:
            print(f"\n{name} 的b轴方向为{b}, 不需要沿着x轴旋转到xy平面")
            rotation_matrix_b = np.identity(3)
        #更新晶格参数
        a = np.dot(rotation_matrix_b, a)
        b = np.dot(rotation_matrix_b, b)
        c = np.dot(rotation_matrix_b, c)
        #更新晶格参数
        lattice[0] = a
        lattice[1] = b
        lattice[2] = c

        # 如果c轴指向负方向，绕001轴旋转180度
        if c[2] < 0:
            print(f"\n{name} 的c轴方向为{c}, 需要绕001轴旋转180度")
            rotation_matrix3 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
            c = np.dot(rotation_matrix3, c)
        else:
            print(f"\n{name} 的c轴方向为{c}, 不需要绕001轴旋转180度")

        # 更新晶格参数
        lattice[0] = a
        lattice[1] = b
        lattice[2] = c

        # 写入POSCAR文件
        write_full_poscar(filename, name, lattice, elements, num_elements, coordinates_sys, coordinates, scale=scale)

    @staticmethod
    def relax_atom_position(filename, height=0.1, c=35):
        """
        调整原子位置，使结构统一在xy平面上方height的位置。

        Args:
            filename (str): POSCAR文件路径
            height (float): 结构在z方向上的最小高度
            c (float): c轴长度
        """
        # 读取POSCAR文件
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = read_poscar(filename)

        # 将分数坐标统一到0-1之间
        coordinates = pos_normalize(coordinates)

        # 判断结构是否分布在z的上下两边
        z_range = np.max(coordinates[:, 2]) - np.min(coordinates[:, 2])
        if z_range > 0.8:
            print(f'{name} 结构分布在z的上下两边，需要调整', end='')
            max_z = np.min(coordinates[coordinates[:, 2] > 0.5][:, 2])
            dz = 1 - max_z + height
        else:
            min_z = np.min(coordinates[:, 2])
            dz = height - min_z

        # 调整z坐标
        coordinates[:, 2] += dz
        coordinates = pos_normalize(coordinates)

        # 处理z方向厚度过小的情况
        if z_range < 0.01:
            print(f'{name} 结构在优化后厚度调整为0', end='')
            coordinates[:, 2] = height
            coordinates = pos_normalize(coordinates)

        # 转换为绝对坐标并调整c轴
        coordinates = np.dot(coordinates, lattice)
        lattice[2] = np.array([0, 0, c])

        # 更新坐标系统
        coordinates_sys = "Cartesian"

        # 重写POSCAR文件
        write_full_poscar(filename, name, lattice, elements, num_elements, coordinates_sys, coordinates, scale=scale)

def process_structures(filter_material_path):
    """
    处理指定路径下的所有结构文件。

    Args:
        filter_material_path (str): 包含结构文件的目录路径
    """
    optimizer = StructureOptimizer()
    total = len(os.listdir(filter_material_path)) # 计算目录下文件数量

    for count, name in enumerate(os.listdir(filter_material_path), 1): 
        filename = os.path.join(filter_material_path, name, "POSCAR") # 拼接文件路径
        
        # 调整结构
        optimizer.read_and_rotate_poscar(filename) # 调整结构，使a轴与x轴平行，b轴在xy平面内，c轴垂直于xy平面
        optimizer.relax_atom_position(filename) # 调整结构，使结构统一在xy平面上方height的位置

        # 更新进度条
        progress = int(count * 50 / total) # 计算进度条长度
        sys.stdout.write(f"\r[{'=' * progress}{' ' * (50 - progress)}] {count * 100 // total}%") # 打印进度条
        sys.stdout.flush() # 刷新缓冲区

    print("\n所有结构已调整完毕！")

def main():
    parser = argparse.ArgumentParser(
        description="优化材料结构。"
    )
    parser.add_argument('--filter_path', type=str, required=True, help='筛选材料的路径')
    args = parser.parse_args()
    
    filter_material_path = args.filter_path
    process_structures(filter_material_path)

if __name__ == "__main__":
    main()
