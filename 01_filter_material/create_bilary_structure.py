import os
import time
import shutil
import argparse
from typing import List, Tuple


import numpy as np
import tqdm
from utils.sy import possible_combination, read_structure
from utils.utils import read_poscar, write_full_poscar, rotation_matrix_axis_angle

# 设置 NumPy 不使用科学计数法
np.set_printoptions(suppress=True)

class BilayerStructureGenerator:
    def __init__(self, xy_accuracy: float = 0.5, interlayer_distance_min: float = 2.7, interlayer_distance_max: float = 3.3, interlayer_distance_step: float = 0.1):
        """
        初始化双层结构生成器

        Args:
            xy_accuracy: x,y方向的步长
            interlayer_distance_min: 层间距最小值
            interlayer_distance_max: 层间距最大值
            interlayer_distance_step: 层间距移动的步长
        """
        self.xy_accuracy = xy_accuracy  #x,y方向的步长
        self.interlayer_distance_min = interlayer_distance_min   #层间距最小值
        self.interlayer_distance_max = interlayer_distance_max   #层间距最大值
        self.interlayer_distance_step = interlayer_distance_step   #层间距移动的步长

    def generate_structures(self, filename: str, possible_combinations: List[List[int]])->None:
        """
        生成双层结构

        Args:
            filename: 读取的 POSCAR 文件路径(如：BN/POSCAR)
            possible_combinations: 堆叠方式列表
        """
        
        poscar_data = self._read_poscar(filename)
        dirname = os.path.dirname(filename) #文件夹路径(如：BN)

        #生成结构
        for stack_type, angles in enumerate(possible_combinations):
            for angle in angles:
                self._generate_structure_for_angle(poscar_data, dirname, stack_type, angle)

    def _read_poscar(self, filename: str) :
        """读取 POSCAR 文件并返回标准化的数据"""
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = read_poscar(filename)
        
        if coordinates_sys == "Direct":
            coordinates = coordinates.dot(lattice)
            coordinates_sys = "Cartesian"

        return name, scale, lattice, elements, num_elements, coordinates_sys, coordinates

    def _generate_structure_for_angle(self, poscar_data: Tuple, dirname: str, stack_type: int, angle: int)->None:
        """为特定角度生成结构"""
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = poscar_data
        
        if stack_type == 0:
            self._generate_aa_stacking(dirname, angle, poscar_data)
        elif stack_type == 1:
            self._generate_ab_stacking(dirname, angle, poscar_data)
        elif stack_type == 2:
            self._generate_bb_stacking(dirname, angle, poscar_data)

    def _generate_aa_stacking(self, dirname: str, angle: int, poscar_data: Tuple)->None:
        """生成 AA 堆叠结构"""
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = poscar_data
        
        bilary_structure_type = f"AA_{angle}"
        bilary_structure_path = os.path.join(dirname, bilary_structure_type)
        self._create_or_recreate_directory(bilary_structure_path)

        rotated_coordinates = self._rotate_coordinates(coordinates, [0, 0, 1], angle)
        self._generate_grid_structures(bilary_structure_path, poscar_data, rotated_coordinates, lattice)

    def _generate_ab_stacking(self, dirname: str, angle: int, poscar_data: Tuple)->None:
        """生成 AB 堆叠结构"""
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = poscar_data
        
        bilary_structure_type = f"AB_{angle}"
        bilary_structure_path = os.path.join(dirname, bilary_structure_type)
        self._create_or_recreate_directory(bilary_structure_path)

        rotated_coordinates = self._rotate_coordinates(coordinates, [1, 0, 0], 180)
        rotated_coordinates = self._rotate_coordinates(rotated_coordinates, [0, 0, 1], angle)
        self._generate_grid_structures(bilary_structure_path, poscar_data, rotated_coordinates, lattice)

    def _generate_bb_stacking(self, dirname: str, angle: int, poscar_data: Tuple)->None:
        """生成 BB 堆叠结构"""
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = poscar_data
        
        bilary_structure_type = f"BB_{angle}"
        bilary_structure_path = os.path.join(dirname, bilary_structure_type)
        self._create_or_recreate_directory(bilary_structure_path)

        lattice_bb = self._calculate_bb_lattice(lattice)
        bottom_coordinates = self._rotate_coordinates(coordinates, [1, 0, 0], 180)
        top_coordinates = self._rotate_coordinates(bottom_coordinates, [0, 0, 1], angle)
        self._generate_grid_structures(bilary_structure_path, poscar_data, top_coordinates, lattice_bb, bottom_coordinates)

    def _create_or_recreate_directory(self, path: str):
        """创建或重新创建目录"""
        if os.path.exists(path):
            shutil.rmtree(path)
        os.mkdir(path)

    def _rotate_coordinates(self, coordinates: np.ndarray, axis: List[float], angle: float) -> np.ndarray:
        """旋转坐标"""
        rotation_matrix = rotation_matrix_axis_angle(axis, np.radians(angle))
        rotated_coordinates = np.dot(rotation_matrix, coordinates.T).T
        center = np.mean(coordinates, axis=0)
        new_center = np.mean(rotated_coordinates, axis=0)
        return rotated_coordinates - (new_center - center)

    def _calculate_bb_lattice(self, lattice: np.ndarray) -> np.ndarray:
        """计算 BB 堆叠的晶格参数"""
        angle = np.arccos(np.dot(lattice[0], lattice[1]) / (np.linalg.norm(lattice[0]) * np.linalg.norm(lattice[1])))
        angle_new = np.pi - angle
        angle_diff = angle_new - angle
        rotation_matrix = rotation_matrix_axis_angle([0, 0, 1], angle_diff)
        lattice_bb = lattice.copy()
        lattice_bb[1] = np.dot(rotation_matrix, lattice[1])
        return lattice_bb

    def _generate_grid_structures(self, base_path: str, poscar_data: Tuple, top_coordinates: np.ndarray, 
                                  lattice: np.ndarray, bottom_coordinates: np.ndarray = None):
        """
        生成网格化结构

        Args:
            base_path: 基路径(如：BN/AA_0)
            poscar_data: POSCAR 数据
            top_coordinates: 上层坐标
            lattice: 晶格参数
            bottom_coordinates: 下层坐标
        """
        
        """生成网格化结构"""
        name, scale, _, elements, num_elements, coordinates_sys, coordinates = poscar_data
        
        a_norm, b_norm = np.linalg.norm(lattice[0]), np.linalg.norm(lattice[1])
        a_num, b_num = int(np.ceil(a_norm / self.xy_accuracy)) + 1, int(np.ceil(b_norm / self.xy_accuracy)) + 1

        elements_new = elements * 2
        num_elements_new = num_elements * 2

        # 计算材料的厚度
        thickness = np.max(coordinates[:, 2]) - np.min(coordinates[:, 2])
        count = 0
        #生成网格化结构
        for interlayer_distance in np.arange(self.interlayer_distance_min, self.interlayer_distance_max, self.interlayer_distance_step):
            for k in range(a_num):
                for l in range(b_num):
                    #创建文件夹
                    grid_path = os.path.join(base_path, f"{k}_{l}_{interlayer_distance*100:.0f}".replace('.', '_'))
                    os.mkdir(grid_path)
                    count += 1
                    da = k * self.xy_accuracy * lattice[0] / a_norm
                    db = l * self.xy_accuracy * lattice[1] / b_norm
                    dc = np.array([0, 0, interlayer_distance + thickness])
                    dabc = da + db + dc
                    # 计算新的上层坐标
                    top_coordinates_new = top_coordinates + dabc

                    if bottom_coordinates is None:
                        combined_coordinates = np.vstack((coordinates, top_coordinates_new))
                    else:
                        combined_coordinates = np.vstack((bottom_coordinates, top_coordinates_new))

                    #写入POSCAR文件
                    write_full_poscar(
                        filename=os.path.join(grid_path, "POSCAR"),
                        name=name, lattice=lattice, elements=elements_new,
                        num_elements=num_elements_new, coordinates_sys=coordinates_sys,
                        coordinates=combined_coordinates, scale=scale, selective=False
                    )
        print(f"对于 {name} 结构,{base_path.split('/')[-1]} 堆叠方式，共生成 {count} 个网格结构")

def main():
    parser = argparse.ArgumentParser(
        description="创建双层结构。"
    )
    parser.add_argument('--xy_accuracy', type=float, default=0.5, help='平移的精度')
    #增加层间距参数
    parser.add_argument('--interlayer_distance_min', type=float, default=2.7, help='层间距最小值')
    parser.add_argument('--interlayer_distance_max', type=float, default=3.3, help='层间距最大值')
    #间隔
    parser.add_argument('--interlayer_distance_step', type=float, default=0.2, help='层间距间隔')
    parser.add_argument('--source_path', type=str, required=True, help='源文件路径')
    args = parser.parse_args()
    
    xy_accuracy = args.xy_accuracy
    interlayer_distance_min = args.interlayer_distance_min
    interlayer_distance_max = args.interlayer_distance_max
    interlayer_distance_step = args.interlayer_distance_step
    source_path = args.source_path
    grid_path=os.path.dirname(source_path)

    #创建文件夹:
    grid_path = os.path.join(
        grid_path,
        f"grid_{xy_accuracy}_{interlayer_distance_min}_{interlayer_distance_max}_{interlayer_distance_step}"
    )
    
    if os.path.exists(grid_path):
        print(f"删除已存在的文件夹: {grid_path}")
        shutil.rmtree(grid_path)
    print(f"创建新文件夹: {grid_path}")
    #复制源文件夹到新文件夹
    shutil.copytree(source_path, grid_path)

    generator = BilayerStructureGenerator(xy_accuracy, interlayer_distance_min, interlayer_distance_max, interlayer_distance_step)
    total_structures = 0
    start_time = time.time()

    for formula_pretty in tqdm.tqdm(os.listdir(grid_path)):
        formula_path = os.path.join(grid_path, formula_pretty)
        #如果文件夹不存在，则跳过
        if not os.path.isdir(formula_path):
            continue

        poscar_file = os.path.join(formula_path, "POSCAR")
        structure = read_structure(poscar_file)
        #获取可能的堆叠方式
        possible_combinations = possible_combination(structure)

        print(f"处理 {formula_pretty} 结构")
        total_possibilities = sum(len(comb) for comb in possible_combinations)
        print(f"共有 {total_possibilities} 种可能性")
        total_structures += total_possibilities
        #生成结构
        generator.generate_structures(poscar_file, possible_combinations)

    end_time = time.time()
    print(f"\n共处理 {len(os.listdir(grid_path))} 个结构")
    print(f"总共生成 {total_structures} 种可能性")
    print(f"程序耗时 {end_time - start_time:.2f} 秒")

if __name__ == "__main__":
    main()
