import os
import json
import time
import shutil
from typing import List, Tuple, Dict

import numpy as np
from utils.sy import possible_combination, read_structure
from utils.utils import read_poscar, write_full_poscar, rotation_matrix_axis_angle

np.set_printoptions(suppress=True)

# ========================= 参数配置区 =========================
XY_ACCURACY = 0.5
OUTPUT_DIR = "result/valid"
MATERIAL_JSON = "07_valid/material.json"
# ========================= 参数配置区 END =========================


def load_tasks(json_path: str) -> List[Dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


STACKING_TYPE_MAP = {"AA": 0, "AB": 1, "BB": 2}


class BilayerStructureGenerator:
    def __init__(self, xy_accuracy: float = 0.5):
        self.xy_accuracy = xy_accuracy

    def generate_structures(
        self,
        filename: str,
        stacking_config: Dict[str, List[int]],
        distances: List[float],
        output_path: str,
    ) -> int:
        """
        生成双层结构

        Args:
            filename: POSCAR 文件路径
            stacking_config: 堆叠方式配置，如 {"AA": [0, 180], "AB": [0]}
            distances: 层间距数组
            output_path: 输出目录

        Returns:
            生成的结构总数
        """
        poscar_data = self._read_poscar(filename)
        total = 0

        for stack_name, angles in stacking_config.items():
            stack_type = STACKING_TYPE_MAP[stack_name]
            for angle in angles:
                count = self._generate_structure_for_angle(
                    poscar_data, output_path, stack_type, stack_name, angle, distances
                )
                total += count

        return total

    def _read_poscar(self, filename: str):
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = read_poscar(filename)
        if coordinates_sys == "Direct":
            coordinates = coordinates.dot(lattice)
            coordinates_sys = "Cartesian"
        return name, scale, lattice, elements, num_elements, coordinates_sys, coordinates

    def _generate_structure_for_angle(
        self,
        poscar_data: Tuple,
        output_path: str,
        stack_type: int,
        stack_name: str,
        angle: int,
        distances: List[float],
    ) -> int:
        if stack_type == 0:
            return self._generate_aa_stacking(output_path, angle, poscar_data, distances)
        elif stack_type == 1:
            return self._generate_ab_stacking(output_path, angle, poscar_data, distances)
        elif stack_type == 2:
            return self._generate_bb_stacking(output_path, angle, poscar_data, distances)
        return 0

    def _generate_aa_stacking(self, output_path: str, angle: int, poscar_data: Tuple, distances: List[float]) -> int:
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = poscar_data
        bilary_structure_type = f"AA_{angle}"
        bilary_structure_path = os.path.join(output_path, bilary_structure_type)
        self._create_or_recreate_directory(bilary_structure_path)

        rotated_coordinates = self._rotate_coordinates(coordinates, [0, 0, 1], angle)
        return self._generate_grid_structures(bilary_structure_path, poscar_data, rotated_coordinates, lattice, distances)

    def _generate_ab_stacking(self, output_path: str, angle: int, poscar_data: Tuple, distances: List[float]) -> int:
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = poscar_data
        bilary_structure_type = f"AB_{angle}"
        bilary_structure_path = os.path.join(output_path, bilary_structure_type)
        self._create_or_recreate_directory(bilary_structure_path)

        rotated_coordinates = self._rotate_coordinates(coordinates, [1, 0, 0], 180)
        rotated_coordinates = self._rotate_coordinates(rotated_coordinates, [0, 0, 1], angle)
        return self._generate_grid_structures(bilary_structure_path, poscar_data, rotated_coordinates, lattice, distances)

    def _generate_bb_stacking(self, output_path: str, angle: int, poscar_data: Tuple, distances: List[float]) -> int:
        name, scale, lattice, elements, num_elements, coordinates_sys, coordinates = poscar_data
        bilary_structure_type = f"BB_{angle}"
        bilary_structure_path = os.path.join(output_path, bilary_structure_type)
        self._create_or_recreate_directory(bilary_structure_path)

        lattice_bb = self._calculate_bb_lattice(lattice)
        bottom_coordinates = self._rotate_coordinates(coordinates, [1, 0, 0], 180)
        top_coordinates = self._rotate_coordinates(bottom_coordinates, [0, 0, 1], angle)
        return self._generate_grid_structures(
            bilary_structure_path, poscar_data, top_coordinates, lattice_bb, distances, bottom_coordinates
        )

    def _create_or_recreate_directory(self, path: str):
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path, exist_ok=True)

    def _rotate_coordinates(self, coordinates: np.ndarray, axis: List[float], angle: float) -> np.ndarray:
        rotation_matrix = rotation_matrix_axis_angle(axis, np.radians(angle))
        rotated_coordinates = np.dot(rotation_matrix, coordinates.T).T
        center = np.mean(coordinates, axis=0)
        new_center = np.mean(rotated_coordinates, axis=0)
        return rotated_coordinates - (new_center - center)

    def _calculate_bb_lattice(self, lattice: np.ndarray) -> np.ndarray:
        angle = np.arccos(np.dot(lattice[0], lattice[1]) / (np.linalg.norm(lattice[0]) * np.linalg.norm(lattice[1])))
        angle_new = np.pi - angle
        angle_diff = angle_new - angle
        rotation_matrix = rotation_matrix_axis_angle([0, 0, 1], angle_diff)
        lattice_bb = lattice.copy()
        lattice_bb[1] = np.dot(rotation_matrix, lattice[1])
        return lattice_bb

    def _generate_grid_structures(
        self,
        base_path: str,
        poscar_data: Tuple,
        top_coordinates: np.ndarray,
        lattice: np.ndarray,
        distances: List[float],
        bottom_coordinates: np.ndarray = None,
    ) -> int:
        name, scale, _, elements, num_elements, coordinates_sys, coordinates = poscar_data

        a_norm = np.linalg.norm(lattice[0])
        b_norm = np.linalg.norm(lattice[1])
        a_num = int(np.ceil(a_norm / self.xy_accuracy)) + 1
        b_num = int(np.ceil(b_norm / self.xy_accuracy)) + 1

        elements_new = elements * 2
        num_elements_new = num_elements * 2
        thickness = np.max(coordinates[:, 2]) - np.min(coordinates[:, 2])

        count = 0
        for d in distances:
            for k in range(a_num):
                for l in range(b_num):
                    grid_path = os.path.join(base_path, f"{k}_{l}_{d*100:.0f}".replace('.', '_'))
                    os.mkdir(grid_path)
                    count += 1

                    da = k * self.xy_accuracy * lattice[0] / a_norm
                    db = l * self.xy_accuracy * lattice[1] / b_norm
                    dc = np.array([0, 0, d + thickness])
                    top_coordinates_new = top_coordinates + da + db + dc

                    if bottom_coordinates is None:
                        combined = np.vstack((coordinates, top_coordinates_new))
                    else:
                        combined = np.vstack((bottom_coordinates, top_coordinates_new))

                    write_full_poscar(
                        filename=os.path.join(grid_path, "POSCAR"),
                        name=name, lattice=lattice, elements=elements_new,
                        num_elements=num_elements_new, coordinates_sys=coordinates_sys,
                        coordinates=combined, scale=scale, selective=False,
                    )

        stacking_label = base_path.split('/')[-1]
        print(f"  {stacking_label}: 生成 {count} 个网格结构")
        return count


def resolve_stacking(poscar_path: str, stacking_config) -> Dict[str, List[int]]:
    """
    解析堆叠配置。如果为 "auto"，则根据对称性自动计算。

    Returns:
        {"AA": [0, 180], "AB": [0], ...} 格式的字典
    """
    if isinstance(stacking_config, dict):
        return stacking_config

    structure = read_structure(poscar_path)
    flip = possible_combination(structure)

    result = {}
    type_names = ["AA", "AB", "BB"]
    for i, name in enumerate(type_names):
        if flip[i]:
            result[name] = flip[i]
    return result


def main():
    tasks = load_tasks(MATERIAL_JSON)
    generator = BilayerStructureGenerator(xy_accuracy=XY_ACCURACY)
    start_time = time.time()
    total_structures = 0

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for task in tasks:
        mat_name = task["name"]
        poscar_path = task["poscar"]
        distances = task["distances"]

        print(f"\n{'='*50}")
        print(f"材料: {mat_name}")
        print(f"POSCAR: {poscar_path}")
        print(f"距离: {distances}")

        stacking = resolve_stacking(poscar_path, task["stacking"])
        print(f"堆叠方式: {stacking}")
        print(f"{'='*50}")

        mat_output = os.path.join(OUTPUT_DIR, mat_name)
        os.makedirs(mat_output, exist_ok=True)

        monolayer_dst = os.path.join(mat_output, "POSCAR")
        if not os.path.exists(monolayer_dst):
            shutil.copy2(poscar_path, monolayer_dst)

        count = generator.generate_structures(poscar_path, stacking, distances, mat_output)
        total_structures += count

    elapsed = time.time() - start_time
    print(f"\n{'='*50}")
    print(f"共处理 {len(tasks)} 个材料，生成 {total_structures} 个结构")
    print(f"耗时 {elapsed:.2f} 秒")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
