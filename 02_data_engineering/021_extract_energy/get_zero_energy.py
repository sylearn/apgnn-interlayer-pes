import os
import numpy as np
import pandas as pd
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.outputs import Outcar
from dotenv import load_dotenv

load_dotenv()

def get_ab_area(poscar_path):
    """计算POSCAR中ab平面的面积"""
    structure = Structure.from_file(poscar_path)
    # 获取晶格向量
    lattice = structure.lattice
    # 计算a和b向量的叉积的模得到面积
    area = np.linalg.norm(np.cross(lattice.matrix[0], lattice.matrix[1]))
    return area

def get_final_energy(outcar_path):
    """从OUTCAR中获取最终能量"""
    try:
        outcar = Outcar(outcar_path)
        # 获取最终能量
        final_energy = outcar.final_energy
        return final_energy
    except:
        return None

def process_materials(csv_path, zero_result_path):
    """处理所有材料并收集数据"""
    results = []
    failed_materials = []  # 新增：记录失败的材料
    
    # 遍历zero_result目录下的所有材料文件夹
    for material in os.listdir(zero_result_path):
        material_path = os.path.join(zero_result_path, material)
        if not os.path.isdir(material_path):
            continue
        
        # 零点能结果路径
        energy_path = material_path
        # 获取POSCAR和OUTCAR的路径
        poscar_path = os.path.join(energy_path, "POSCAR")
        outcar_path = os.path.join(energy_path, "OUTCAR")
        
        if not (os.path.exists(poscar_path) and os.path.exists(outcar_path)):
            print(f"文件夹 {material_path} 不存在POSCAR或OUTCAR")
            failed_materials.append(material)
            continue
            
        # 计算面积
        area = get_ab_area(poscar_path)
        # 获取能量
        energy = get_final_energy(outcar_path)
        print(f"材料: {material}, 面积: {area}, 能量: {energy}")
        
        if energy is not None:
            energy_2 = energy * 2
            barrier = energy_2 / area
            
            results.append({
                "material": material,
                "area": area,
                "energy*2": energy_2,
                "barrier": barrier
            })
        else:
            # 新增：记录读取能量失败的材料
            failed_materials.append(material)
            print(f"警告：无法读取材料 {material} 的能量数据")
    
    # 创建DataFrame并保存为CSV  
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    
    # 新增：将失败的材料列表保存到文件
    failed_materials_path = os.path.join(os.path.dirname(csv_path), "failed_materials.txt")
    with open(failed_materials_path, 'w') as f:
        f.write('\n'.join(failed_materials))
    
    print(f"处理完成，共处理了 {len(results)} 个材料")
    print(f"失败的材料数量：{len(failed_materials)}，详细信息已保存到 failed_materials.txt")

if __name__ == "__main__":

    # 计算零点能的材料路径
    material_path = os.getenv("ZOERO_RESULT_PATH")
    # 计算零点能的csv保存路径(与材料路径同级)
    save_csv_path = os.path.join(os.path.dirname(material_path), "zero_energy.csv")
    # 处理材料
    process_materials(save_csv_path, material_path)
