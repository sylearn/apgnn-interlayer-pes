import os
import time
import numpy as np
import pandas as pd
import tqdm
import warnings
from dotenv import load_dotenv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from collections import defaultdict
warnings.filterwarnings('ignore')
from utils.utils_vasp import get_stack_samples_list, read_POSCAR, positions_to_list, atoms_proportion, read_OUTCAR

load_dotenv()

"""获取所有能量数据"""


def process_sample(sample_path: str, Max_Atom_num: int, d_step_xy: float) -> list:
    """处理样本,提取数据和能量"""
    outcar_path, poscar_path, potcar_path = [os.path.join(sample_path, file)
                                             for file in ["OUTCAR", "POSCAR", "POTCAR"]]
    data = extract_data(poscar_path, sample_path, Max_Atom_num, d_step_xy)
    energy = get_energy(outcar_path)
    data.append(energy)
    return data

def extract_data(poscar_path: str, sample_path: str, Max_Atom_num: int, d_step_xy: float) -> list:
    """
    通过POSCAR文件提取数据
    Args:
        poscar_path:POSCAR路径
        sample_path:样本路径(需要从路径中读取物料名称、堆栈类型、x,y,z方向的位移)
        Max_Atom_num:最大原子数
        d_step_xy:x,y方向的步长

    Returns:
        data:数据
    
    提取数据
       material_name:物料名称
       stack_type:堆栈类型
       dx,dy,dz:x,y,z方向的位移
       lattice_list:晶格常数
       ATOMS_list:下层原子种类
       ATOMS_vdw_r:下层原子Van der Waals半径
       atom_position_c:下层原子坐标
    """

    name, scale, lattice, elements, num_elements, coordinates_sys, coordinates_d, coordinates_c = read_POSCAR(poscar_path)
    lattice_list = lattice.flatten().tolist()
    #sample_path例：sampled_filter_material_0.5_3.3/C/AA_0/3_5_280，material_name=C，stack_type=AA_0，xn=3，yn=5，zn=280

    material_name, stack_type = sample_path.split("/")[-3], sample_path.split("/")[-2]
    xn, yn, zn = map(int, sample_path.split("/")[-1].split("_")[-3:])

    dx = (xn * d_step_xy * lattice[0][0] / np.linalg.norm(lattice[0]) +
          yn * d_step_xy * lattice[1][0] / np.linalg.norm(lattice[1]))
    dy = (xn * d_step_xy * lattice[0][1] / np.linalg.norm(lattice[0]) +
          yn * d_step_xy * lattice[1][1] / np.linalg.norm(lattice[1]))
    dz = float(zn)/100

    Atom_list = [elem for i, elem in enumerate(elements) for _ in range(num_elements[i])]
    ATOMS_list = Atom_list[:len(Atom_list) // 2]

    atom_position_c = positions_to_list(coordinates_c, Max_Atom_num)
    ATOMS_vdw_r = atoms_proportion(ATOMS_list, Max_Atom_num)

    if len(ATOMS_list) < Max_Atom_num:
        ATOMS_list.extend([np.nan] * (Max_Atom_num - len(ATOMS_list)))
    elif len(ATOMS_list) > Max_Atom_num:
        raise ValueError("原子数超过最大值！")

    data = ([material_name, stack_type] +
            [dx, dy, dz] +
            lattice_list +
            ATOMS_list +
            ATOMS_vdw_r +
            atom_position_c)
    return data

def get_energy(outcar_path: str) -> float:
    """
    获取能量
    """
    try:
        energy_match = read_OUTCAR(outcar_path)[0]
    except Exception:
        print(f"没有获取到能量，出错路径：{outcar_path}")
        energy_match = np.nan
        
    return energy_match

def analyze_results(data: pd.DataFrame) -> dict:
    """
    分析处理结果，生成统计报告
    
    Args:
        data: 处理后的数据DataFrame
    
    Returns:
        包含统计信息的字典
    """
    total_samples = len(data)
    successful_samples = data['Energy_DFT'].notna().sum()
    failed_samples = data['Energy_DFT'].isna().sum()
    
    # 按材料和堆叠类型统计
    material_stats = defaultdict(lambda: {'total': 0, 'success': 0, 'failed': 0})
    stack_type_stats = defaultdict(lambda: {'total': 0, 'success': 0, 'failed': 0})
    
    for _, row in data.iterrows():
        material = row['material_name']
        stack_type = row['stack_type']
        is_success = not np.isnan(row['Energy_DFT'])
        
        # 更新材料统计
        material_stats[material]['total'] += 1
        material_stats[material]['success' if is_success else 'failed'] += 1
        
        # 更新堆叠类型统计
        stack_type_stats[stack_type]['total'] += 1
        stack_type_stats[stack_type]['success' if is_success else 'failed'] += 1
    
    # 找出完全失败的材料（成功率为0）
    completely_failed_materials = [
        material for material, stats in material_stats.items()
        if stats['success'] == 0
    ]
    
    # 计算成功率最低的材料（非零成功率）
    material_success_rates = {
        material: stats['success'] / stats['total']
        for material, stats in material_stats.items()
        if stats['success'] > 0
    }
    lowest_success_rate_materials = sorted(
        material_success_rates.items(),
        key=lambda x: x[1]
    )[:5]  # 获取成功率最低的5个材料
    
    return {
        'total_samples': total_samples,
        'successful_samples': successful_samples,
        'failed_samples': failed_samples,
        'success_rate': successful_samples / total_samples * 100,
        'material_stats': dict(material_stats),
        'stack_type_stats': dict(stack_type_stats),
        'completely_failed_materials': completely_failed_materials,
        'lowest_success_rate_materials': lowest_success_rate_materials
    }

def print_analysis_report(stats: dict):
    """
    打印分析报告
    
    Args:
        stats: 统计信息字典
    """
    print("\n=== 数据处理统计报告 ===")
    print(f"总样本数: {stats['total_samples']}")
    print(f"成功样本数: {stats['successful_samples']}")
    print(f"失败样本数: {stats['failed_samples']}")
    print(f"总体成功率: {stats['success_rate']:.2f}%")
    
    print("\n=== 材料统计 ===")
    for material, m_stats in stats['material_stats'].items():
        success_rate = (m_stats['success'] / m_stats['total'] * 100) if m_stats['total'] > 0 else 0
        print(f"{material}: 总数={m_stats['total']}, 成功={m_stats['success']}, "
              f"失败={m_stats['failed']}, 成功率={success_rate:.2f}%")
    
    print("\n=== 堆叠类型统计 ===")
    for stack_type, s_stats in stats['stack_type_stats'].items():
        success_rate = (s_stats['success'] / s_stats['total'] * 100) if s_stats['total'] > 0 else 0
        print(f"{stack_type}: 总数={s_stats['total']}, 成功={s_stats['success']}, "
              f"失败={s_stats['failed']}, 成功率={success_rate:.2f}%")
    
    if stats['completely_failed_materials']:
        print("\n=== 完全失败的材料 ===")
        for material in stats['completely_failed_materials']:
            print(f"- {material}")
    
    if stats['lowest_success_rate_materials']:
        print("\n=== 成功率最低的材料（非零成功率）===")
        for material, rate in stats['lowest_success_rate_materials']:
            print(f"- {material}: {rate*100:.2f}%")

def main(stack_list: list, Max_Atom_num: int, save_file_path: str, d_step_xy: float) -> str:
    """
    主函数
    """
    print("\n开始处理数据...")
    with ProcessPoolExecutor() as executor:
        process_func = partial(process_sample, Max_Atom_num=Max_Atom_num, d_step_xy=d_step_xy) 
        samples_data = list(tqdm.tqdm(executor.map(process_func, stack_list), total=len(stack_list)))

    columns_name = set_columns_name(Max_Atom_num)
    data = pd.DataFrame(samples_data, columns=columns_name)
    
    # 生成并打印统计报告
    stats = analyze_results(data)
    print_analysis_report(stats)
    
    # 保存数据和统计结果
    data.to_csv(save_file_path, index=False, na_rep='NA')
    
    # 保存统计报告
    stats_file = save_file_path.replace('.csv', '_stats.txt')
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write("=== 数据处理统计报告 ===\n")
        f.write(f"总样本数: {stats['total_samples']}\n")
        f.write(f"成功样本数: {stats['successful_samples']}\n")
        f.write(f"失败样本数: {stats['failed_samples']}\n")
        f.write(f"总体成功率: {stats['success_rate']:.2f}%\n\n")
        
        f.write("=== 材料统计 ===\n")
        for material, m_stats in stats['material_stats'].items():
            success_rate = (m_stats['success'] / m_stats['total'] * 100) if m_stats['total'] > 0 else 0
            f.write(f"{material}: 总数={m_stats['total']}, 成功={m_stats['success']}, "
                   f"失败={m_stats['failed']}, 成功率={success_rate:.2f}%\n")
    
    print(f"\n数据已保存至：{save_file_path}")
    print(f"统计报告已保存至：{stats_file}")
    return save_file_path


def set_columns_name(Max_Atom_num: int) -> list:
    """
    生成DataFrame的列名
    """
    # 物料名称和堆栈类型
    columns_name_material = ['material_name', 'stack_type']
    
    # x 和 y 方向的位移
    columns_name_dxdy = ['dx', 'dy','dz']
    
    # 晶格常数
    columns_name_lattice = [f'lattice_{i}_{j}' for i in range(3) for j in range(3)]
    
    # 下层原子种类
    columns_name_ATOMS = [f'ATOMS_{i}' for i in range(Max_Atom_num)]
    
    # 下层原子Van der Waals半径
    columns_name_VDW_R = [f'VDW_R_{i}' for i in range(Max_Atom_num)]
    
    # 下层原子坐标
    columns_name_X_DOWN = [f'X_DOWN_{i}' for i in range(Max_Atom_num)]
    columns_name_Y_DOWN = [f'Y_DOWN_{i}' for i in range(Max_Atom_num)]
    columns_name_Z_DOWN = [f'Z_DOWN_{i}' for i in range(Max_Atom_num)]
    
    # 上层原子坐标
    columns_name_X_UP = [f'X_UP_{i}' for i in range(Max_Atom_num)]
    columns_name_Y_UP = [f'Y_UP_{i}' for i in range(Max_Atom_num)]
    columns_name_Z_UP = [f'Z_UP_{i}' for i in range(Max_Atom_num)]
    
    # DFT计算的能量
    columns_name_energy = ['Energy_DFT']
    
    columns_name = (
        columns_name_material +
        columns_name_dxdy +
        columns_name_lattice +
        columns_name_ATOMS +
        columns_name_VDW_R +
        columns_name_X_DOWN + columns_name_Y_DOWN + columns_name_Z_DOWN +
        columns_name_X_UP + columns_name_Y_UP + columns_name_Z_UP +
        columns_name_energy
    )
    return columns_name


def inital_data(project_dir: str, data_name: str, Max_Atom_num: int=10, d_step_xy: float=0.5, z_min: float=2, z_max: float=5, z_step: float=0.1) -> tuple[str, str, list]:
    """初始化数据"""
    
    # 数据保存名称
    save_name = f'data_energy.csv'
    
    # 组合保存路径和读取路径
    save_path = os.path.join(project_dir, save_name)
    read_path = os.path.join(project_dir, data_name)
    stack_list_name = os.path.join(project_dir, f'stack_list.csv')
    
    print("路径如下:")
    print("保存路径:", save_path)
    print("读取VASP计算数据路径:", read_path)
    print("栈列表保存路径:", stack_list_name)
    
    # 如果栈列表文件不存在，则生成并保存
    if not os.path.exists(stack_list_name):
        print("生成栈列表文件...")
        # 获取栈样本列表
        stack_list = get_stack_samples_list(read_path)
        # 转换为DataFrame并保存为CSV文件
        stack_list = pd.DataFrame(stack_list)
        stack_list.to_csv(stack_list_name, index=False, header=False)
        print("已保存：", stack_list_name)
    
    # 读取栈列表文件
    stack_list = pd.read_csv(stack_list_name, header=None).values.flatten()
    print('已完成样本路径获取！')
    return save_path, read_path, stack_list

if __name__ == "__main__":
    # 检查操作系统
    #if os.name != 'posix':
    #    raise SystemError("此程序只能在Linux系统上运行！")
    
    # 获取项目根目录
    project_dir = os.path.dirname(os.environ.get("FILTER_MATERIAL_PATH"))

    print(f"使用项目目录: {project_dir}")
    # 查找所有符合条件的数据目录
    all_dirs = os.listdir(project_dir)
    
    if not all_dirs:
        print("未找到符合条件的数据目录")
        exit(1)
        
    print("找到以下数据目录:")
    for i, d in enumerate(all_dirs):
        print(f"{i+1}. {d}")
    
    # 用户选择或处理所有目录
    choice = input("请选择要处理的目录序号(用逗号分隔多个序号): ")
    try:
        indices = [int(x.strip())-1 for x in choice.split(',')]
        data_names = [all_dirs[i] for i in indices]
    except (ValueError, IndexError):
        print("输入无效")
        exit(1)
    
    # 处理选定的目录
    for data_name in data_names:
        print(f"\n开始处理 {data_name}...")

        # 这里的参数，是在生成输入特征的时候，计算位移的参数
        Max_Atom_num = 10
        d_step_xy = 0.5
        z_min = 2
        z_max = 5   
        z_step = 0.1
        
        # 初始化数据
        save_path, read_path, stack_list = inital_data(project_dir, data_name, Max_Atom_num, d_step_xy, z_min, z_max, z_step)
        
        # 主函数处理
        main(stack_list, Max_Atom_num, save_path, d_step_xy)
        print('已保存：', save_path)
