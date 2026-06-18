'''
# 旨在分析每个结构可能的双层堆叠方式
# 1.read_structure: 读取结构文件，采用pymatgen的Structure.from_file(save_result_path)方法
# 2.cell_types: 分析二维材料晶胞类型：square(正方形),rectangle(矩形),hexagon(六边形),parallelogram(平行四边形),other(其他)
# 3.cal_symmetry: symmetry_f, symmetry_c 对称性矩阵
# 4.flip_equivalent(structure): AABB, AAAB, BBAB 计算三种堆叠方式是否等价
# 5.rotation_equivalent： symm_ops_angle 计算旋转对称角度
# 6.possible_combination(structure): 计算所有可能的堆叠方式 flip是一个二维数组，每一行代表一种堆叠方式
# 7.generate_rotation(angle=180, axis=[1, 0, 0]): 生成旋转矩阵
# 8.nopossible_polarization(structure, flip): 计算不可能的极化堆叠结构
# 9.possible_polarization(structure, flip): 计算可能的极化堆叠结构
'''
import math
import os
import numpy as np
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.inputs import Poscar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


# --------------------------1.读取结构文件---------------------------------
def read_structure(path):
    '''
    读取结构文件
    :param path: 结构文件路径
    :return: 结构文件
    '''
    structure = Structure.from_file(path)
    return structure


# --------------------------2.分析二维材料晶胞类型--------------------------
def cell_types(structure):
    '''
    分析晶胞类型
    :param structure: 结构文件
    :return: 晶胞类型(二维材料晶胞类型):square(正方形),rectangle(矩形),hexagon(六边形),parallelogram(平行四边形),other(其他)
    C轴垂直于二维材料平面，A轴与二维材料平面平行
    '''
    lattice = structure.lattice
    a = lattice.a
    b = lattice.b
    gamma = lattice.gamma

    # 矩形或正方形
    if abs(gamma - 90) <= 1:
        # 正方形
        if abs(a - b) <= 0.01:
            cell_type = 'square'
            # print('晶胞类型：', cell_type)
            return cell_type
        # 矩形
        else:
            cell_type = 'rectangle'
            # print('晶胞类型：', cell_type)
            return cell_type
    # 六边形（用近似不用等号）
    elif (abs(gamma - 120) <= 1 or abs(gamma - 60) <= 1) and (abs(a - b) <= 0.01):
        cell_type = 'hexagon'
        # print('晶胞类型：', cell_type)
        return cell_type
    # 其他平行四边型(分翻转能重合的和不能重合的)
    # abs(2*np.cos(alpha)*b)/a为整数
    elif abs(2 * np.cos(gamma) * b / a - round(2 * np.cos(gamma) * b / a)) < 0.01:
        cell_type = 'parallelogram'
        # print('晶胞类型：', cell_type)
        return cell_type
    # abs(2*np.cos(alpha)*b)/a不为整数
    else:
        cell_type = 'other'
        # print('晶胞类型：', cell_type)
        return cell_type


# --------------------------3.计算对称矩阵---------------------------------
def cal_symmetry(filename):
    poscar = Poscar.from_file(filename)
    structure = poscar.structure
    # symmetry_f获得相对于晶胞坐标系的对称操作
    symmetry_f = SpacegroupAnalyzer(structure,symprec=0.1,angle_tolerance=5.0).get_symmetry_operations() #symprec是对称性分析的精度，angle_tolerance是角度容差
    # symmetry_c获得相对于绝对坐标系的对称操作
    symmetry_c = SpacegroupAnalyzer(structure,symprec=0.1,angle_tolerance=5.0).get_symmetry_operations(cartesian=True)
    print('对称操作：', symmetry_c)
    return symmetry_f, symmetry_c


# --------------------------4.翻转后是否等价---------------------------------
# 翻转后是否等价
def flip_equivalent(structure):
    '''
    翻转后是否等价
    :param structure: 结构文件
    :return: 翻转后是否等价 True/False (True:等价，False:不等价)
    判断：AA和BB是否等价，AA和AB是否等价，BB和AB是否等价，一共就三种情况
    等价判断的原理：翻转后的结构是否等价
    '''
    threshold = 1e-2
    # 获取结构的对称性操作，相对于绝对对称性操作
    symm_ops = SpacegroupAnalyzer(structure).get_symmetry_operations(cartesian=True)
    # 判断翻转后是否等价
    # 获得对称操作矩阵（除去平移）
    symm_ops_matrix = []
    for symm_op in symm_ops:
        symm_ops_matrix.append(symm_op.rotation_matrix)
    # AA==BB
    AABB = False
    AAAB11 = False
    AAAB12 = False
    AAAB21 = False
    AAAB22 = False
    AAAB = False

    for symm_op1 in symm_ops_matrix:
        # AA==BB
        # 判断依据：PPT第八页
        if abs(symm_op1[2][2] + 1) <= threshold:
            if (abs(symm_op1[0][0] - symm_op1[1][1]) <= threshold and abs(
                    symm_op1[0][1] + symm_op1[1][0]) <= threshold) or (
                    abs(symm_op1[0][0] + symm_op1[1][1]) <= threshold and abs(
                symm_op1[0][1] - symm_op1[1][0]) <= threshold):
                if abs(symm_op1[0][0] ** 2 + symm_op1[0][1] ** 2 - 1) <= threshold and abs(
                        symm_op1[1][0] ** 2 + symm_op1[1][1] ** 2 - 1) <= threshold:
                    if abs(symm_op1[0][2]) <= threshold and abs(symm_op1[1][2]) <= threshold and abs(
                            symm_op1[2][0]) <= threshold and abs(symm_op1[2][1]) <= threshold:

                        AABB = True

        # AA==AB or BB==AB
        if abs(symm_op1[0][2]) <= threshold and abs(symm_op1[1][2]) <= threshold and abs(
                symm_op1[2][0]) <= threshold and abs(
                symm_op1[2][1]) <= threshold:

            if abs(symm_op1[2][2] + 1) <= threshold:

                if abs(symm_op1[0][0] - symm_op1[1][1]) <= threshold and abs(
                        symm_op1[0][1] + symm_op1[1][0]) <= threshold:
                    if abs(symm_op1[0][0] ** 2 + symm_op1[0][1] ** 2 - 1) <= threshold:
                        AAAB11 = True

                if abs(symm_op1[0][0] + symm_op1[1][1]) <= threshold and abs(
                        symm_op1[0][1] - symm_op1[1][0]) <= threshold:
                    if abs(symm_op1[0][0] ** 2 + symm_op1[0][1] ** 2 - 1) <= threshold:
                        AAAB21 = True

            if abs(symm_op1[2][2] - 1) <= threshold:
                if abs(symm_op1[0][0] + symm_op1[1][1]) <= threshold and abs(
                        symm_op1[0][1] - symm_op1[1][0]) <= threshold:
                    if abs(symm_op1[0][0] ** 2 + symm_op1[0][1] ** 2 - 1) <= threshold:
                        AAAB12 = True

                if abs(symm_op1[0][0] - symm_op1[1][1]) <= threshold and abs(
                        symm_op1[0][1] + symm_op1[1][0]) <= threshold:
                    if abs(symm_op1[0][0] ** 2 + symm_op1[0][1] ** 2 - 1) <= threshold:
                        AAAB22 = True

        # AA==BA or BB==BA
        if (AAAB11 == True and AAAB12 == True) or (AAAB21 == True and AAAB22 == True):
            AAAB = True

    BBAB = AAAB
    return AABB, AAAB, BBAB


# --------------------------5.旋转后是否等价---------------------------------
# 旋转后是否等价
def rotation_equivalent(structure):
    '''
    旋转后是否等价
    :param structure: 结构文件
    :return: 旋转后是否
    '''
    threshold = 1e-2
    # 获取结构的对称性操作，相对于绝对对称性操作
    symm_ops = SpacegroupAnalyzer(structure).get_symmetry_operations(cartesian=True)
    # 判断旋转后是否等价
    # 获得对称角度
    symm_ops_angle = []
    symm_ops_matrix = []
    for symm_op in symm_ops:
        symm_ops_matrix.append(symm_op.rotation_matrix)
    for symm_op1 in symm_ops_matrix:
        # sym_op1矩阵保留4位小数
        symm_op1 = np.around(symm_op1, decimals=4)
        if abs(symm_op1[2][2] - 1) <= threshold and abs(symm_op1[0][2]) <= threshold and abs(
                symm_op1[1][2]) <= threshold and abs(
                symm_op1[2][0]) <= threshold and abs(symm_op1[2][1]) <= threshold:
            if abs(symm_op1[0][0] - symm_op1[1][1]) <= threshold and abs(symm_op1[0][1] + symm_op1[1][0]) <= threshold:
                if abs(symm_op1[0][0] ** 2 + symm_op1[0][1] ** 2 - 1) <= threshold and abs(
                        symm_op1[1][0] ** 2 + symm_op1[1][1] ** 2 - 1) <= threshold:
                    # 求cosa=symm_op1[0][0]，sina=symm_op1[1][0],求a
                    # math.acos的范围是[0,pi],math.asin的范围是[-pi/2,pi/2]
                    if symm_op1[0][0] >= 0 and symm_op1[1][0] >= 0:
                        # 第一象限(0,90)
                        symm_ops_angle.append(math.acos(symm_op1[0][0]))
                    elif symm_op1[0][0] <= 0 and symm_op1[1][0] >= 0:
                        # 第二象限(90,180)
                        symm_ops_angle.append(math.acos(symm_op1[0][0]))
                    elif symm_op1[0][0] <= 0 and symm_op1[1][0] <= 0:
                        # 第三象限(180,270),因此角度为2pi-角度
                        symm_ops_angle.append(2 * math.pi - math.acos(symm_op1[0][0]))
                    elif symm_op1[0][0] >= 0 and symm_op1[1][0] <= 0:
                        # 第四象限(270,360),因此角度为2pi-角度
                        symm_ops_angle.append(2 * math.pi - math.acos(symm_op1[0][0]))
    # 转为角度
    symm_ops_angle = [round(i * 180 / math.pi) for i in symm_ops_angle]
    return symm_ops_angle


# --------------------------6.可能的组合方式---------------------------------
# ---------------------------------------------------------------------------------------------------------------------#
# -----------------------------------------------------可能的组合方式-----------------------------------------------------#
# ---------------------------------------------------------------------------------------------------------------------#
def possible_combination(structure):
    '''
    可能的组合方式
    :param structure: 结构文件
    :return: 可能的组合方式
    '''
    # 获取结构文件的晶胞类型
    cell_type = cell_types(structure)
    possible_combinations = [0, ]
    # 获取旋转对称角
    symm_ops_angle = rotation_equivalent(structure)
    # 可能的晶胞类型是：square(正方形),rectangle(矩形),hexagon(六边形),parallelogram(平行四边形),other(其他)

    # 从晶胞类型判断可能的旋转方式
    # 如果是 其他类型 或者 矩形类型 或者 平行四边形 类型，只有一种可能的组合方式
    if cell_type == 'other' or cell_type == 'rectangle' or cell_type == 'parallelogram':
        cell_type_angle = 180
        # 如果存在180度的旋转对称性操作，则只有一种可能的组合方式
        if cell_type_angle in symm_ops_angle:
            possible_combinations = [0, ]
        else:
            possible_combinations = [0, 180]

    # 如果是 正方形 类型
    if cell_type == 'square':
        # 0 90 180 270
        cell_type_angle = 90
        # 如果存在90度的旋转对称性操作，则只有一种可能的组合方式
        if cell_type_angle in symm_ops_angle:
            possible_combinations = [0, ]
        elif cell_type_angle * 2 in symm_ops_angle:
            possible_combinations = [0, 90]
        else:
            possible_combinations = [0, 90, 180, 270]

    if cell_type == 'hexagon':
        # 0 60 120 180 240 300
        cell_type_angle = 60
        # 如果存在60度的旋转对称性操作，则只有一种可能的组合方式
        if cell_type_angle in symm_ops_angle:
            possible_combinations = [0, ]
        elif cell_type_angle * 2 in symm_ops_angle:
            possible_combinations = [0, 180]
        elif cell_type_angle * 3 in symm_ops_angle:
            possible_combinations = [0, 60, 120]
        else:
            possible_combinations = [0, 60, 120, 180, 240, 300]

    # 获取翻转的等价情况
    AABB, AAAB, BBAB = flip_equivalent(structure)
    # 第一个是AA,第二个是AB,第三个是BB
    flip = [[], [], []]
    # 如果全为真，只有一种堆叠方式
    if AABB and AAAB and BBAB:
        flip[0].extend(possible_combinations)
    # 如果AABB为真，AAAB和BBAB为假
    elif AABB and not AAAB and not BBAB:
        flip[0].extend(possible_combinations)
        flip[1].extend(possible_combinations)
    # 如果AABB为假，AAAB和BBAB一定为假
    elif not AABB and not AAAB and not BBAB:
        flip[0].extend(possible_combinations)
        flip[1].extend(possible_combinations)
        flip[2].extend(possible_combinations)
    return flip


# --------------------------7.生成旋转矩阵---------------------------------
# ---------------------------------------------------------------------------------------------------------------------#
# -----------------------------------------------------生成旋转矩阵-------------------------------------------------------#
# ---------------------------------------------------------------------------------------------------------------------#
def generate_rotation(angle=180, axis=[1, 0, 0]):
    # 提示：axis为旋转轴，angle为旋转角度
    # 旋转矩阵
    rotation = np.zeros((3, 3))
    # 旋转角度
    angle = angle * math.pi / 180
    # 旋转轴
    axis = np.array(axis)
    # 旋转矩阵
    rotation[0][0] = math.cos(angle) + (1 - math.cos(angle)) * axis[0] ** 2
    rotation[0][1] = (1 - math.cos(angle)) * axis[0] * axis[1] - math.sin(angle) * axis[2]
    rotation[0][2] = (1 - math.cos(angle)) * axis[0] * axis[2] + math.sin(angle) * axis[1]
    rotation[1][0] = (1 - math.cos(angle)) * axis[0] * axis[1] + math.sin(angle) * axis[2]
    rotation[1][1] = math.cos(angle) + (1 - math.cos(angle)) * axis[1] ** 2
    rotation[1][2] = (1 - math.cos(angle)) * axis[1] * axis[2] - math.sin(angle) * axis[0]
    rotation[2][0] = (1 - math.cos(angle)) * axis[0] * axis[2] - math.sin(angle) * axis[1]
    rotation[2][1] = (1 - math.cos(angle)) * axis[1] * axis[2] + math.sin(angle) * axis[0]
    rotation[2][2] = math.cos(angle) + (1 - math.cos(angle)) * axis[2] ** 2
    # 矩阵元保留小数点后4位
    rotation = np.around(rotation, decimals=4)
    return rotation


# --------------------------8.判断堆叠结构是不可能存在极化的结构-----------------
# ---------------------------------------------------------------------------------------------------------------------#
# --------------------------------------------判断堆叠结构是否可能存在极化---------------------------------------------------#
# ---------------------------------------------------------------------------------------------------------------------#
def nopossible_polarization(structure, flip):
    # symmetry_c获得相对于绝对坐标系的对称操作
    symmetry_c = SpacegroupAnalyzer(structure).get_symmetry_operations(cartesian=True)
    # 保留小数点后4位，四舍五入
    nopolar = [[], [], []]
    for i in range(len(flip)):
        for j in range(len(flip[i])):
            # 翻转后的结构
            # i=0 AA i=1 AB i=2 BB
            if i == 0 or i == 2:
                # 旋转flip[i][j]度
                rot_mat = -generate_rotation(angle=flip[i][j], axis=[0, 0, 1])
                # 判断上面矩阵是否在对称操作中,只要矩阵元小数点后4位相等就认为是相等的
                for symm_op in symmetry_c:
                    if np.allclose(symm_op.rotation_matrix, rot_mat):
                        nopolar[i].append(flip[i][j])
            elif i == 1:
                mx = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
                rot_mat = generate_rotation(angle=flip[i][j], axis=[0, 0, 1])
                rot_mat = np.dot(mx, rot_mat)
                # 判断上面矩阵是否在对称操作中
                for symm_op in symmetry_c:
                    if np.allclose(symm_op.rotation_matrix, rot_mat):
                        nopolar[i].append(flip[i][j])
    return nopolar


# --------------------------9.判断堆叠结构是可能存在极化的结构-------------------
def possible_polarization(flip, nopolar):
    possible = [[], [], []]
    for i in range(len(flip)):
        for j in range(len(flip[i])):
            if flip[i][j] not in nopolar[i]:
                possible[i].append(flip[i][j])
    return possible


# -------------------------------------------------------------------------

if __name__ == "__main__":
    path = 'data/filter_material/'
    filter_dir = 'filter_material/'
    # 进入到filter目录下
    os.chdir(path + filter_dir)

    # 获取当前目录下的所有文件夹并进入到文件夹中
    for dir in os.listdir():
        os.chdir(path + filter_dir + dir)
        file = "POSCAR"
        structure = read_structure(file)
        #可能的堆叠方式
        flip = possible_combination(structure)

        #不可能的极化堆叠结构
        nopolar = nopossible_polarization(structure, flip)
        #可能的极化堆叠结构
        possible = possible_polarization(flip, nopolar)
        print('-----------------------------')
        print('可能的堆叠方式:', flip)
        print('nopolar:', nopolar)
        print('possible polar', possible)
        print('-----------------------------')
        os.chdir(path + filter_dir)
