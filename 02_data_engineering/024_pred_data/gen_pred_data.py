import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE' #解决重复库问题
import numpy as np
import pandas as pd
#获得原子属性
from pymatgen.core.periodic_table import Element
import networkx as nx
from tqdm import tqdm
import torch
from torch_geometric.data import Data
import multiprocessing
from functools import partial
from typing import List, Tuple, Optional
from functools import lru_cache
import random
from collections import defaultdict
import gc
import glob
import os.path
"""
输入：
    data.csv
    zero_energy.csv
输出：
    data_train.pt or  merge_train.pt
    data_test.pt  or  merge_test.pt
"""



# 计算距离
def distance(X_UP: float, X_DOWN: float,
             Y_UP: float, Y_DOWN: float,
             Z_UP: float, Z_DOWN: float, 
             lattice: np.ndarray
             ) -> np.ndarray:
    
    """
    已验证
    Arg:
        X_UP: float, 上层原子x坐标
        X_DOWN: float, 下层原子x坐标
        Y_UP: float, 上层原子y坐标
        Y_DOWN: float, 下层原子y坐标
        Z_UP: float, 上层原子z坐标
        Z_DOWN: float, 下层原子z坐标
        lattice: np.ndarray, 晶格
    Return:
        r_ij_list: np.ndarray(25*4), 25个偏移量和距离，diff_x,diff_y,diff_z,r_ij
    TIP:
        这里接受的是一对，坐标x,y,z都是浮点数
    """
    # 位矢（绝对坐标）
    vec_diff = np.array([X_UP - X_DOWN, Y_UP - Y_DOWN, Z_UP - Z_DOWN]) 
    # 逆晶格
    inv_lattice = np.linalg.inv(lattice)
    # 位矢（相对坐标）
    vec_diff_d = vec_diff @ inv_lattice
    # 将位矢（相对坐标）归化到[-0.5,0.5]，shape:Nx3
    vec_diff_d -= np.floor(vec_diff_d + 0.5)
    # 考虑近邻晶格，扩充偏移量
    # offsets_i, offsets_j: 都是25*25
    offsets_i, offsets_j = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3)) 
    # ravel: 将多维数组转换为一维数组(25x3)
    offsets = np.stack([offsets_i.ravel(), offsets_j.ravel(), np.zeros(25)], axis=1)
    # 应用偏移量
    vec_diff_d_list = vec_diff_d + offsets
    vec_diff_c_list = vec_diff_d_list @ lattice.T
    # 计算距离
    r_ij_list = np.linalg.norm(vec_diff_c_list, axis=1)  
    # 合并向量和距离，并排序
    vec_r = np.hstack((vec_diff_c_list, r_ij_list.reshape(-1, 1))) # 这是一个25*4的矩阵
    vec_r_sort = vec_r[np.argsort(vec_r[:, -1])]

    return vec_r_sort


# 生成有效pair
def filtered_atom_pair_matrix(layer_up: np.ndarray, layer_down: np.ndarray, lattice: np.ndarray, radius: np.ndarray, tol: float = 2) -> Tuple[Optional[np.ndarray], Optional[List[str]]]:
    """
    已验证
    Arg:
        layer_up: np.ndarray, 上层原子坐标
        layer_down: np.ndarray, 下层原子坐标
        lattice: np.ndarray, 晶格
        radius: np.ndarray, 原子半径
        tol: float, 距离阈值
    Return:
        np.ndarray: 所有满足条件的pair(这里的满足条件是：z_ratio<tol;)
    """
    pair_matrix_list = []
    num_down = layer_down.shape[0]
    num_up = layer_up.shape[0]
    # 计算所有可能的半径和(NxN)
    rad_sum = radius[:, np.newaxis] + radius[np.newaxis, :]  

    # 遍历所有下层原子
    for i in range(num_down):
        for j in range(num_up):
            # 输出的是一对原子的25个距离，即不同晶胞之间也考虑了
            vec_r_sort_ij = distance(
            layer_up[j, 0], layer_down[i, 0],
            layer_up[j, 1], layer_down[i, 1],
            layer_up[j, 2], layer_down[i, 2],
            lattice
            )
            # 确保每一原子对都有至少一对pair
            custom_tol = tol

            while True:
                mask_ij = vec_r_sort_ij[:, 3] <= custom_tol * rad_sum[i, j]
                #如果mask_ij中有一个为True，则跳出循环
                if mask_ij.any():
                    break
                #如果mask_ij中没有一个为True，则增加tol,直到tol>1.5
                else:
                    if custom_tol < 4:
                        custom_tol += 0.2
                    else:
                        break

            filtered_ij = vec_r_sort_ij[mask_ij]
            # 按距离排序
            sorted_indices_ij = np.argsort(filtered_ij[:, 3]) #排序后的索引
            sorted_filtered_ij = filtered_ij[sorted_indices_ij] #排序后的pair
            
            # 创建pair表，full:生成一个全为i的数组，大小为sorted_filtered_ij.shape[0]。
            pairs_ij = np.hstack((
                np.full((sorted_filtered_ij.shape[0], 1), i), #下层原子index
                np.full((sorted_filtered_ij.shape[0], 1), j), #上层原子index
                sorted_filtered_ij[:, :3], #x,y,z偏移量
                sorted_filtered_ij[:, 3].reshape(-1, 1) #距离
            ))
            pair_matrix_list.append(pairs_ij)
            
    
    #垂直堆叠(每行一个键)
    filtered_pair_matrix = np.vstack(pair_matrix_list) 
    
    #如果pair_matrix为空，则返回空
    if len(filtered_pair_matrix)==0:
        return None, None
    else:
        pair_matrix_name = ['atom_down_index', 'atom_up_index', 'vec_ij_x', 'vec_ij_y', 'vec_ij_z', 'd_ij']
        return filtered_pair_matrix, pair_matrix_name

#优化后的原子属性特征函数
@lru_cache()  # 设置合理的缓存大小
def atom_feature(atom_name: str, up_or_down: str) -> tuple[list, list]:
    """
    已验证，输入原子的名称，输出原子的特征值和特征名称
    Arg:
        atom_name: str, 原子名称
        up_or_down: str, 标识原子的层级
    Return:
        tuple: 原子特征值和特征名称
    """
    element = Element(atom_name)
    
    # 获取各项原子属性
    ## 如果原子名称为'La'，则使用默认值2.5，否则使用元素的已计算原子半径
    if atom_name=='La':
        atomic_radius = 2.5
    elif atom_name=='Ce':
        atomic_radius = 2.48
    elif atom_name=='Ho':
        atomic_radius = 1.75  # Ho的原子半径
    else:
        atomic_radius = element.atomic_radius_calculated
    # 原子序数
    atomic_number = element.Z
    # 范德华半径
    vdw_radius = element.van_der_waals_radius 
    # 电负性
    electronegativity = element.X
    # 电离能
    ionization_energy = element.ionization_energy 
    # 电子亲和能
    electron_affinity = element.electron_affinity
    # 电子结构
    electron_structure = element.electronic_structure
    # 提取最外层电子数
    num_dot = electron_structure.count('.')
    if atom_name == 'H':
        valence_electrons = 1
    elif num_dot == 1:
        try:
            valence_electrons = int(electron_structure.split('.')[-1][-1])
        except:
            valence_electrons = 0
    elif num_dot >= 2:
        try:
            valence_electrons = int(electron_structure.split('.')[-2][-1]) + int(electron_structure.split('.')[-1][-1])
        except: 
            valence_electrons = 0
    else:
        try:
            valence_electrons = int(electron_structure[-1])
        except:
            valence_electrons = 0
    
    atom_features = [
        atomic_number,
        atomic_radius,
        vdw_radius,
        electronegativity,
        ionization_energy,
        electron_affinity,
        valence_electrons
    ]
    
    feature_name = [
        f'atomic_number_{up_or_down}',
        f'atomic_radius_{up_or_down}',
        f'vdw_radius_{up_or_down}',
        f'electronegativity_{up_or_down}',
        f'ionization_energy_{up_or_down}',
        f'electron_affinity_{up_or_down}',
        f'valence_electrons_{up_or_down}'
    ]
    
    return atom_features, feature_name

"""
#测试原子属性特征函数
atom_name = ['H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P','S','Cl','Ar','K','Ca','Sc','Ti','V',
             'Cr','Mn','Fe','Co','Ni','Cu','Zn','Ga','Ge','As','Se','Br','Kr','Rb','Sr','Y','Zr','Nb','Mo','Tc','Ru',
             'Rh','Pd','Ag','Cd','In','Sn','Sb','Te','I','Xe','Cs','Ba','La','Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb',
             'Dy','Ho','Er','Tm','Yb','Lu','Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg','Tl','Pb','Bi','Po']
for i in atom_name:
    print(f'atom_name:{i},valence_electrons:{atom_feature(i)[-1]}')
exit()
"""
#原子相互作用特征函数
def atom_interaction(atom_down_name: str, atom_up_name: str) -> Tuple[List[float], List[str]]:
    """
    已验证，输入原子的名称，输出相互作用特征值和特征名称
    Arg:
        atom_down_name: str, 下层原子名称
        atom_up_name: str, 上层原子名称
    Return:
        tuple: 相互作用特征值和特征名称（与距离无关）
    """
    # 获取下层和上层原子的特征
    down_features, down_feature_names = atom_feature(atom_down_name, 'down')
    up_features, up_feature_names = atom_feature(atom_up_name, 'up')
    
    # 预先提取所需特征
    atomic_number_down, atomic_radius_down, vdw_radius_down, electronegativity_down, ionization_energy_down, electron_affinity_down, valence_electrons_down = down_features
    atomic_number_up, atomic_radius_up, vdw_radius_up, electronegativity_up, ionization_energy_up, electron_affinity_up, valence_electrons_up = up_features
    
    # 计算相互作用特征
    atomic_radius_sum = atomic_radius_up + atomic_radius_down
    vdw_radius_sum = vdw_radius_up + vdw_radius_down
    electronegativity_diff_abs = abs(electronegativity_up - electronegativity_down)
    ionization_energy_diff_abs = abs(ionization_energy_up - electron_affinity_down)
    electron_affinity_diff_abs = abs(electron_affinity_up - ionization_energy_down)
    valence_electrons_sum = valence_electrons_up + valence_electrons_down
    valence_electrons_diff_abs = abs(valence_electrons_down - valence_electrons_up)
    
    # 组合所有特征
    atom_interaction_features = [
        atomic_radius_sum,
        vdw_radius_sum,
        electronegativity_diff_abs,
        ionization_energy_diff_abs,
        electron_affinity_diff_abs,
        valence_electrons_sum,
        valence_electrons_diff_abs
    ]
    
    feature_name = [
        'atomic_radius_sum',
        'vdw_radius_sum',
        'electronegativity_diff_abs',
        'ionization_energy_diff_abs',
        'electron_affinity_diff_abs',
        'valence_electrons_sum',
        'valence_electrons_diff_abs'
    ]
    
    return atom_interaction_features, feature_name

# 最关键的函数：基于pair生成有效特征
def create_feature(atoms_name: list, filtered_pair_matrix: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    已验证
    Arg:
        atoms_name: list, 所有原子名称
        distance_matrix: np.ndarray, 所有满足条件的pair信息
    Return:
        Tuple[np.ndarray, List[str]]: 特征矩阵和特征名称
    """

    # 提前提取所有下层和上层原子的名称
    atom_down_indices = filtered_pair_matrix[:, 0].astype(int)
    atom_up_indices = filtered_pair_matrix[:, 1].astype(int)
    atom_down_names = [atoms_name[i] for i in atom_down_indices]
    atom_up_names = [atoms_name[i] for i in atom_up_indices]

    # 预计算原子特征
    down_features = [atom_feature(name, 'down')[0] for name in atom_down_names]
    up_features = [atom_feature(name, 'up')[0] for name in atom_up_names]

    # 检查并转换为二维数组
    down_features = np.array(down_features)
    up_features = np.array(up_features)
    interaction_features = [atom_interaction(d, u)[0] for d, u in zip(atom_down_names, atom_up_names)]
    interaction_features = np.array(interaction_features)

    # 确保所有特征都是二维的
    if down_features.ndim == 1:
        down_features = down_features.reshape(-1, 1)
    if up_features.ndim == 1:
        up_features = up_features.reshape(-1, 1)
    if interaction_features.ndim == 1: 
        interaction_features = interaction_features.reshape(-1, 1)
    # 提取距离相关参数
    #vec_ij: x,y,z偏移量
    vec_ij = filtered_pair_matrix[:, 2:5]
    #d_ij: 距离
    d_ij = filtered_pair_matrix[:, 5]
    #z_ij: 下层原子z坐标
    z_ij = vec_ij[:, 2]
    #rho_ij: x,y偏移量
    rho_ij = np.linalg.norm(vec_ij[:, :2], axis=1)
    #距离和范德华半径的关系 
    r_vdw_ij=interaction_features[:, 1] #vdw_radius_sum
    
    #===============================================特征1类（各向同性）===============================================
    #2个特征
    #vstack:垂直堆叠,即在列方向上堆叠
    r_powers = np.vstack([1/d_ij**2,1/d_ij**4,1/d_ij**6,1/d_ij**8,1/d_ij**10,1/d_ij**12]).T
    z_powers = np.vstack([1/z_ij**2,1/z_ij**4,1/z_ij**6,1/z_ij**8,1/z_ij**10,1/z_ij**12]).T
    #===============================================特征2类（各向异性）===============================================
    #2个特征
    #xy方向：随着平面距离增大，ae_2减小
    ae_1 = np.exp(-rho_ij*z_ij)
    #竞争：平面增大而增大，距离增大而减小
    ae_2 = rho_ij * np.exp(-(d_ij - z_ij)/z_ij)
    #ae_features = np.stack([ae_1, ae_2], axis=1)
    #===============================================特征3类(考虑vdw半径)===============================================
    #2个特征
    #全方向：随距离增大而增大
    r_vdw_ij_powers = r_vdw_ij/d_ij
    #z方向：随距离增大而减小
    z_vdw_ij_powers = r_vdw_ij/z_ij
    
    # 组合所有特征（hstack:水平堆叠）
    feature_matrix = np.hstack([
        down_features,
        up_features,
        interaction_features,
        r_powers,
        z_powers,
        #确保所有数组都是二维的
        d_ij.reshape(-1, 1), 
        z_ij.reshape(-1, 1),
        rho_ij.reshape(-1, 1),
        z_vdw_ij_powers.reshape(-1, 1),
        r_vdw_ij_powers.reshape(-1, 1),
        #之前的训练和测试中，总特征数是38，现在总特征数是40，为了保持一致性，注释掉
        #ae_1.reshape(-1, 1),
        #ae_2.reshape(-1, 1)
    ]).tolist()
    # 生成特征名称
    feature_name = (
        atom_feature(atom_down_names[0], 'down')[1] +
        atom_feature(atom_up_names[0], 'up')[1] +
        atom_interaction(atom_down_names[0], atom_up_names[0])[1] +
        [
            'r_powers_2',
            'r_powers_4',
            'r_powers_6',
            'r_powers_8',
            'r_powers_10',
            'r_powers_12',
            'z_powers_2','z_powers_4','z_powers_6','z_powers_8','z_powers_10','z_powers_12',
            'd_ij',
            'z_ij',
            'rho_ij',
            'z_vdw_ij_powers',
            'r_vdw_ij_powers',
            #之前的训练和测试中，总特征数是38，现在总特征数是40，为了保持一致性，注释掉
            #'ae_1',
            #'ae_2'
        ]
    )
    #检查：如果有inf，则报错。且说明是哪个以及第几行，及其其他特征
    feature_matrix = np.array(feature_matrix)
    if np.isinf(feature_matrix).any():
        print(f'发现inf值')
        for i, row in enumerate(feature_matrix):
            if np.isinf(row).any():
                print(f'第{i}行有inf值')
                print(f'其他特征：{row}')
                print(f'特征名称：{feature_name[i]}')
        exit()
    return feature_matrix, feature_name

#创建边索引和边特征
def create_edge(atoms_name: list, filtered_pair_matrix: np.ndarray):
    """
    已验证
        边索引，这里非常不一样!!
        边索引要看的是原子对，通过pair_matrix_name来确定一共几个节点（原子对），然后根据pair_matrix_name来确定边索引
        什么原子对之间存在边：如果共用一个原子，则存在边
    """
    # 初始化字典，分别存储具有相同下层或上层原子的pair索引
    index_dict = []
    edge_features = []
    #通过长度来确定有几个节点（行数）
    num_nodes = len(filtered_pair_matrix)
    for i in range(num_nodes):
        for j in range(i+1,num_nodes):
            #检查不同行之间的索引是否共用一个原子（即下层原子相同或上层原子相同）
            if filtered_pair_matrix[i][0] == filtered_pair_matrix[j][0] or filtered_pair_matrix[i][1] == filtered_pair_matrix[j][1]:
                index_dict.append([i,j])
                if filtered_pair_matrix[i][0] == filtered_pair_matrix[j][0]:
                    #下层原子相同，获取该原子的电负性，范德华半径...
                    edge_features_down, _ = atom_feature(atoms_name[int(filtered_pair_matrix[i][0])], 'down') 
                    #d_ij = filtered_pair_matrix[i][5] 
                    edge_features.append(edge_features_down)
                    #print(f'edge_features_down shape:{np.array(edge_features_down).shape}')
                    
                elif filtered_pair_matrix[i][1] == filtered_pair_matrix[j][1]:
                    #上层原子相同，获取该原子的电负性，范德华半径
                    edge_features_up, _ = atom_feature(atoms_name[int(filtered_pair_matrix[i][1])], 'up')
                    #d_ij = filtered_pair_matrix[i][5]
                    edge_features.append(edge_features_up)
                    #print(f'edge_features_up shape:{np.array(edge_features_up).shape}')

                
    # 将index_dict转换为numpy数组生成边索引
    edge_index = np.array(index_dict, dtype=np.int32)
    #将edge_features转换为numpy数组
    edge_features = np.array(edge_features)
    #创建边特征：距离，对应原子的电负性，对应原子的范德华半径，
    return edge_index, edge_features

#创建图
def create_graph(feature_matrix_list, feature_name, edge_index, edge_features, target, info,dx,dy,dz) -> nx.Graph:
    """
    已验证
    Arg:
        feature_matrix: np.ndarray, 特征矩阵
        feature_name: np.ndarray, 特征名称
        edge_index: np.ndarray, 边索引
        edge_features: np.ndarray, 边特征
        target: float, 目标值
        info: str, 信息
        dx: float, dy: float, dz: float, 偏移量
    """
    # 初始化图
    graph = nx.Graph()
    # 添加节点及其特征
    #如果feature_matrix是二维数组，则直接添加特征
    nodes = [(i, {'features': features, 'feature_name': feature_name}) for i, features in enumerate(feature_matrix_list)]
    graph.add_nodes_from(nodes)

    # 添加边
    edges = [(edge[0], edge[1]) for edge in edge_index]
    graph.add_edges_from(edges)
    # 添加边特征
    for i, edge in enumerate(edge_index):
        graph.edges[edge[0], edge[1]]['features'] = edge_features[i]
    # 给图添加目标值作为属性
    graph.graph['target'] = target
    graph.graph['info'] = info
    graph.graph['dx'] = dx
    graph.graph['dy'] = dy
    graph.graph['dz'] = dz
    # 添加特征名称作为图的全局属性
    graph.graph['feature_names'] = feature_name
    return graph


#处理一行数据
def process_row(row: pd.Series):
    """
    已验证
    Arg:
        row: pd.Series, 一行数据
    Return:
        graph: 图数据
    """
    material_name = row['material_name']
    stack_type = row['stack_type']
    dx, dy = np.round([row['dx'], row['dy']], 3)
    dz = np.round(row['dz'], 3)
    info = f'{material_name}_{stack_type}'
    energy = row['Energy_DFT_per_area']
    # 获取晶格信息并转换为 float64
    lattice_cols = [
        'lattice_0_0', 'lattice_0_1', 'lattice_0_2',
        'lattice_1_0', 'lattice_1_1', 'lattice_1_2',
        'lattice_2_0', 'lattice_2_1', 'lattice_2_2'
    ]
    lattice = np.array(row[lattice_cols], dtype=np.float64).reshape(3, 3)
    # 获取原子信息
    atom_indices = []
    for j in range(10):
        val = row.get(f'ATOMS_{j}')
        if val is not None:
            # 只在val不是None时再判断isna
            try:
                if not pd.isna(val):
                    atom_indices.append(j)
            except Exception:
                atom_indices.append(j)

    atom_name = [row[f'ATOMS_{j}'] for j in atom_indices]
    # 取下层和上层原子的坐标
    down_cols = [coord for j in atom_indices for coord in [f'X_DOWN_{j}', f'Y_DOWN_{j}', f'Z_DOWN_{j}']]
    up_cols = [coord for j in atom_indices for coord in [f'X_UP_{j}', f'Y_UP_{j}', f'Z_UP_{j}']]

    atom_down_coord = np.array(row[down_cols], dtype=np.float64).reshape(-1, 3)
    atom_up_coord = np.array(row[up_cols], dtype=np.float64).reshape(-1, 3) 
    
    # 获取原子半径
    radius = np.array(row[[f'VDW_R_{j}' for j in atom_indices]], dtype=np.float64)
    
    # 生成距离矩阵
    filtered_pair_matrix, pair_matrix_name = filtered_atom_pair_matrix(
        atom_up_coord, atom_down_coord, lattice, radius, tol=1.2
    )
    
    if filtered_pair_matrix is None:
        return None  # 如果没有有效的 pair，返回 None
    
    # 创建特征矩阵
    feature_matrix_list , feature_name = create_feature(atom_name, filtered_pair_matrix)
    # 生成边索引
    edge_index, edge_features = create_edge(atom_name, filtered_pair_matrix)
    
    # 将edge_features列表转换为numpy数组
    edge_features = np.array(edge_features)
    edge_features = torch.tensor(edge_features, dtype=torch.float)
    
    # 生成图数据
    graph_data = create_graph(feature_matrix_list, feature_name, edge_index, edge_features, energy, info,dx,dy,dz)
    return graph_data

#将nx.Graph转换为PyTorch Geometric的Data对象
def nx_to_pyg_data(graph):
    """
    已验证
    Arg:
        graph: nx.Graph, 图数据
    Return:
        data: Data, PyTorch Geometric 的 Data 对象
    """
    # 从 NetworkX 图中提取节点特征矩阵和边索引
    node_features = []
    # 提取特征名称 - 新增：确保特征名称被保存
    feature_names = None
    
    #提取特征
    for node in graph.nodes(data=True):
        #node输出一般为：(0, {'features': array([1.0, 2.0]), 'other_attribute': value})
        try:
            node_features.append(node[1]['features'])
            # 只从第一个节点提取特征名称，假设所有节点的特征名称相同
            if feature_names is None and 'feature_name' in node[1]:
                feature_names = node[1]['feature_name']
        except:
            print(f'{node}没有特征')
            print(graph.nodes(data=True))
            print(graph.edges)
            print(graph.graph['info'])
            print(graph.graph['dx'])
            print(graph.graph['dy'])
            print(graph.graph['dz'])
            exit()
    
    # 如果节点属性中没有特征名称，尝试从图的全局属性中获取
    if feature_names is None and 'feature_names' in graph.graph:
        feature_names = graph.graph['feature_names']
    
    node_features = torch.tensor(node_features, dtype=torch.float)
    # 提取边索引
    edge_index = torch.tensor(list(graph.edges), dtype=torch.long).t().contiguous()
    #提取边特征
    edge_features = [graph.edges[edge[0], edge[1]]['features'] for edge in graph.edges]
    # 确保边特征是二维数组
    edge_features = np.array(edge_features)
    if edge_features.ndim == 1:
        edge_features = edge_features.reshape(-1, 1)
    edge_features = torch.tensor(edge_features, dtype=torch.float)
    #提取目标值
    target = graph.graph['target']
    #提取其他信息
    info = graph.graph['info']
    dx = graph.graph['dx']
    dy = graph.graph['dy']
    dz = graph.graph['dz']
    
    # 创建 PyG 的 Data 对象，包含特征名称
    data = Data(
        x=node_features, 
        edge_index=edge_index, 
        edge_attr=edge_features, 
        y=torch.tensor([target], dtype=torch.float),
        info=info,
        dx=dx,
        dy=dy,
        dz=dz,
        feature_name=feature_names  # 将特征名称添加到Data对象
    )
    return data


#生成图数据
def generate_graph_data(df,
                        df_0,
                        save_train_path: str,
                        save_test_path: str,
                        train_size: float=0.8,
                        data_source_path: Optional[str] = None) -> None:
    """
    读取数据:csv文件
    返回:
        图神经网络的输入数据
    """
    # 确保输出目录存在
    save_train_dir = os.path.dirname(save_train_path)
    save_test_dir = os.path.dirname(save_test_path)
    
    if save_train_dir and not os.path.exists(save_train_dir):
        os.makedirs(save_train_dir, exist_ok=True)
        print(f"创建输出目录: {save_train_dir}")
        
    if save_test_dir and not os.path.exists(save_test_dir):
        os.makedirs(save_test_dir, exist_ok=True)
        print(f"创建输出目录: {save_test_dir}")
    
    # 初始化存储所有图形的列表
    all_train_graphs = []
    all_test_graphs = []
    
    original_len = len(df)
    # 计算 Energy_DFT_per_area
    # 1. 创建参考能量和面积字典
    ref_dict = df_0.set_index('material')[['energy*2', 'area']].T.to_dict()
    
    # 2. 检查哪些材料缺少参考数据
    unique_materials = df['material_name'].unique()
    missing_materials = [mat for mat in unique_materials if mat not in ref_dict]
    if len(missing_materials) > 0:
        print("\n警告：以下材料在参考数据（zero_energy_results.csv）中未找到：")
        for mat in missing_materials:
            print(f"- {mat}")
        print(f"总计 {len(missing_materials)} 个材料缺少参考数据")
    
    # 3. 将字典转换为DataFrame以便进行向量化操作
    ref_df = pd.DataFrame.from_dict(ref_dict, orient='index')
    ref_df.index.name = 'material_name'
    ref_df = ref_df.reset_index()
    
    # 4. 使用merge进行连接，然后进行向量化计算
    df = df.merge(ref_df, on='material_name', how='left')
    df['Energy_DFT_per_area'] = (df['Energy_DFT'] - df['energy*2']) / df['area']
    
    # 5. 删除不需要的列
    df = df.drop(['energy*2', 'area'], axis=1)
    
    # 6. 转换能量单位为meV
    df['Energy_DFT_per_area'] = np.array(pd.to_numeric(df['Energy_DFT_per_area'], errors='coerce')) * 1000
    
    # 释放内存
    del df_0, ref_dict, ref_df
    gc.collect()
    
    # 删除特定元素
    rare_gas = ['He','Ne','Ar','Kr','Xe','F']
    radioactive_element = ['Po','At','Rn','Fr','Ra','Ac','Th','Pa','U','Np','Pu','Am','Cm','Bk','Cf','Es','Fm','Md','No','Lr']
    
    # 创建一个函数来检查材料名称是否包含任何禁用元素
    def contains_forbidden_elements(material_name: str, forbidden_elements: list) -> bool:
        import re
        # 首先将材料名称分解为元素符号序列
        # 使用正则表达式匹配元素符号的模式：大写字母开头，可能跟着一个小写字母
        elements = re.findall('[A-Z][a-z]?', material_name)
        
        # 检查每个提取出的元素是否在禁用列表中
        for element in elements:
            if element in forbidden_elements:
                print(f'包含禁用元素: {element} 的材料: {material_name}')
                return True
        return False
    
    # 获取所有唯一的材料名称
    unique_materials = df['material_name'].unique()
    # 找出包含禁用元素的材料名称
    forbidden_materials = [mat for mat in unique_materials if contains_forbidden_elements(mat, rare_gas + radioactive_element)]
    # 一次性过滤掉所有包含禁用元素的材料
    df = df[~df['material_name'].isin(forbidden_materials)]
    
    # 按material_name和stack_type分组处理
    df_group = df.groupby(['material_name', 'stack_type'])
    groups_original = len(df_group)
    
    # 记录被删除的组数和原因
    deleted_groups = {'null_ratio': 0, 'energy_small': 0, 'energy_large': 0}
    
    # 遍历每个分组进行检查
    for name, group in df_group:
        # 检查Energy_DFT_per_area的空值比例
        null_ratio = group['Energy_DFT_per_area'].isna().sum() / len(group)
        if null_ratio > 0.2:  # 空值比例超过20%
            df = df[~((df['material_name'] == name[0]) & (df['stack_type'] == name[1]))]
            print(f'删除空值过多分组: {name}, 空值比例: {null_ratio:.2%}')
            deleted_groups['null_ratio'] += 1
            continue
            
        # 检查能量差值范围
        energy_range = group['Energy_DFT_per_area'].max() - group['Energy_DFT_per_area'].min()
        if energy_range < 1:  # 能量差值过小
            df = df[~((df['material_name'] == name[0]) & (df['stack_type'] == name[1]))]
            print(f'删除能量差值过小分组: {name}, 差值: {energy_range:.2f}')
            deleted_groups['energy_small'] += 1
        elif energy_range > 2000:  # 能量差值过大
            df = df[~((df['material_name'] == name[0]) & (df['stack_type'] == name[1]))]
            print(f'删除能量差值过大分组: {name}, 差值: {energy_range:.2f}')
            deleted_groups['energy_large'] += 1
    
    # 处理剩余的空值
    empty_count = df['Energy_DFT_per_area'].isna().sum()
    df = df[df['Energy_DFT_per_area'].notna()]
    print(f"删除能量为空的行数: {empty_count}")
    
    # 输出详细的统计信息
    print('\n数据清理统计:')
    print(f'原始数据总行数: {original_len}')
    print(f'原始分组数: {groups_original}')
    print(f'因空值过多删除的组数: {deleted_groups["null_ratio"]}')
    print(f'因能量差值过小删除的组数: {deleted_groups["energy_small"]}')
    print(f'因能量差值过大删除的组数: {deleted_groups["energy_large"]}')
    print(f'清理后总行数: {len(df)}')
    print(f'清理后分组数: {len(df.groupby(["material_name", "stack_type"]))}')
    print(f'总数据减少比例: {(1 - len(df)/original_len):.2%}')
    
    # 定义处理函数的部分以便于多进程使用
    process_func = partial(process_row)
    #从material_name的集合中随机取train_size的比例为训练集，剩下的为测试集
    material_name_set = set(df['material_name'].unique())
    #定义训练集和测试集必须包含的材料
    train_custom_material=[]
    test_custom_material=[]
    #
    train_material_name_set = set(random.sample(sorted(material_name_set), int(len(material_name_set) * train_size)))
    test_material_name_set = material_name_set - train_material_name_set
    
    print(f"训练集材料：{train_material_name_set}")
    print(f"测试集材料：{test_material_name_set}")

    # 根据训练集和测试集材料名称过滤数据
    train_df = df[df['material_name'].isin(train_material_name_set)]
    test_df = df[df['material_name'].isin(test_material_name_set)]
    #重构train_df和test_df
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    #查看train_df和test_df第一列的不重复值  
    train_materials = set(train_df['material_name'].unique())
    test_materials = set(test_df['material_name'].unique())
    
    print(f"训练集材料数: {len(train_materials)}, 样本数: {len(train_df)}")
    print(f"测试集材料数: {len(test_materials)}, 样本数: {len(test_df)}")
    
    overlapping_materials = train_materials & test_materials # 取交集
    if overlapping_materials:
        print(f"警告: 训练集和测试集共有材料数: {len(overlapping_materials)}，这些材料包括: {list(overlapping_materials)}")
        print("建议重新划分数据集，确保训练集和测试集的材料不重叠，以避免信息泄露。")
    else:
        print("训练集和测试集的材料完全不重叠。")
    # 根据操作系统设置不同的处理策略
    is_windows = os.name == 'nt'
    
    if is_windows:
        # Windows系统：较小的chunk size和定期内存清理
        chunk_size = 100000
        num_workers = 8
        maxtasksperchild = None
    else:
        # Linux系统优化设置
        chunk_size = 100000  # 增大chunk size
        num_workers = multiprocessing.cpu_count() # 增加worker数量
        maxtasksperchild = 100000  # 定期重启worker防止内存泄漏
    
    print(f"操作系统: {'Windows' if is_windows else 'Linux'}")
    print(f"使用处理器核心数: {num_workers}")
    print(f"每批处理数据量: {chunk_size}")
    print(f"每个worker处理的最大任务数: {maxtasksperchild}")

    # 预先计算总批次数，避免重复计算
    total_train_chunks = (len(train_df) + chunk_size - 1) // chunk_size
    total_test_chunks = (len(test_df) + chunk_size - 1) // chunk_size
    
    total_graphs = 0
    
    # 修改训练集处理部分，不再分块保存
    for i in range(0, len(train_df), chunk_size):
        chunk_df = train_df.iloc[i:i+chunk_size]
        temp_graph_list = []
        if num_workers > 12:
            #optimal_chunksize 显著决定 进度条多久停一次。
            optimal_chunksize = max(500, min(1000, int(len(chunk_df) // (num_workers))))
        else:
            optimal_chunksize = max(500, min(5000, int(len(chunk_df) // (num_workers))))
            # 优化chunk大小计算
        print(f"optimal_chunksize: {optimal_chunksize}")
        # 创建进程池时设置maxtasksperchild参数
        with multiprocessing.Pool(processes=num_workers, maxtasksperchild=maxtasksperchild) as pool:

            # 使用imap_unordered并预先准备数据
            row_data = [(idx, row) for idx, row in chunk_df.iterrows()]
            
            for graph_data in tqdm(
                pool.imap_unordered(process_func, 
                        [row for _, row in row_data], 
                        chunksize=optimal_chunksize),
                total=len(chunk_df),
                desc=f'Processing train chunk {i//chunk_size + 1}/{total_train_chunks}'
            ):
                if graph_data is not None:
                    pyg_data = nx_to_pyg_data(graph_data)
                    all_train_graphs.append(pyg_data)
                    total_graphs += 1

        # 清理内存
        del temp_graph_list
        gc.collect()
    
    # 处理完所有数据块后一次性保存训练集数据
    print(f"\n保存训练集数据到: {save_train_path}")
    print(f"训练集共有{total_graphs}个图")
    torch.save(all_train_graphs, save_train_path)
    print("训练集保存成功")
    
    # 测试集处理逻辑也改为类似方式
    total_test_graphs = 0
    
    for i in range(0, len(test_df), chunk_size):
        chunk_df = test_df.iloc[i:i+chunk_size]
        if num_workers > 12:
            optimal_chunksize = max(500, min(1000, int(len(chunk_df) // (num_workers))))
        else:
            optimal_chunksize = max(500, min(5000, int(len(chunk_df) // (num_workers))))
        print(f"optimal_chunksize: {optimal_chunksize}")
        with multiprocessing.Pool(processes=num_workers) as pool:

            for graph_data in tqdm(
                pool.imap_unordered(process_func, 
                        [row for _, row in chunk_df.iterrows()], 
                        chunksize=optimal_chunksize),
                total=len(chunk_df),
                desc=f'Processing test chunk {i//chunk_size + 1}/{total_test_chunks}'
            ):
                if graph_data is not None:
                    pyg_data = nx_to_pyg_data(graph_data)
                    all_test_graphs.append(pyg_data)
                    total_test_graphs += 1
        
        # 清理内存
        gc.collect()

    # 一次性保存测试集数据
    print(f"\n保存测试集数据到: {save_test_path}")
    print(f"测试集共有{total_test_graphs}个图")
    torch.save(all_test_graphs, save_test_path)
    print("测试集保存成功")



if __name__ == '__main__':
    random.seed(42)
    #data_path = 'data/data_grid_0.5_2_5_0.1.csv'
    #data_path = 'data/val_grid_0.5_2_5_0.1.csv'
    #data_path ='data/data_sample_0.5_2_5_0.1_100.csv' #预测集的训练采样，有energy
    data_path = 'data/pred_data_20250521_113316.csv' #需要预测的数据。没有energy
    data_path_0 = 'data/zero_energy_results.csv' # 参考能量和面积
    data_path = 'result/valid/val_grid_0.5_2_5_0.1.csv'
    train_size =1 # 训练集比例
    # 从CSV文件路径中提取基本文件名作为标识符
    csv_base_name = os.path.basename(data_path).replace('.csv', '')

    # 构建输出文件路径
    #train_output = f'data/train_{csv_base_name}.pt'
    #test_output = f'data/test_{csv_base_name}.pt'
    train_output = f'result/valid/val_{csv_base_name}.pt'
    test_output = f'result/valid/test_{csv_base_name}.pt'
    #train_output = f'data/pred_{csv_base_name}.pt'# f'data/train_{csv_base_name}.pt'
    #test_output = f'data/pred_test_{csv_base_name}.pt' #f'data/test_{csv_base_name}.pt'
    df = pd.read_csv(data_path, low_memory=False)
    df_0 = pd.read_csv(data_path_0, low_memory=False)
    

    
    # 确保data目录存在
    if not os.path.exists('data'):
        os.makedirs('data', exist_ok=True)
        print("创建data目录")
    
    print(f"训练集输出文件: {train_output}")
    print(f"测试集输出文件: {test_output}")
    
    generate_graph_data(df=df,
                        df_0=df_0,
                        save_train_path=train_output,
                        save_test_path=test_output,
                        train_size=train_size,
                        data_source_path=data_path)
