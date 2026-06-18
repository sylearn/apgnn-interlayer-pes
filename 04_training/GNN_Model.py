import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
from torch_geometric.nn import (
    GCNConv, SAGEConv, GATConv, GraphConv,
    ChebConv, ARMAConv, SGConv, TAGConv, 
    GINConv, GATv2Conv, GATv2Conv, BatchNorm,
    APPNP, SplineConv, EdgeConv, GMMConv, NNConv,
    TransformerConv, global_mean_pool,
    global_max_pool, global_add_pool, GINEConv, PNAConv
)
import numpy as np
import os

class GNN(nn.Module):
    def __init__(self, input_dim, edge_dim, hidden_dim, output_dim, num_layers, 
                graph_type='GCN', dropout_rate=0.1, activation='ReLU',
                num_heads=None, use_skip_connection=False, aggregation=None,
                pooling='mean'):
        super(GNN, self).__init__()
        self.num_layers = num_layers
        self.graph_type = graph_type
        self.dropout_rate = dropout_rate
        self.use_skip_connection = use_skip_connection
        self.aggregation = aggregation if aggregation else 'mean'
        self.output_dim = output_dim 
        self.pooling = pooling  # 新增全图读出方式参数
        
        # 设置激活函数
        if activation == 'ReLU':
            self.activation = F.relu
        elif activation == 'LeakyReLU':
            self.activation = F.leaky_relu
        elif activation == 'ELU':
            self.activation = F.elu
        else:
            self.activation = F.relu  # 默认使用ReLU
        
        # 注意力头数固定为1
        self.num_heads = 1
        
        # 初始化卷积层
        self.convs = nn.ModuleList()
        
        # 确保hidden_dim是一个列表
        if not isinstance(hidden_dim, list):
            hidden_dim = [hidden_dim]
        
        # 第一层卷积：输入特征维度 -> 第一个隐藏层维度
        self.convs.append(self._create_conv_layer(input_dim, edge_dim, hidden_dim[0]))
        
        for i in range(1, num_layers - 2):
            self.convs.append(self._create_conv_layer(hidden_dim[i - 1], edge_dim, hidden_dim[i]))
        
        # 确定最后一层的输入维度
        final_input_dim = hidden_dim[-1] if len(hidden_dim) > 0 else input_dim
        self.convs.append(self._create_conv_layer(final_input_dim, edge_dim, output_dim))

        self.dropout = nn.Dropout(p=dropout_rate)
        
        # 根据池化方式设置池化函数
        if self.pooling == 'mean':
            self.pool = global_mean_pool
        elif self.pooling == 'max':
            self.pool = global_max_pool
        elif self.pooling == 'add':
            self.pool = global_add_pool
        else:
            self.pool = global_mean_pool  # 默认使用平均池化

    def _create_conv_layer(self, in_channels, edge_dim, out_channels):
        # 简化后的卷积层创建函数
        if self.graph_type == 'GCN':
            return GCNConv(in_channels, out_channels)
        elif self.graph_type == 'GraphConv':
            return GraphConv(in_channels, out_channels)
        elif self.graph_type == 'SAGE':
            return SAGEConv(in_channels, out_channels, aggr=self.aggregation)
        elif self.graph_type == 'ChebConv':
            return ChebConv(in_channels, out_channels, K=3)
        elif self.graph_type == 'TAGConv':
            return TAGConv(in_channels, out_channels, K=2)
        elif self.graph_type == 'GINConv':
            return GINConv(in_channels, out_channels)
        elif self.graph_type == 'ARMAConv':
            return ARMAConv(in_channels, out_channels)
        elif self.graph_type == 'SGConv':
            return SGConv(in_channels, out_channels)
        elif self.graph_type == 'APPNP':
            return APPNP(in_channels, out_channels)
        elif self.graph_type == 'SplineConv':
            return SplineConv(in_channels, out_channels, dim=3, kernel_size=5)
        #支持边特征模型 - 固定heads=1
        elif self.graph_type == 'GAT':
            return GATConv(in_channels, out_channels, edge_dim=edge_dim, heads=1)
        elif self.graph_type == 'GATv2Conv':
            return GATv2Conv(in_channels, out_channels, edge_dim=edge_dim, heads=1)
        elif self.graph_type == 'NNConv':
            # 创建一个神经网络来处理边特征
            # 1. 将边特征从edge_dim维映射到32维的隐藏层
            # 2. 使用ReLU激活函数增加非线性
            # 3. 最后映射到in_channels * out_channels维，作为节点特征转换的权重矩阵
            nn = torch.nn.Sequential(
                torch.nn.Linear(edge_dim, 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, in_channels * out_channels)
            )
            return NNConv(in_channels, out_channels, nn=nn)
        elif self.graph_type == 'TransformerConv':
            return TransformerConv(in_channels, out_channels, edge_dim=edge_dim, heads=1)
        elif self.graph_type == 'EdgeConv':
            return EdgeConv(nn=torch.nn.Sequential(
                torch.nn.Linear(2 * in_channels, out_channels),
                torch.nn.ReLU(),
                torch.nn.Linear(out_channels, out_channels)
            ))
        elif self.graph_type == 'GINEConv':
            nn = torch.nn.Sequential(
                torch.nn.Linear(in_channels, out_channels),
                torch.nn.ReLU(),
                torch.nn.Linear(out_channels, out_channels)
            )
            return GINEConv(nn=nn, edge_dim=edge_dim)
        elif self.graph_type == 'PNAConv':
            # PNAConv需要额外参数，如果有训练数据可以计算
            aggregators = ['mean', 'min', 'max', 'std'] # 聚合函数：均值、最小值、最大值、标准差
            scalers = ['identity', 'amplification', 'attenuation'] # 缩放函数：恒等、放大、衰减
            # 创建一个默认的度分布张量，避免None值错误
            default_deg = torch.zeros(10, dtype=torch.long)
            default_deg[1] = 10  # 假设大多数节点有1个邻居
            return PNAConv(in_channels, out_channels, aggregators=aggregators, 
                          scalers=scalers, deg=default_deg, edge_dim=edge_dim)
        elif self.graph_type == 'GMMConv':
            return GMMConv(in_channels, out_channels, dim=edge_dim, kernel_size=5)
        else:
            raise ValueError(f"不支持的图类型: {self.graph_type}")

    def forward(self, x, edge_index, edge_attr, batch):
        previous_x = None  # 用于跳跃连接
        
        #每一次循环，进行一次图卷积
        for i, conv in enumerate(self.convs):
            # 如果启用了跳跃连接且不是第一层
            if self.use_skip_connection and previous_x is not None:
                # 确保维度兼容
                if previous_x.size(-1) == x.size(-1):
                    x = x + previous_x
            
            previous_x = x  # 保存当前特征用于下一层的跳跃连接
            
            # 应用图卷积
            if self.graph_type in ['GAT', 'GATv2Conv', 'TransformerConv', 'NNConv', 'GINEConv', 'PNAConv', 'GMMConv']:
                # 这些模型支持边特征
                x = conv(x, edge_index, edge_attr)
            else:
                # 其他模型不使用边特征
                x = conv(x, edge_index)
            
            # 除了最后一层外，应用激活函数和dropout
            if i < len(self.convs) - 1:
                x = self.activation(x)
                x = self.dropout(x)
        
        # 全图读出 - 将节点级特征转换为图级特征
        out = self.pool(x, batch)
        
        # 确保输出维度正确，特别是对于输出维度为1的情况
        if self.output_dim == 1 and out.dim() > 1 and out.size(1) == 1:
            out = out.squeeze(1)  # 保持批次维度，只移除特征维度
            
        return out

# 写一个只生成归一化参数
def generate_normalize_param(train_dataset, device="cpu", param_file='normalize_param.txt'):
    node_features = torch.cat([data.x for data in train_dataset if data.x.size(0) > 0], dim=0)
    edge_features = torch.cat([data.edge_attr for data in train_dataset if data.edge_attr.size(0) > 0], dim=0)
    node_mean = node_features.mean(dim=0).to(device)
    node_std = node_features.std(dim=0).to(device)
    edge_mean = edge_features.mean(dim=0).to(device)
    edge_std = edge_features.std(dim=0).to(device)
    with open(param_file, 'w') as f:
        f.write(f"node_mean:{node_mean.cpu().tolist()}\n")
        f.write(f"node_std:{node_std.cpu().tolist()}\n")
        f.write(f"edge_mean:{edge_mean.cpu().tolist()}\n")
        f.write(f"edge_std:{edge_std.cpu().tolist()}\n")
    print(f"归一化参数保存：{param_file}")
    return node_mean, node_std, edge_mean, edge_std

#将归一化写为一个函数
def normalize(train_dataset, test_dataset=None, device="cpu", param_file_path='normalize_param.txt'):
    
    # 构建参数文件的完整路径
    with open(param_file_path, 'r') as f:
        node_mean = torch.tensor(eval(f.readline().split(':')[1])).to(device)
        node_std = torch.tensor(eval(f.readline().split(':')[1])).to(device)
        edge_mean = torch.tensor(eval(f.readline().split(':')[1])).to(device)
        edge_std = torch.tensor(eval(f.readline().split(':')[1])).to(device)
    print(f"归一化参数加载：{param_file_path}")
        
    # 归一化数据
    for data in train_dataset:
        if data.x.size(0) > 0:
            data.x = (data.x.to(device) - node_mean) / (node_std + 1e-6)
        else:
            data.x = torch.zeros((0, node_mean.size(0)), device=device)
        if data.edge_attr.size(0) > 0:
            data.edge_attr = (data.edge_attr.to(device) - edge_mean) / (edge_std + 1e-6)
        else:
            data.edge_attr = torch.zeros((0, edge_mean.size(0)), device=device)
    if test_dataset is not None:
        for data in test_dataset:
            if data.x.size(0) > 0:
                data.x = (data.x.to(device) - node_mean) / (node_std + 1e-6)
            else:
                data.x = torch.zeros((0, node_mean.size(0)), device=device)
            if data.edge_attr.size(0) > 0:
                data.edge_attr = (data.edge_attr.to(device) - edge_mean) / (edge_std + 1e-6)
            else:
                data.edge_attr = torch.zeros((0, edge_mean.size(0)), device=device) 
    print("归一化完成!")
# 写一个函数，将数据集划分为训练集和测试集
def split_dataset(dataset,train_size):
    train_size = int(train_size * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    print("数据集划分完成!")
    return train_dataset, test_dataset