from sklearn.model_selection import KFold
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from GNN_Model import GNN, normalize
from utils import check_device, get_dim
# from hyperparameter_optimization import find_best_hyperparameters, save_best_hyperparameters

def cross_validate(dataset, n_splits=5, hidden_dim=None, graph_type='GCN',
                dropout_rate=0.1, learning_rate=0.001, batch_size=64,
                num_epochs=100, device=None, weight_decay=1e-4, 
                activation='ReLU', num_heads=None, use_skip_connection=False, 
                aggregation=None, pooling='mean', run_id=None, learning_rate_decay=0.9):
    """
    使用K折交叉验证评估GNN模型性能。
    
    参数:
        dataset: PyG数据集
        n_splits: 交叉验证折数
        hidden_dim: 隐藏层维度列表，如 [64, 32]
        graph_type: GNN类型 ('GCN', 'GAT', 'SAGE', 'GraphConv', 等)
        dropout_rate: Dropout率
        learning_rate: 学习率
        batch_size: 批量大小
        num_epochs: 训练轮数
        device: 训练设备 (cuda/cpu)
        weight_decay: 权重衰减系数
        activation: 激活函数 ('ReLU', 'LeakyReLU', 'ELU')
        num_heads: GAT模型的注意力头数
        use_skip_connection: 是否使用跳跃连接
        aggregation: 聚合函数 ('mean', 'max', 'add')
        pooling: 全图读出函数 ('mean', 'max', 'add')
        run_id: 运行ID，用于生成唯一文件名
        learning_rate_decay: 学习率衰减因子
        
    返回:
        mean_loss: 平均损失
        cv_results: 各折交叉验证结果列表
    """
    if device is None:
        device = check_device()
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    feature_dim, edge_dim = get_dim(dataset)
    
    # 使用默认隐藏层如果未提供
    if hidden_dim is None:
        hidden_dim = [64, 32]
        
    # 计算模型的层数
    num_layers = len(hidden_dim) + 2  # 输入层 + 隐藏层 + 输出层
    # 打印主要参数和运行ID（如果有）
    print("\n" + "="*50)
    print("🔄 【交叉验证配置】".center(48))
    print("-"*50)
    print(f"📊 特征维度: {feature_dim}, 边特征维度: {edge_dim}")
    print(f"📈 图类型: {graph_type}, 隐藏层: {hidden_dim}")
    print(f"🔄 池化方式: {pooling}")
    print(f"📉 学习率: {learning_rate:.6f}, 衰减因子: {learning_rate_decay:.2f}")
    if run_id:
        print(f"🔑 运行ID: {run_id}")
    print("="*50 + "\n")
    
    # 交叉验证结果
    cv_results = []
    
    # 进行k折交叉验证
    for fold, (train_idx, val_idx) in enumerate(kf.split(list(range(len(dataset))))):
        print(f"\n📊 【开始第 {fold+1}/{n_splits} 折交叉验证】")
        print(f"{'='*40}")
        
        # 创建数据子集
        train_dataset = torch.utils.data.Subset(dataset, train_idx)
        val_dataset = torch.utils.data.Subset(dataset, val_idx)
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=min(batch_size, len(train_dataset)), shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=min(batch_size, len(val_dataset)), shuffle=False)
        
        # 创建模型
        model = GNN(
            input_dim=feature_dim, 
            edge_dim=edge_dim, 
            hidden_dim=hidden_dim, 
            output_dim=1, 
            num_layers=num_layers,
            graph_type=graph_type,
            dropout_rate=dropout_rate,
            activation=activation,
            num_heads=num_heads,
            use_skip_connection=use_skip_connection,
            aggregation=aggregation,
            pooling=pooling
        ).to(device)
        
        # 损失函数和优化器（添加权重衰减）
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
        # 添加学习率调度器
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=learning_rate_decay, # 每次减少10%
            patience=5,  # 容忍5个epoch没有改善
            min_lr=1e-6  # 最小学习率
        )
        
        # 训练模型
        best_val_loss = float('inf')
        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            train_loss = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                # 确保维度匹配
                pred = out.view(-1)  # 展平为[batch_size]
                target = batch.y.view(-1)  # 展平为[batch_size]
                loss = criterion(pred, target)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # 计算平均训练损失
            avg_train_loss = train_loss / len(train_loader)
            
            # 验证阶段
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                    # 确保维度匹配
                    pred = out.view(-1)  # 展平为[batch_size]
                    target = batch.y.view(-1)  # 展平为[batch_size]
                    val_loss += criterion(pred, target).item() # 计算损失
            
            avg_val_loss = val_loss / len(val_loader) # 计算平均损失
            
            # 更新学习率
            scheduler.step(avg_val_loss)
            
            # 更新最佳损失
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
            
            # 打印训练进度
            if (epoch + 1) % 10 == 0:
                print("\n" + "-"*50)
                print(f"🔄 【第 {fold+1} 折】进度: {epoch+1}/{num_epochs} 轮".center(48))
                print("-"*50)
                print(f"📉 训练损失: {avg_train_loss:.4f}")
                print(f"📊 验证损失: {avg_val_loss:.4f}")
                print("-"*50)
        
        cv_results.append(best_val_loss)
        print("\n" + "="*50)
        print(f"✅ 【第 {fold+1} 折】交叉验证完成".center(48))
        print("-"*50)
        print(f"🏆 最佳验证损失: {best_val_loss:.6f}")
        print("="*50)
    
    # 计算平均结果
    mean_loss = np.mean(cv_results)
    std_loss = np.std(cv_results)
    print("\n" + "="*60)
    print("📊 【交叉验证结果汇总】".center(58))
    print("-"*60)
    print(f"📈 平均验证损失: {mean_loss:.6f} ± {std_loss:.6f}")
    print("="*60)
    
    return mean_loss, cv_results # 返回平均损失和每折的损失