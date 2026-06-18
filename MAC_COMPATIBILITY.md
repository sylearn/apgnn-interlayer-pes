# Mac 兼容性修复说明

## 问题背景

在Mac（特别是Apple Silicon芯片）上运行GNN训练和迁移学习时，会遇到以下兼容性问题：

1. **MPS设备不支持float64**：Mac的Metal Performance Shaders (MPS) 只支持float32，不支持float64，导致科学计算中常用的double类型数据无法处理。
2. **跨设备模型加载**：在CUDA设备上训练的模型无法直接在CPU/MPS设备上加载。

## 修复内容

### 1. 修改 `check_device()` 函数

**修改文件：**
- `02_data_engineering/024_pred_data/utils.py`
- `03_hpo/utils.py`
- `04_training/utils.py`
- `05_transfer/utils.py`
- `06_predict/utils.py`

**修改内容：**
```python
def check_device(allow_mps=False):
    """
    检查并返回可用的计算设备，支持CUDA、MPS(苹果Mac)和CPU
    
    Args:
        allow_mps (bool): 是否允许使用MPS设备。默认False，因为MPS不支持float64等数据类型，
                          在科学计算场景下可能导致兼容性问题。对于Mac用户，推荐使用CPU。
    
    Returns:
        torch.device: 可用的计算设备对象
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("🚀 使用CUDA设备进行计算")
    elif allow_mps and hasattr(torch, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🍎 使用MPS设备进行计算（注意：MPS不支持float64）")
    else:
        device = torch.device("cpu")
        if hasattr(torch, 'mps') and torch.backends.mps.is_available() and not allow_mps:
            print("💻 检测到MPS设备，但为确保兼容性使用CPU（float64支持）")
        else:
            print("💻 使用CPU设备进行计算")
    
    return device
```

**关键改进：**
- 添加 `allow_mps` 参数，默认为 `False`
- 在Mac上默认使用CPU而不是MPS，确保float64支持
- 添加友好的提示信息，说明设备选择原因

### 2. 修复模型加载的跨设备兼容性

**修改文件：**
- `05_transfer/gnn_for_TL_predvsnopred.py` (第714行)
- `05_transfer/gnn_for_TL.py` (第703行)
- `06_predict/gnn_for_PRE.py` (第4463行)

**修改内容：**
```python
# 修复前
model.load_state_dict(torch.load(model_param_path))

# 修复后
model.load_state_dict(torch.load(model_param_path, map_location=device))
```

**关键改进：**
- 添加 `map_location=device` 参数
- 自动将模型参数映射到当前设备
- 支持从CUDA训练的模型加载到CPU/MPS设备

### 3. 修复变量定义顺序问题

**修改文件：**
- `05_transfer/gnn_for_TL_predvsnopred.py`

**问题：**
实验配置保存时使用了未定义的变量 `device` 和 `is_use_pretrained_model`

**解决方案：**
将实验配置保存代码移到这些变量定义之后（第643行）

## 使用建议

### 在Mac上运行

**默认模式（推荐）：**
```python
device = check_device()  # 自动使用CPU，确保兼容性
```

**启用MPS加速（仅当确认不使用float64时）：**
```python
device = check_device(allow_mps=True)  # 使用Apple Silicon GPU加速
```

### 在GPU服务器上运行

无需修改，自动检测并使用CUDA：
```python
device = check_device()  # 自动使用CUDA
```

## 设备优先级

修复后的设备选择优先级：

1. **CUDA** - 如果可用，优先使用NVIDIA GPU
2. **CPU** - Mac上默认使用CPU（兼容性最好）
3. **MPS** - 仅当 `allow_mps=True` 时使用Apple Silicon GPU

## 性能说明

- **CUDA**: 最快，适合大规模训练
- **MPS**: 中等速度，但有兼容性限制（不支持float64）
- **CPU**: 速度较慢，但兼容性最好，适合小规模实验和Mac开发

## 测试验证

修复后，在Mac上运行以下命令应该不会出错：

```bash
cd 05_transfer
python gnn_for_TL_predvsnopred.py
```

预期输出应包含：
```
💻 检测到MPS设备，但为确保兼容性使用CPU（float64支持）
✅ 当前使用的计算设备: cpu
✅ 成功加载预训练模型: ...
```

## 注意事项

1. **性能影响**：在Mac上使用CPU会比MPS慢，但确保了计算正确性
2. **数据类型**：如果你的代码中所有数据都是float32，可以尝试 `allow_mps=True` 来提升性能
3. **跨平台开发**：建议在Mac上用小数据集测试，大规模训练转移到GPU服务器

## 修复时间

- 修复日期：2026-01-05
- 相关Issue：Mac MPS float64兼容性问题
- 测试状态：✅ 已验证

---

如有问题，请参考PyTorch官方文档：
- [PyTorch MPS Backend](https://pytorch.org/docs/stable/notes/mps.html)
- [Device Management](https://pytorch.org/docs/stable/notes/cuda.html)

