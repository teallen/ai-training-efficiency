# 第二章：Torch Compile - 模型编译优化

`torch.compile` 是PyTorch 2.0引入的革命性特性，能够显著提升模型性能，通常可以获得1.3-2x的加速。

## 学习目标

- 理解torch.compile的工作原理
- 掌握不同编译模式的使用
- 学会选择合适的backend
- 了解编译优化的最佳实践
- 识别和解决编译问题

## 文件说明

### 01_basic_compile.py - 基础使用

最简单的编译示例：

```bash
python 01_basic_compile.py
```

**学习内容**:
- 一行代码编译模型
- 性能对比（编译前后）
- 结果正确性验证
- 编译缓存机制

**核心代码**:
```python
# 就这么简单！
compiled_model = torch.compile(model)
```

### 02_compile_modes.py - 编译模式

对比三种编译模式：

```bash
python 02_compile_modes.py
```

**学习内容**:
- `default`: 默认模式（平衡）
- `reduce-overhead`: 减少开销（小batch）
- `max-autotune`: 最大优化（最佳性能）
- 不同batch size的影响
- 编译时间对比

**输出**:
- 性能对比图表
- 各模式的加速比

### 03_compile_backends.py - Backend选择

探索不同的编译backend：

```bash
python 03_compile_backends.py
```

**学习内容**:
- `inductor`: 默认backend
- `cudagraphs`: CUDA Graph优化
- 动态shape处理
- fullgraph选项
- 编译控制和调试

## 核心概念

### 1. torch.compile 工作原理

```
模型 → 捕获计算图 → 优化图 → 生成代码 → 执行
       (Dynamo)    (AOTAutograd)  (Inductor)
```

**关键组件**:
- **TorchDynamo**: 捕获PyTorch计算图
- **AOTAutograd**: 提前生成前向和反向图
- **TorchInductor**: 生成优化的kernel代码

### 2. 编译模式对比

| 模式 | 编译时间 | 性能提升 | 适用场景 |
|------|---------|---------|---------|
| default | 中等 | 1.3-1.8x | 通用，推荐 |
| reduce-overhead | 较短 | 1.2-1.6x | 小batch推理 |
| max-autotune | 很长 | 1.5-2.5x | 生产部署 |

### 3. Backend选择

```python
# 默认backend (inductor)
model = torch.compile(model)

# CUDA Graph backend
model = torch.compile(model, backend="cudagraphs")

# 指定模式
model = torch.compile(model, mode="max-autotune")

# 组合使用
model = torch.compile(model, 
                      backend="inductor", 
                      mode="max-autotune")
```

### 4. 重要选项

```python
torch.compile(
    model,
    mode="default",          # 编译模式
    backend="inductor",      # 编译backend
    fullgraph=False,         # 是否要求完整图
    dynamic=False,           # 是否支持动态shape
)
```

## 使用指南

### Step 1: 基础编译

最简单的使用方式：

```python
import torch

model = MyModel()
model = torch.compile(model)

# 正常使用，首次运行会编译
output = model(input)
```

### Step 2: 选择合适的模式

根据场景选择：

```python
# 开发阶段 - 使用default
model = torch.compile(model)

# 推理部署（小batch） - reduce-overhead
model = torch.compile(model, mode="reduce-overhead")

# 生产训练（长期） - max-autotune
model = torch.compile(model, mode="max-autotune")
```

### Step 3: 处理动态Shape

如果输入shape经常变化：

```python
# 方案1: 使用dynamic=True
model = torch.compile(model, dynamic=True)

# 方案2: 固定几个常用shape，分别编译
model_bs32 = torch.compile(model)
model_bs64 = torch.compile(model)
```

### Step 4: 验证和测试

```python
# 验证结果正确性
eager_output = model_eager(input)
compiled_output = model_compiled(input)
assert torch.allclose(eager_output, compiled_output)

# 测量性能提升
# 使用 common.benchmark 模块
```

## 优化技巧

### 技巧1: 充分预热

编译发生在首次运行，预热很重要：

```python
# 预热（触发编译）
for _ in range(10):
    model(dummy_input)

# 然后开始实际测量
```

### 技巧2: 避免Graph Breaks

Graph breaks会降低性能：

```python
# ❌ 会导致graph break
def forward(self, x):
    x = self.layer1(x)
    print(x.shape)  # Python print
    if x.sum() > 0:  # 基于tensor值的条件
        x = self.layer2(x)
    return x

# ✅ 更好的写法
def forward(self, x):
    x = self.layer1(x)
    # 避免print，使用logging
    x = self.layer2(x)  # 去掉动态条件
    return x
```

### 技巧3: 管理编译缓存

```python
# 查看编译缓存位置
# ~/.triton/cache

# 清除缓存
torch._dynamo.reset()

# 禁用特定代码的编译
@torch._dynamo.disable
def special_function(x):
    return x
```

### 技巧4: 调试编译问题

```python
# 查看graph breaks原因
explanation = torch._dynamo.explain(model)(input)
print(explanation)

# 开启详细日志
torch._dynamo.config.verbose = True

# 要求完整图（用于调试）
model = torch.compile(model, fullgraph=True)
```

## 常见问题

### Q: 为什么首次运行很慢？

A: 首次运行包含编译时间（几秒到几分钟）。编译结果会被缓存，后续运行很快。

### Q: 编译后性能反而下降？

A: 可能原因：
- 模型太小，编译开销大于收益
- 存在过多graph breaks
- 输入shape频繁变化导致重编译

解决：检查模型大小，使用`torch._dynamo.explain()`查看graph breaks。

### Q: 如何知道模型被成功编译了？

A: 
```python
# 方法1: 查看编译信息
torch._dynamo.config.verbose = True

# 方法2: 检查首次运行时间（会很长）

# 方法3: 使用explain
explanation = torch._dynamo.explain(model)(input)
```

### Q: 动态shape如何处理？

A: 
- 使用`dynamic=True`允许shape变化
- 或为几个常用shape分别编译
- 注意：动态编译可能牺牲一些性能

### Q: 训练时如何使用compile？

A: 
```python
model = torch.compile(model)
# 正常训练，forward和backward都会被优化
for data, target in dataloader:
    optimizer.zero_grad()
    output = model(data)  # 编译优化
    loss = criterion(output, target)
    loss.backward()  # 也被优化
    optimizer.step()
```

## 性能基准

### 典型加速比

| 模型类型 | default | reduce-overhead | max-autotune |
|---------|---------|----------------|--------------|
| CNN (ResNet) | 1.4x | 1.3x | 1.7x |
| Transformer | 1.8x | 1.5x | 2.3x |
| RNN/LSTM | 1.2x | 1.1x | 1.4x |

### 编译时间

| 模型大小 | default | reduce-overhead | max-autotune |
|---------|---------|----------------|--------------|
| 小 (<10MB) | 5-15s | 3-10s | 30-60s |
| 中 (10-50MB) | 15-30s | 10-20s | 1-3min |
| 大 (>50MB) | 30-60s | 20-40s | 3-10min |

## 最佳实践检查清单

编译前检查：
- [ ] PyTorch版本 >= 2.0
- [ ] 模型不是太小（至少几MB）
- [ ] 输入shape相对固定
- [ ] 没有过多的动态控制流

编译后验证：
- [ ] 验证结果正确性（torch.allclose）
- [ ] 测量实际加速比（预热后）
- [ ] 检查graph breaks（使用explain）
- [ ] 监控内存使用

生产部署：
- [ ] 使用max-autotune获得最佳性能
- [ ] 充分预热后再服务请求
- [ ] 监控编译缓存大小
- [ ] 准备fallback机制

## 进阶话题

### 与其他优化技术结合

```python
# 1. torch.compile + AMP (混合精度)
model = torch.compile(model)
with torch.cuda.amp.autocast():
    output = model(input)

# 2. torch.compile + DDP (分布式训练)
model = torch.compile(model)
model = DDP(model)

# 3. torch.compile + gradient checkpointing
from torch.utils.checkpoint import checkpoint
model = torch.compile(model)
# gradient checkpointing 依然有效
```

### 自定义Backend

理论上可以编写自定义backend，但这是高级话题：

```python
def my_custom_backend(gm, example_inputs):
    # 处理GraphModule
    return compiled_fn

model = torch.compile(model, backend=my_custom_backend)
```

## 下一步

学完本章后，你应该能够：
- ✅ 熟练使用torch.compile
- ✅ 根据场景选择模式和backend
- ✅ 调试编译问题
- ✅ 获得1.3-2x的性能提升

现在可以进入：
- **第三章**: 学习Triton编写自定义kernel（更极致的优化）
- **第四章**: 学习CUDA Graph（与compile互补）
- **第五章**: 综合应用所有优化技术

## 参考资源

- [PyTorch 2.0 Documentation](https://pytorch.org/docs/stable/torch.compiler.html)
- [torch.compile Tutorial](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
- [TorchDynamo Deep Dive](https://pytorch.org/docs/stable/dynamo/index.html)
- [Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
