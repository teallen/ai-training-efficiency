# 第四章：CUDA Graph - 执行图优化

CUDA Graph是NVIDIA在CUDA 10引入的特性，可以显著减少kernel启动开销，特别适合小batch推理场景。

## 学习目标

- 理解CUDA Graph的工作原理
- 掌握捕获和重放计算图的方法
- 学会在训练中使用CUDA Graph
- 了解处理动态场景的策略
- 理解CUDA Graph的限制和适用场景

## CUDA Graph是什么？

### 传统CUDA执行模型

```
CPU                    GPU
 ├─ Launch Kernel 1 → [执行]
 ├─ Launch Kernel 2 → [执行]
 ├─ Launch Kernel 3 → [执行]
 └─ ...
 
每次启动都有5-10微秒的开销
```

### CUDA Graph执行模型

```
CPU                     GPU
 ├─ Capture Phase:
 │   记录所有操作
 │   
 ├─ Launch Graph → [执行Kernel 1]
 │                 [执行Kernel 2]
 │                 [执行Kernel 3]
 └─ ...            [...]
 
只有一次启动开销
```

## 核心概念

### 1. Capture（捕获）

记录一系列CUDA操作到图中：

```python
graph = torch.cuda.CUDAGraph()

with torch.cuda.graph(graph):
    # 所有操作都被记录
    output = model(input)
    loss = criterion(output, target)
    loss.backward()
```

### 2. Replay（重放）

高效地重复执行记录的操作：

```python
graph.replay()  # 非常快！
```

### 3. Static Memory（静态内存）

```python
# 创建static tensor（地址不变）
static_input = torch.randn(batch_size, 3, 32, 32, device='cuda')

# 捕获
with torch.cuda.graph(graph):
    output = model(static_input)

# 重放时可以修改内容（但不能改变地址）
static_input.copy_(new_data)
graph.replay()
```

## 文件说明

### 01_basic_cuda_graph.py - 基础使用

最简单的CUDA Graph入门：

```bash
python 01_basic_cuda_graph.py
```

**学习内容**:
- CUDA Graph基本概念
- 捕获和重放
- 性能对比
- 基础限制

**核心代码**:
```python
# 捕获
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    output = model(input)

# 重放
graph.replay()
```

### 02_training_with_graph.py - 训练应用

在训练循环中使用：

```bash
python 02_training_with_graph.py
```

**学习内容**:
- 捕获完整训练步骤
- 优化器状态管理
- 梯度累积
- 常见陷阱

**关键技术**:
- Static tensors for training
- Optimizer state initialization
- Gradient management

### 03_dynamic_cuda_graph.py - 动态场景

处理动态性：

```bash
python 03_dynamic_cuda_graph.py
```

**学习内容**:
- 多Graph缓存策略
- Padding统一shape
- 条件执行处理
- 最佳实践

## 适用场景

### ✅ 非常适合

1. **推理服务**
   - 固定batch size
   - 重复的推理请求
   - 延迟敏感

2. **小Batch训练/推理**
   - Batch size ≤ 32
   - Kernel启动开销显著
   - 2-4x加速

3. **强化学习**
   - 频繁的小batch推理
   - 环境交互延迟敏感

4. **实时应用**
   - 需要稳定的延迟
   - GPU利用率提升

### ❌ 不适合

1. **大Batch训练**
   - Batch size ≥ 128
   - 计算占主导，启动开销小
   - 收益有限（< 1.2x）

2. **高度动态的模型**
   - 动态网络结构
   - 基于输入的条件分支
   - 难以捕获

3. **频繁变化的Shape**
   - 每个输入shape都不同
   - 需要频繁重新捕获
   - 开销大于收益

4. **需要调试**
   - 开发阶段
   - 难以debug
   - 建议用eager mode

## 性能提升预期

| Batch Size | 操作类型 | 预期加速比 | 备注 |
|-----------|---------|-----------|------|
| 1 | 推理 | 2-4x | 最佳场景 |
| 4-16 | 推理 | 1.5-2.5x | 显著提升 |
| 32-64 | 推理 | 1.2-1.8x | 有提升 |
| 128+ | 推理 | 1.0-1.3x | 收益有限 |
| 小batch | 训练 | 1.5-2.5x | 需要careful设置 |

## 重要限制

### 1. 内存地址必须固定

```python
# ❌ 错误：每次创建新tensor
for data in dataloader:
    x = data.to('cuda')  # 新的内存地址
    graph.replay()  # 不会使用新数据！

# ✅ 正确：重用tensor
static_x = torch.empty(batch_size, 3, 32, 32, device='cuda')
for data in dataloader:
    static_x.copy_(data)  # 复制数据，地址不变
    graph.replay()
```

### 2. Shape必须固定

```python
# ❌ 错误：shape变化
x1 = torch.randn(16, 3, 32, 32, device='cuda')
x2 = torch.randn(32, 3, 32, 32, device='cuda')  # 不同shape
# 需要重新捕获

# ✅ 正确：固定shape
# 或为每个shape创建单独的graph
```

### 3. 不能有CPU同步

```python
# ❌ 错误：包含CPU同步
with torch.cuda.graph(graph):
    output = model(x)
    print(output.mean())  # .item() 会同步！

# ✅ 正确：移除同步操作
with torch.cuda.graph(graph):
    output = model(x)
    # 不访问tensor的值
```

### 4. 控制流必须静态

```python
# ❌ 错误：动态控制流
with torch.cuda.graph(graph):
    x = model(input)
    if x.sum() > 0:  # 基于tensor值的条件
        x = process1(x)
    else:
        x = process2(x)

# ✅ 正确：静态控制流
# 分别为两个分支创建graphs
```

## 使用模式

### Pattern 1: 简单推理

```python
model.eval()
static_input = torch.randn(batch_size, channels, h, w, device='cuda')

# 捕获
with torch.no_grad():
    model(static_input)  # 预热
    
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model(static_input)

# 使用
for batch in dataloader:
    static_input.copy_(batch)
    graph.replay()
    # 使用output
```

### Pattern 2: 训练循环

```python
# 创建static tensors
static_x = torch.empty((batch_size, ...), device='cuda')
static_y = torch.empty((batch_size, ...), device='cuda')

# 预热optimizer
optimizer.zero_grad()
loss = criterion(model(static_x), static_y)
loss.backward()
optimizer.step()

# 捕获
graph = torch.cuda.CUDAGraph()
optimizer.zero_grad(set_to_none=True)

with torch.cuda.graph(graph):
    output = model(static_x)
    loss = criterion(output, static_y)
    loss.backward()
    optimizer.step()

# 训练
for x, y in dataloader:
    static_x.copy_(x)
    static_y.copy_(y)
    graph.replay()
```

### Pattern 3: 多Graph缓存

```python
graphs = {}
static_inputs = {}

def get_or_create_graph(batch_size):
    if batch_size not in graphs:
        # 创建新graph
        x = torch.randn(batch_size, ..., device='cuda')
        static_inputs[batch_size] = x
        
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model(x)
        
        graphs[batch_size] = graph
    
    return graphs[batch_size], static_inputs[batch_size]

# 使用
for batch in dataloader:
    bs = batch.size(0)
    graph, static_input = get_or_create_graph(bs)
    static_input.copy_(batch)
    graph.replay()
```

## 与其他优化的结合

### CUDA Graph + torch.compile

```python
# 先编译
compiled_model = torch.compile(model)

# 再用CUDA Graph
with torch.cuda.graph(graph):
    output = compiled_model(input)

# 效果叠加！
```

### CUDA Graph + Mixed Precision

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# 在graph中使用AMP
with torch.cuda.graph(graph):
    with autocast():
        output = model(input)
        loss = criterion(output, target)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### CUDA Graph + Triton Kernels

Triton kernel可以被CUDA Graph捕获，效果更好。

## 调试技巧

### 1. 验证正确性

```python
# 对比eager mode
eager_output = model(input)

# 使用graph
static_input.copy_(input)
graph.replay()
graph_output = output

# 验证
assert torch.allclose(eager_output, graph_output)
```

### 2. 检查内存

```python
torch.cuda.reset_peak_memory_stats()

# 运行graph
graph.replay()

print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB")
```

### 3. 性能测试

```python
# 充分预热
for _ in range(100):
    graph.replay()

# 测量
torch.cuda.synchronize()
start = time.perf_counter()

for _ in range(1000):
    graph.replay()

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print(f"Avg time: {elapsed/1000*1000:.2f} ms")
```

## 常见问题

### Q: Graph创建很慢？

A: 正常。首次捕获需要运行一遍，包括可能的编译。但捕获一次，重放无数次。

### Q: 为什么没有加速？

A: 可能原因：
1. Batch size太大（计算占主导）
2. 模型太大（kernel启动开销相对小）
3. 没有充分预热
4. 测量方法不对（没有synchronize）

### Q: 可以在多GPU上使用吗？

A: 可以，但每个GPU需要单独的graph。

### Q: 可以和DataParallel一起用吗？

A: 不推荐。建议使用DistributedDataParallel。

### Q: 内存使用会增加吗？

A: 会略微增加（graph本身的开销），但通常很小（< 10MB）。

## 最佳实践

### 开发流程

1. **先用eager mode开发和调试**
2. **Profiler找到瓶颈**
3. **在稳定的代码上应用CUDA Graph**
4. **充分测试正确性**
5. **测量实际性能提升**

### 生产部署

1. **预热充分**（至少10次）
2. **监控性能指标**
3. **准备fallback机制**
4. **记录使用的graphs**
5. **定期验证正确性**

### 代码组织

```python
class GraphedModel:
    def __init__(self, model, batch_sizes):
        self.model = model
        self.graphs = {}
        self.static_inputs = {}
        
        # 预创建graphs
        for bs in batch_sizes:
            self._create_graph(bs)
    
    def _create_graph(self, batch_size):
        # 创建graph的逻辑
        ...
    
    def forward(self, x):
        bs = x.size(0)
        if bs in self.graphs:
            # 使用graph
            self.static_inputs[bs].copy_(x)
            self.graphs[bs].replay()
            return self.outputs[bs]
        else:
            # Fallback
            return self.model(x)
```

## 学习资源

- [CUDA Graph官方文档](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [PyTorch CUDA Graph文档](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [NVIDIA Blog on CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)

## 下一步

学完本章后，你应该能够：
- ✅ 理解CUDA Graph的原理和限制
- ✅ 在推理中使用CUDA Graph
- ✅ 在训练中使用CUDA Graph
- ✅ 处理动态场景
- ✅ 获得1.5-4x的性能提升（小batch）

现在可以进入：
- **第五章**: 综合实战，结合所有优化技术
- 或深入研究特定优化技术

## 总结

CUDA Graph是一个强大的工具，但不是银弹：
- 在合适的场景下效果显著（小batch推理）
- 需要careful的使用和测试
- 与其他优化技术结合效果更好
- 理解限制比理解优势更重要

掌握CUDA Graph，你就能在生产环境中显著提升推理性能！
