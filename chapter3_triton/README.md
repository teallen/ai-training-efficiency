# 第三章：Triton - 自定义CUDA Kernel

Triton是一个Python DSL，让你能够编写高性能GPU kernel，而不需要了解CUDA C++。

## 学习目标

- 理解Triton编程模型
- 学会编写基础的Triton kernel
- 掌握内存访问优化技巧
- 理解kernel融合的威力
- 实现高性能的自定义算子

## 为什么学习Triton？

### 传统方案的问题

**PyTorch原生操作**:
- ✅ 简单易用
- ✅ 已经优化良好
- ❌ 无法自定义优化
- ❌ 多个操作间有内存开销

**CUDA C++**:
- ✅ 完全控制
- ✅ 最高性能潜力
- ❌ 学习曲线陡峭
- ❌ 代码复杂，易出错
- ❌ 需要处理大量底层细节

### Triton的优势

- ✅ Python语法，易学易用
- ✅ 自动处理内存合并、共享内存等优化
- ✅ 性能接近手写CUDA
- ✅ 非常适合kernel融合
- ✅ 集成良好的autotune机制

## 文件说明

### 01_vector_add.py - 向量加法

最简单的Triton kernel入门：

```bash
python 01_vector_add.py
```

**学习内容**:
- Triton基本语法
- Program ID和block的概念
- 内存加载和存储
- Grid launch配置

**核心代码**:
```python
@triton.jit
def vector_add_kernel(x_ptr, y_ptr, output_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    
    tl.store(output_ptr + offsets, output, mask=mask)
```

### 02_matrix_mul.py - 矩阵乘法

更复杂的内存访问模式：

```bash
python 02_matrix_mul.py
```

**学习内容**:
- Tiling/blocking策略
- 2D内存访问
- Autotune自动调优
- 性能分析（TFLOPS）

**关键技术**:
- 使用`tl.dot()`进行高效矩阵乘法
- Tile大小的选择和优化
- 利用Tensor Core

### 03_fused_attention.py - 融合Attention

Triton最强大的应用场景：

```bash
python 03_fused_attention.py
```

**学习内容**:
- Kernel融合技术
- Flash Attention原理
- Online softmax算法
- 内存访问优化

**性能提升**:
- 内存使用：从O(n²)降到O(n)
- 速度：2-5x加速（取决于序列长度）
- 使训练更长序列成为可能

## Triton核心概念

### 1. Program Hierarchy

```
Grid (所有programs)
  ├── Program 0 (处理数据的一部分)
  ├── Program 1
  ├── ...
  └── Program N
```

每个program：
- 有唯一的ID: `tl.program_id(axis)`
- 处理`BLOCK_SIZE`个元素
- 并行执行

### 2. 内存模型

```
Global Memory (HBM)
       ↕
Shared Memory (SRAM) - Triton自动管理
       ↕
Registers - 每个线程
```

Triton自动优化：
- 内存合并访问
- 共享内存使用
- 寄存器分配

### 3. 基础操作

**加载数据**:
```python
data = tl.load(pointer + offsets, mask=mask, other=0.0)
```

**存储数据**:
```python
tl.store(pointer + offsets, data, mask=mask)
```

**计算操作**:
```python
# Element-wise
result = x + y
result = tl.exp(x)
result = tl.maximum(x, y)

# Reduction
sum_val = tl.sum(x, axis=0)
max_val = tl.max(x, axis=1)

# Matrix multiplication
c = tl.dot(a, b)
```

### 4. Masking

处理边界条件：

```python
# 创建mask
mask = offsets < n

# 使用mask
data = tl.load(ptr + offsets, mask=mask, other=0.0)
tl.store(ptr + offsets, data, mask=mask)
```

### 5. Autotune

自动选择最优配置：

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=8),
        # ... more configs
    ],
    key=['n'],  # 根据这些参数选择配置
)
@triton.jit
def my_kernel(..., BLOCK_SIZE: tl.constexpr):
    ...
```

## 编程模式

### Pattern 1: Element-wise操作

```python
@triton.jit
def elementwise_kernel(x_ptr, y_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    
    x = tl.load(x_ptr + offsets, mask=mask)
    # 计算
    y = my_function(x)
    tl.store(y_ptr + offsets, y, mask=mask)
```

### Pattern 2: Reduction操作

```python
@triton.jit
def reduction_kernel(x_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    
    # 加载一行
    offsets = tl.arange(0, N)
    x = tl.load(x_ptr + pid * N + offsets)
    
    # Reduce
    result = tl.sum(x)
    
    # 存储
    tl.store(y_ptr + pid, result)
```

### Pattern 3: Tiled矩阵操作

```python
@triton.jit
def tiled_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # 初始化累加器
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    # Loop over K
    for k in range(0, K, BLOCK_K):
        a = tl.load(...)  # 加载A的tile
        b = tl.load(...)  # 加载B的tile
        acc += tl.dot(a, b)
    
    # 写回结果
    tl.store(..., acc)
```

## 性能优化技巧

### 1. 选择合适的BLOCK_SIZE

```python
# 太小: 启动开销大，occupancy低
BLOCK_SIZE = 32  # ❌

# 太大: 寄存器/共享内存不足
BLOCK_SIZE = 2048  # ❌

# 通常选择
BLOCK_SIZE = 128, 256, 512, 1024  # ✅
```

### 2. 保证内存合并访问

```python
# ✅ 好: 连续访问
offsets = block_start + tl.arange(0, BLOCK_SIZE)
data = tl.load(ptr + offsets)

# ❌ 差: 跨步访问
offsets = block_start + tl.arange(0, BLOCK_SIZE) * stride
```

### 3. 使用向量化指令

```python
# ✅ 使用tl.dot()而不是手动循环
c = tl.dot(a, b)  # 使用Tensor Core

# ❌ 避免
for i in range(K):
    c += a[:, i] * b[i, :]
```

### 4. Kernel融合

```python
# ❌ 分开的kernels
x = kernel1(input)
y = kernel2(x)
z = kernel3(y)

# ✅ 融合的kernel
z = fused_kernel(input)  # 一次完成所有操作
```

### 5. 使用Autotune

```python
@triton.autotune(
    configs=[
        # 多种配置
        triton.Config({'BLOCK_SIZE': 128}, num_stages=3, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_stages=4, num_warps=8),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def my_kernel(...):
    ...
```

## 常见问题

### Q: Triton一定比PyTorch快吗？

A: 不一定。
- 简单操作（如向量加法）：PyTorch已经很优化
- 复杂操作或融合操作：Triton通常更快
- 需要实际测试和profiling

### Q: 什么时候应该使用Triton？

A: 
1. 需要融合多个操作
2. PyTorch没有对应的操作
3. 需要特定的优化策略
4. 内存受限的场景

### Q: Triton vs CUDA C++？

A: 
- Triton：更简单，80-90%的性能
- CUDA：更复杂，100%的性能潜力
- 对大多数情况，Triton已经足够

### Q: 如何调试Triton kernel？

A: 
```python
# 1. 打印中间值（会很慢）
tl.device_print("value:", x)

# 2. 验证结果
assert torch.allclose(triton_result, pytorch_result)

# 3. 使用小规模输入测试

# 4. 检查编译的IR
compiled = triton.compile(kernel)
print(compiled.asm['ptx'])  # 查看PTX代码
```

### Q: Triton支持哪些GPU？

A: 
- NVIDIA: Compute Capability 7.0+ (V100, T4, A100, H100等)
- AMD: 部分支持（实验性）
- 其他: 暂不支持

## 实用工具

### 性能测试

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],
        x_vals=[128 * i for i in range(2, 100)],
        line_arg='provider',
        line_vals=['triton', 'torch'],
        line_names=['Triton', 'PyTorch'],
        ylabel='GB/s',
        plot_name='performance',
    )
)
def benchmark(size, provider):
    ...
```

### 单元测试

```python
@triton.testing.perf_report(...)
def test_kernel():
    # 生成随机输入
    x = torch.randn(1000, device='cuda')
    
    # Triton实现
    y_triton = my_triton_kernel(x)
    
    # PyTorch参考实现
    y_torch = my_torch_impl(x)
    
    # 验证
    assert torch.allclose(y_triton, y_torch, rtol=1e-5)
```

## 最佳实践

### 开发流程

1. **从简单开始**: 先实现正确的版本
2. **验证正确性**: 与PyTorch对比
3. **性能测试**: 使用benchmark
4. **渐进优化**: 逐步添加优化
5. **Autotune**: 找到最优配置

### 代码组织

```python
# 1. Kernel定义
@triton.jit
def my_kernel(...):
    ...

# 2. Python封装
def my_operation(x, y):
    # 参数检查
    assert x.is_cuda
    
    # 配置grid
    grid = lambda meta: (...)
    
    # 启动kernel
    my_kernel[grid](...)
    
    return output

# 3. 单元测试
def test_my_operation():
    ...
```

## 学习资源

### 官方资源
- [Triton文档](https://triton-lang.org/)
- [Triton教程](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [Triton GitHub](https://github.com/openai/triton)

### 论文
- Flash Attention: [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
- Flash Attention 2: [arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

### 实际应用
- xFormers (Meta)
- Flash Attention (官方实现)
- Many LLM training frameworks

## 练习项目

### 初级
1. 实现各种激活函数 (ReLU, GELU, SiLU)
2. 实现LayerNorm
3. 实现简单的卷积

### 中级
1. 实现Grouped MatMul
2. 实现Fused LayerNorm + Linear
3. 实现Rotary Position Embedding

### 高级
1. 实现完整的Flash Attention（包括backward）
2. 实现Fused MLP (Linear + Activation + Linear)
3. 优化特定模型的瓶颈算子

## 下一步

学完本章后，你应该能够：
- ✅ 编写基础的Triton kernel
- ✅ 理解内存访问优化
- ✅ 实现kernel融合
- ✅ 使用autotune优化性能

现在可以进入：
- **第四章**: 学习CUDA Graph优化kernel启动
- **第五章**: 综合应用所有优化技术
- 或深入研究Flash Attention等高级主题

## 总结

Triton让GPU编程变得accessible：
- 不需要深入了解CUDA
- 自动处理很多底层优化
- 非常适合研究和原型开发
- 在生产环境也有广泛应用

掌握Triton，你就能够为模型实现定制化的高性能算子！
