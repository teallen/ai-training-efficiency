# 第一章：Torch Profiler - 性能分析

PyTorch Profiler是性能优化的第一步，帮助你识别训练过程中的瓶颈。

## 学习目标

- 掌握PyTorch Profiler的基本使用
- 学会识别CPU/GPU性能瓶颈
- 理解内存使用模式
- 使用TensorBoard可视化性能数据
- 在实际训练流程中应用profiler

## 文件说明

### 01_basic_profiler.py - 基础使用

演示最基本的profiler功能：

```bash
python 01_basic_profiler.py
```

**学习内容**:
- 如何创建和使用profiler
- 查看CPU和CUDA时间统计
- 识别热点操作
- 导出Chrome trace文件

**输出**:
- 控制台打印性能统计
- `./profiler_output/basic_trace.json` - 可用Chrome查看

### 02_advanced_profiler.py - 高级功能

演示profiler的高级特性：

```bash
python 02_advanced_profiler.py
```

**学习内容**:
- 使用scheduler周期性收集数据
- 自定义标记（record_function）
- TensorBoard集成
- 栈追踪分析

**输出**:
- `./profiler_output/tensorboard/` - TensorBoard数据

**查看TensorBoard**:
```bash
tensorboard --logdir ./profiler_output/tensorboard
# 然后在浏览器打开 http://localhost:6006
```

### 03_full_training_profile.py - 完整训练流程

在真实训练场景中使用profiler：

```bash
python 03_full_training_profile.py
```

**学习内容**:
- 集成DataLoader的profiling
- 对比不同配置的性能
- 识别训练瓶颈
- 生成性能优化建议

**输出**:
- 两种配置的profiler数据
- 性能对比报告

## 核心概念

### 1. Profiler Activities

```python
torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,  # CPU操作
        torch.profiler.ProfilerActivity.CUDA,  # CUDA kernel
    ]
)
```

### 2. Record Shapes and Memory

```python
torch.profiler.profile(
    record_shapes=True,    # 记录张量形状
    profile_memory=True,   # 追踪内存分配
    with_stack=True,       # 记录Python调用栈
)
```

### 3. Scheduler

控制何时收集数据：

```python
schedule=torch.profiler.schedule(
    skip_first=3,  # 跳过前3个batch（预热）
    wait=2,        # 等待2个batch
    warmup=2,      # 预热2个batch
    active=3,      # 激活收集3个batch
    repeat=2       # 重复2次
)
```

时间线示例：
```
Batch: 1  2  3  4  5  6  7  8  9  10 11 12 13
      [Skip] [W][Wu][A][A][A][W][Wu][A][A][A]
                      ^^^^^ 收集数据
```

### 4. 自定义标记

```python
with torch.profiler.record_function("## my_custom_operation"):
    result = my_operation(input)
```

### 5. TensorBoard集成

```python
on_trace_ready=torch.profiler.tensorboard_trace_handler(output_dir)
```

## 性能分析流程

### Step 1: 收集数据

运行带profiler的训练代码，收集性能数据。

### Step 2: 查看统计

```python
print(prof.key_averages().table(
    sort_by="cuda_time_total",  # 或 "cpu_time_total"
    row_limit=10
))
```

### Step 3: 可视化分析

使用TensorBoard查看详细的时间线和操作分布。

### Step 4: 识别瓶颈

常见瓶颈类型：
- **数据加载**: `DataLoader`相关操作占比高
- **计算瓶颈**: 某些算子耗时过长
- **内存瓶颈**: 频繁的内存分配/释放
- **CPU-GPU同步**: 不必要的同步操作

### Step 5: 针对性优化

根据瓶颈类型采取相应的优化措施。

## 实用技巧

### 技巧1: 使用warmup

始终在profiling前预热模型：

```python
# 预热
for _ in range(5):
    model(dummy_input)
    
# 然后开始profiling
with torch.profiler.profile(...) as prof:
    ...
```

### 技巧2: 合理设置采样间隔

不要对整个训练过程profiling（开销大），使用scheduler周期性采样。

### 技巧3: 关注相对值而非绝对值

Profiler本身有开销，关注各操作的相对耗时占比。

### 技巧4: 结合多个视图

- Table view: 快速识别热点
- Chrome trace: 查看详细时间线
- TensorBoard: 交互式探索

### 技巧5: 对比实验

在优化前后都运行profiler，量化改进效果。

## 常见问题

### Q: Profiler对性能影响大吗？

A: 有一定影响（5-15%），特别是开启`with_stack=True`时。生产环境建议关闭profiler。

### Q: 如何查看Chrome trace？

A: 
1. 在Chrome浏览器打开 `chrome://tracing`
2. 点击"Load"加载`.json`文件
3. 使用WASD键导航，鼠标滚轮缩放

### Q: TensorBoard显示不完整怎么办？

A: 确保使用较新版本的TensorBoard（>=2.4），并检查trace文件是否完整生成。

### Q: 为什么CPU时间和CUDA时间差异很大？

A: 
- CPU时间包括启动kernel的开销
- CUDA时间是实际GPU执行时间
- 如果CPU时间远大于CUDA时间，可能存在CPU-GPU同步瓶颈

## 性能优化检查清单

使用profiler分析后，检查以下几点：

- [ ] GPU利用率是否足够高（>70%）
- [ ] 是否存在不必要的CPU-GPU数据传输
- [ ] DataLoader是否是瓶颈（考虑增加workers）
- [ ] 是否有内存碎片或频繁分配
- [ ] 热点算子是否可以优化（compile/fusion）
- [ ] 是否有过多的小kernel启动

## 下一步

学习完本章后，你应该能够：
- ✅ 熟练使用PyTorch Profiler
- ✅ 识别常见的性能瓶颈
- ✅ 使用TensorBoard分析性能数据
- ✅ 生成有价值的性能报告

现在可以进入：
- **第二章**: 学习使用torch.compile优化模型
- **第三章**: 学习编写Triton自定义kernel
- **第四章**: 学习使用CUDA Graph优化

## 参考资源

- [PyTorch Profiler官方文档](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [PyTorch Profiler Tutorial](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html)
- [性能优化最佳实践](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
