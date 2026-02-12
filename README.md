# PyTorch训练优化技术教学项目

这是一个全面的PyTorch训练优化技术教学项目，涵盖四大核心优化技术：
- **Torch Profiler**: 性能分析和瓶颈识别
- **Torch Compile**: 模型编译加速
- **Triton**: 自定义CUDA Kernel
- **CUDA Graph**: 执行图优化

## 环境要求

- **Python**: 3.8+
- **CUDA**: 12.4 (根据您的环境)
- **GPU**: NVIDIA GPU with Compute Capability 7.0+
- **操作系统**: Linux (推荐)

## 安装

```bash
# 克隆项目
git clone <your-repo-url>
cd ai-training-efficiency

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或者 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

## 项目结构

```
ai-training-efficiency/
├── requirements.txt                    # 项目依赖
├── README.md                          # 项目总览
├── chapter1_profiler/                 # 第一章：性能分析
│   ├── 01_basic_profiler.py          # 基础profiler使用
│   ├── 02_advanced_profiler.py       # 高级profiler功能
│   ├── 03_full_training_profile.py   # 完整训练流程profiling
│   └── README.md
├── chapter2_compile/                  # 第二章：模型编译
│   ├── 01_basic_compile.py           # 基础compile使用
│   ├── 02_compile_modes.py           # 不同编译模式对比
│   ├── 03_compile_backends.py        # 不同backend对比
│   └── README.md
├── chapter3_triton/                   # 第三章：Triton自定义kernel
│   ├── 01_vector_add.py              # 简单向量加法
│   ├── 02_matrix_mul.py              # 矩阵乘法优化
│   ├── 03_fused_attention.py         # 融合attention算子
│   └── README.md
├── chapter4_cuda_graph/               # 第四章：CUDA Graph
│   ├── 01_basic_cuda_graph.py        # 基础CUDA Graph
│   ├── 02_training_with_graph.py     # 训练中使用CUDA Graph
│   ├── 03_dynamic_cuda_graph.py      # 动态CUDA Graph
│   └── README.md
├── chapter5_integration/              # 第五章：综合实战
│   ├── train.py                       # 完整训练脚本
│   ├── model.py                       # 模型定义
│   ├── dataset.py                     # 数据集处理
│   ├── utils.py                       # 工具函数
│   └── README.md
└── common/                            # 公共工具
    ├── __init__.py
    ├── models.py                      # 通用模型
    ├── benchmark.py                   # 性能测试工具
    └── visualization.py               # 可视化工具
```

## 学习路径

### 第一章：Torch Profiler（性能分析）

学习如何使用PyTorch Profiler识别训练瓶颈：
- 基础CPU/GPU时间分析
- 内存使用追踪
- TensorBoard集成
- 识别热点函数和优化机会

```bash
cd chapter1_profiler
python 01_basic_profiler.py
python 02_advanced_profiler.py
python 03_full_training_profile.py
```

### 第二章：Torch Compile（模型编译）

学习如何使用torch.compile加速模型：
- 基础编译优化
- 不同编译模式对比（default/reduce-overhead/max-autotune）
- Backend选择和性能影响

```bash
cd chapter2_compile
python 01_basic_compile.py
python 02_compile_modes.py
python 03_compile_backends.py
```

### 第三章：Triton（自定义CUDA Kernel）

学习如何编写高性能的自定义算子：
- Triton编程模型基础
- 实现高性能矩阵乘法
- Kernel融合和Flash Attention

```bash
cd chapter3_triton
python 01_vector_add.py
python 02_matrix_mul.py
python 03_fused_attention.py
```

### 第四章：CUDA Graph（执行图优化）

学习如何使用CUDA Graph减少kernel启动开销：
- 基础图捕获和重放
- 训练循环优化
- 处理动态shape

```bash
cd chapter4_cuda_graph
python 01_basic_cuda_graph.py
python 02_training_with_graph.py
python 03_dynamic_cuda_graph.py
```

### 第五章：综合实战

将所有优化技术应用到实际项目：
- 完整的图像分类训练流程
- 组合使用多种优化技术
- 性能对比和分析

```bash
cd chapter5_integration
python train.py --help
python train.py --use-compile --use-profiler --dataset cifar10
```

## 性能对比

每个章节都包含详细的性能对比数据，展示优化前后的：
- **吞吐量提升**: samples/sec
- **延迟降低**: ms per iteration
- **内存节省**: GB memory usage
- **GPU利用率**: %

## 最佳实践

1. **先分析再优化**: 使用Profiler找到真正的瓶颈
2. **增量优化**: 一次应用一种优化技术，测量效果
3. **注意权衡**: 某些优化可能增加内存使用或降低灵活性
4. **验证正确性**: 优化后务必验证模型输出的正确性

## 常见问题

### Q: 为什么torch.compile没有加速？
A: 可能原因：
- 模型太小，编译开销大于收益
- 存在动态shape，导致频繁重编译
- 某些算子不支持编译优化

### Q: CUDA Graph适用于什么场景？
A: CUDA Graph适合：
- 固定的计算图和输入shape
- 小batch size场景（kernel启动开销显著）
- 推理场景

不适合：
- 训练中有条件分支
- 动态shape的场景
- 需要频繁的CPU-GPU同步

### Q: 什么时候需要写Triton kernel？
A: 当需要：
- 融合多个操作以减少内存访问
- 实现PyTorch没有的自定义算子
- 针对特定硬件进行极致优化

## 参考资源

- [PyTorch Profiler文档](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Torch Compile教程](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
- [Triton语言文档](https://triton-lang.org/)
- [CUDA Graph编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License
