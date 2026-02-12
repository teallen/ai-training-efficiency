"""
第二章：Torch Compile - Backend选择

本示例演示torch.compile的不同backend：
1. inductor: 默认backend，基于TorchInductor
2. cudagraphs: 使用CUDA Graph优化
3. 其他backends的介绍

运行: python 03_compile_backends.py
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import SimpleNet, ResNet18
from common.benchmark import benchmarkModel, compareOptimizations, printComparison


def explainBackends():
    """解释不同的backend"""
    print("="*70)
    print("Torch Compile Backend 详解")
    print("="*70)
    print("""
torch.compile 支持多种backend，每种有不同的优化策略:

1. 【inductor】（默认）
   - PyTorch 2.0+的官方backend
   - 基于TorchInductor和Triton
   - 支持CPU和CUDA
   - 自动进行算子融合和内存优化
   - 生成高效的Triton或C++代码
   
   使用: torch.compile(model)
   或: torch.compile(model, backend="inductor")

2. 【cudagraphs】
   - 使用CUDA Graph捕获和重放
   - 适合固定shape的场景
   - 减少kernel启动开销
   - 内存使用固定
   
   使用: torch.compile(model, backend="cudagraphs")
   注意: 不支持动态shape和某些动态控制流

3. 【aot_eager】
   - Ahead-Of-Time编译，但使用eager执行
   - 主要用于调试和测试
   - 不会带来性能提升
   
   使用: torch.compile(model, backend="aot_eager")

4. 【其他backends】
   - onnxrt: 使用ONNX Runtime
   - tensorrt: 使用NVIDIA TensorRT（需要单独安装）
   - ipex: Intel扩展（CPU优化）

💡 选择建议:
  - 大多数情况: inductor（默认）
  - 固定shape推理: cudagraphs
  - 调试编译问题: aot_eager
  - 特定硬件: 对应的专用backend
    """)


def compareBackends(modelName: str = "SimpleNet", batchSize: int = 128):
    """对比不同backend的性能"""
    print(f"\n{'='*70}")
    print(f"对比不同Backend - {modelName} (batch_size={batchSize})")
    print(f"{'='*70}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cpu':
        print("警告: 某些backend仅支持CUDA")
        return None
    
    # 创建模型工厂
    def createModel():
        if modelName == "SimpleNet":
            return SimpleNet(numClasses=10)
        elif modelName == "ResNet18":
            return ResNet18(numClasses=10)
        else:
            raise ValueError(f"Unknown model: {modelName}")
    
    inputShape = (batchSize, 3, 32, 32)
    
    # 定义不同的backend配置
    optimizations = {
        "baseline": lambda m: m,
        "inductor": lambda m: torch.compile(m, backend="inductor"),
        "inductor+max-autotune": lambda m: torch.compile(
            m, backend="inductor", mode="max-autotune"
        ),
    }
    
    # 尝试添加cudagraphs backend
    try:
        optimizations["cudagraphs"] = lambda m: torch.compile(m, backend="cudagraphs")
    except Exception as e:
        print(f"注意: cudagraphs backend不可用: {e}")
    
    print(f"\n将测试以下配置:")
    for name in optimizations.keys():
        print(f"  - {name}")
    
    # 运行对比测试
    results = compareOptimizations(
        modelFactory=createModel,
        inputShape=inputShape,
        optimizations=optimizations,
        device='cuda',
        numWarmup=10,
        numIterations=50,
        modelName=modelName,
    )
    
    return results


def testDynamicShapes():
    """测试动态shape的处理"""
    print("\n" + "="*70)
    print("测试动态Shape支持")
    print("="*70)
    print("""
某些backend（如cudagraphs）不支持动态shape。
让我们测试inductor如何处理动态shape。
    """)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("跳过此测试（需要CUDA）")
        return
    
    model = SimpleNet(numClasses=10).to(device)
    
    # 编译模型
    print("\n1. 使用默认设置编译（会根据每个shape重编译）...")
    compiledModel = torch.compile(model)
    
    # 测试不同的batch size
    batchSizes = [32, 64, 128, 32]  # 注意最后一个重复
    
    print("\n2. 测试不同的batch sizes...")
    for i, bs in enumerate(batchSizes):
        x = torch.randn(bs, 3, 32, 32, device=device)
        
        # 第一次运行会触发编译
        with torch.no_grad():
            output = compiledModel(x)
        
        print(f"   Batch {i+1}: size={bs}, output shape={output.shape}")
        if i > 0 and bs != batchSizes[i-1]:
            print(f"      → 形状变化，可能触发重编译")
        elif i > 0 and bs == batchSizes[i-1]:
            print(f"      → 形状相同，使用缓存的编译结果")
    
    # 使用dynamic=True
    print("\n3. 使用 dynamic=True 编译...")
    print("   这允许一定范围内的shape变化而不重编译")
    
    dynamicModel = torch.compile(model, dynamic=True)
    
    print("\n4. 再次测试不同的batch sizes...")
    for i, bs in enumerate(batchSizes):
        x = torch.randn(bs, 3, 32, 32, device=device)
        
        with torch.no_grad():
            output = dynamicModel(x)
        
        print(f"   Batch {i+1}: size={bs}, output shape={output.shape}")
    
    print("""
💡 动态Shape建议:
  - 如果shape固定: 不使用dynamic（性能最优）
  - 如果shape经常变化: 使用dynamic=True（避免频繁重编译）
  - 注意: dynamic=True可能牺牲一些性能换取灵活性
    """)


def demonstrateFullgraphOption():
    """演示fullgraph选项"""
    print("\n" + "="*70)
    print("演示fullgraph选项")
    print("="*70)
    print("""
fullgraph=True 要求整个模型被编译为一个图，不允许graph breaks。
如果存在不支持的操作，编译会失败而不是fallback。
    """)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("跳过此测试（需要CUDA）")
        return
    
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 10)
        
        def forward(self, x):
            x = self.fc(x)
            return x
    
    model = SimpleModel().to(device)
    x = torch.randn(5, 10, device=device)
    
    # 默认编译（允许graph breaks）
    print("\n1. 默认编译（允许graph breaks）...")
    try:
        compiledModel = torch.compile(model)
        with torch.no_grad():
            output = compiledModel(x)
        print("   ✓ 编译成功")
    except Exception as e:
        print(f"   ✗ 编译失败: {e}")
    
    # 使用fullgraph=True
    print("\n2. 使用 fullgraph=True...")
    try:
        fullgraphModel = torch.compile(model, fullgraph=True)
        with torch.no_grad():
            output = fullgraphModel(x)
        print("   ✓ 编译成功（整个模型为单一图）")
    except Exception as e:
        print(f"   ✗ 编译失败: {e}")
    
    print("""
💡 fullgraph建议:
  - 开发阶段: 不使用（允许部分编译）
  - 生产环境: 考虑使用（确保最优性能）
  - 调试: 使用fullgraph=True可以找出不支持的操作
    """)


def demonstrateDisable():
    """演示如何禁用编译"""
    print("\n" + "="*70)
    print("禁用和控制编译")
    print("="*70)
    print("""
有时我们需要临时禁用编译（如调试）。
torch提供了几种方式来控制编译行为。
    """)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleNet(numClasses=10).to(device)
    compiledModel = torch.compile(model)
    
    x = torch.randn(4, 3, 32, 32, device=device)
    
    # 正常运行（编译版本）
    print("\n1. 正常运行编译后的模型...")
    with torch.no_grad():
        output1 = compiledModel(x)
    print(f"   输出形状: {output1.shape}")
    
    # 临时禁用编译
    print("\n2. 使用 torch._dynamo.disable 装饰器...")
    
    @torch._dynamo.disable
    def runWithoutCompile(model, x):
        return model(x)
    
    with torch.no_grad():
        output2 = runWithoutCompile(compiledModel, x)
    print(f"   输出形状: {output2.shape}")
    print("   （此次运行不使用编译优化）")
    
    # 重置编译状态
    print("\n3. 清除编译缓存...")
    torch._dynamo.reset()
    print("   ✓ 编译缓存已清除")
    
    print("""
💡 编译控制:
  - torch._dynamo.disable: 禁用特定函数的编译
  - torch._dynamo.reset(): 清除编译缓存
  - torch._dynamo.config.verbose=True: 查看详细编译信息
  - TORCH_COMPILE_DEBUG=1: 环境变量开启调试
    """)


def main():
    explainBackends()
    
    if not torch.cuda.is_available():
        print("\n❌ 未检测到CUDA设备，无法运行完整测试")
        return
    
    # 对比不同backend
    print("\n" + "="*70)
    print("实验1: Backend性能对比 - SimpleNet")
    print("="*70)
    resultsSimple = compareBackends("SimpleNet", batchSize=128)
    
    if resultsSimple:
        printComparison(resultsSimple, baseline="baseline")
    
    # 对比ResNet18
    print("\n" + "="*70)
    print("实验2: Backend性能对比 - ResNet18")
    print("="*70)
    resultsResNet = compareBackends("ResNet18", batchSize=128)
    
    if resultsResNet:
        printComparison(resultsResNet, baseline="baseline")
    
    # 测试动态shape
    testDynamicShapes()
    
    # 演示其他选项
    demonstrateFullgraphOption()
    demonstrateDisable()
    
    # 总结
    print("\n" + "="*70)
    print("关键要点总结")
    print("="*70)
    print("""
📊 Backend对比总结:

1. **inductor (默认)**:
   ✓ 最通用，支持CPU和CUDA
   ✓ 自动优化和算子融合
   ✓ 持续改进中
   ✓ 支持动态shape
   - 推荐在大多数情况下使用

2. **cudagraphs**:
   ✓ 减少kernel启动开销
   ✓ 适合固定shape的推理
   ✗ 不支持动态shape
   ✗ 不支持某些动态操作
   - 适合生产环境的固定shape推理

3. **组合使用**:
   inductor + max-autotune 模式
   = 最佳性能（但编译时间长）

🎯 实用配置建议:

开发和训练:
```python
model = torch.compile(model)  # 使用默认inductor
```

生产推理（固定shape）:
```python
model = torch.compile(model, backend="cudagraphs")
# 或
model = torch.compile(model, mode="max-autotune")
```

动态shape场景:
```python
model = torch.compile(model, dynamic=True)
```

调试编译问题:
```python
model = torch.compile(model, backend="aot_eager", fullgraph=True)
```

⚠️  常见问题:

1. **Graph breaks**:
   - Python print语句
   - 动态控制流（if/for基于Tensor值）
   - 某些不支持的操作
   
   解决: 使用 torch._dynamo.explain() 查看break原因

2. **编译缓存**:
   - 位置: ~/.triton/cache
   - 清除: torch._dynamo.reset()
   - 监控: 编译时间异常增加可能需要清缓存

3. **性能回退**:
   - 检查是否有过多的graph breaks
   - 验证是否真的使用了编译版本
   - 对比预热后的性能

📈 性能提升预期:

模型类型             | inductor | cudagraphs | 备注
--------------------|----------|------------|-----
小型CNN             | 1.2-1.5x | 1.3-1.6x  | 小batch效果好
ResNet/VGG          | 1.4-1.8x | 1.5-2.0x  |
Transformer         | 1.8-2.5x | 2.0-3.0x  | 最佳场景
RNN/LSTM            | 1.1-1.3x | -         | 动态特性限制

🔍 调试技巧:

查看编译信息:
```python
import torch._dynamo as dynamo
dynamo.config.verbose = True
dynamo.config.log_level = logging.DEBUG
```

查看graph breaks:
```python
explanation = torch._dynamo.explain(model)(input)
print(explanation)
```

环境变量:
```bash
TORCH_COMPILE_DEBUG=1 python script.py
TORCH_LOGS="+dynamo" python script.py
```

📚 下一步:
  - 第三章: 学习Triton编写自定义kernel
  - 第四章: 深入学习CUDA Graph的使用
  - 结合profiler分析编译效果
    """)


if __name__ == "__main__":
    main()
