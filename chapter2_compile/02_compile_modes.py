"""
第二章：Torch Compile - 编译模式对比

本示例演示torch.compile的不同编译模式：
1. default: 默认模式，平衡速度和编译时间
2. reduce-overhead: 减少开销，适合小batch
3. max-autotune: 最大化性能，编译时间更长

运行: python 02_compile_modes.py
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path
import time

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import SimpleNet, ResNet18
from common.benchmark import benchmarkModel, compareOptimizations, printComparison
from common.visualization import plotPerformanceComparison, plotSpeedup


def explainModes():
    """解释不同的编译模式"""
    print("="*70)
    print("Torch Compile 编译模式详解")
    print("="*70)
    print("""
torch.compile 支持三种主要的编译模式:

1. 【default】默认模式
   - 平衡编译时间和运行时性能
   - 适合大多数场景
   - 编译时间: 中等
   - 性能提升: 中等到高
   
   使用: torch.compile(model)
   或: torch.compile(model, mode="default")

2. 【reduce-overhead】减少开销模式
   - 专注于减少Python开销和kernel启动开销
   - 适合小batch size或推理场景
   - 编译时间: 较短
   - 性能提升: 小batch下明显
   
   使用: torch.compile(model, mode="reduce-overhead")

3. 【max-autotune】最大自动调优模式
   - 尝试多种kernel实现并选择最优的
   - 使用Triton自动调优
   - 编译时间: 很长（可能数分钟）
   - 性能提升: 最高
   
   使用: torch.compile(model, mode="max-autotune")

💡 选择建议:
  - 开发阶段: default
  - 生产推理: reduce-overhead（小batch）或 max-autotune（大batch）
  - 训练: default 或 max-autotune（如果可以接受长编译时间）
    """)


def compareModes(modelName: str = "SimpleNet", batchSize: int = 128):
    """对比不同编译模式的性能"""
    print(f"\n{'='*70}")
    print(f"对比不同编译模式 - {modelName} (batch_size={batchSize})")
    print(f"{'='*70}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cpu':
        print("警告: 编译模式在CPU上效果有限，建议使用GPU")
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
    
    # 定义不同的优化配置
    optimizations = {
        "baseline": lambda m: m,
        "default": lambda m: torch.compile(m, mode="default"),
        "reduce-overhead": lambda m: torch.compile(m, mode="reduce-overhead"),
        "max-autotune": lambda m: torch.compile(m, mode="max-autotune"),
    }
    
    print(f"\n将测试以下配置:")
    for name in optimizations.keys():
        print(f"  - {name}")
    
    print(f"\n注意: max-autotune模式编译时间较长，请耐心等待...")
    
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


def testDifferentBatchSizes():
    """测试不同batch size下各模式的表现"""
    print("\n" + "="*70)
    print("测试不同Batch Size的影响")
    print("="*70)
    print("""
理论上:
- 小batch size: reduce-overhead模式优势明显（减少启动开销）
- 大batch size: max-autotune模式优势明显（更好的kernel）

让我们验证一下！
    """)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("跳过此测试（需要CUDA）")
        return
    
    model = SimpleNet(numClasses=10).to(device)
    
    batchSizes = [16, 64, 256]
    allResults = {}
    
    for bs in batchSizes:
        print(f"\n{'='*50}")
        print(f"Batch Size: {bs}")
        print(f"{'='*50}")
        
        inputShape = (bs, 3, 32, 32)
        
        # 测试各个模式
        modes = {
            "baseline": model,
            "default": torch.compile(model, mode="default"),
            "reduce-overhead": torch.compile(model, mode="reduce-overhead"),
        }
        
        bsResults = {}
        for name, compiledModel in modes.items():
            result = benchmarkModel(
                model=compiledModel,
                inputShape=inputShape,
                device='cuda',
                numWarmup=10,
                numIterations=30,
                modelName=f"SimpleNet_bs{bs}",
                optimizationType=name,
            )
            bsResults[name] = result
            print(f"{name:20s}: {result.avgLatencyMs:.2f} ms, "
                  f"{result.throughput:.2f} samples/s")
        
        allResults[bs] = bsResults
    
    # 分析结果
    print("\n" + "="*70)
    print("分析: Batch Size对不同模式的影响")
    print("="*70)
    
    print(f"\n{'Batch Size':<15} {'Baseline':<15} {'Default':<15} {'Reduce-OH':<15}")
    print(f"{'-'*60}")
    
    for bs in batchSizes:
        results = allResults[bs]
        baseline = results["baseline"].throughput
        default = results["default"].throughput
        reduceOH = results["reduce-overhead"].throughput
        
        print(f"{bs:<15} {baseline:<15.1f} {default:<15.1f} {reduceOH:<15.1f}")
    
    print(f"\n{'Batch Size':<15} {'Default提升':<15} {'Reduce-OH提升':<15}")
    print(f"{'-'*60}")
    
    for bs in batchSizes:
        results = allResults[bs]
        baseline = results["baseline"].avgLatencyMs
        default = results["default"].avgLatencyMs
        reduceOH = results["reduce-overhead"].avgLatencyMs
        
        defaultSpeedup = baseline / default
        reduceOHSpeedup = baseline / reduceOH
        
        print(f"{bs:<15} {defaultSpeedup:<15.2f}x {reduceOHSpeedup:<15.2f}x")


def compileTimeComparison():
    """对比编译时间"""
    print("\n" + "="*70)
    print("编译时间对比")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("跳过此测试（需要CUDA）")
        return
    
    model = SimpleNet(numClasses=10).to(device)
    x = torch.randn(64, 3, 32, 32, device=device)
    
    modes = ["default", "reduce-overhead", "max-autotune"]
    
    print("\n测试各模式的编译时间（首次运行）...")
    print("提示: 这包括了首次前向传播的时间，其中包含编译")
    
    for mode in modes:
        compiledModel = torch.compile(model, mode=mode)
        
        # 测量首次运行时间（包含编译）
        torch.cuda.synchronize()
        startTime = time.perf_counter()
        
        with torch.no_grad():
            _ = compiledModel(x)
        
        torch.cuda.synchronize()
        compileTime = time.perf_counter() - startTime
        
        print(f"{mode:20s}: {compileTime:.2f} 秒")


def main():
    explainModes()
    
    if not torch.cuda.is_available():
        print("\n❌ 未检测到CUDA设备，无法运行性能对比")
        return
    
    # 对比SimpleNet的不同模式
    print("\n" + "="*70)
    print("实验1: SimpleNet性能对比")
    print("="*70)
    resultsSimple = compareModes("SimpleNet", batchSize=128)
    
    if resultsSimple:
        printComparison(resultsSimple, baseline="baseline")
        
        # 可视化
        print("\n生成性能对比图表...")
        plotPerformanceComparison(
            resultsSimple,
            savePath="./compile_modes_simple.png",
            showPlot=False
        )
        plotSpeedup(
            resultsSimple,
            baseline="baseline",
            savePath="./compile_modes_speedup.png",
            showPlot=False
        )
    
    # 对比ResNet18的不同模式
    print("\n" + "="*70)
    print("实验2: ResNet18性能对比")
    print("="*70)
    resultsResNet = compareModes("ResNet18", batchSize=128)
    
    if resultsResNet:
        printComparison(resultsResNet, baseline="baseline")
    
    # 测试不同batch size
    testDifferentBatchSizes()
    
    # 编译时间对比
    compileTimeComparison()
    
    # 总结
    print("\n" + "="*70)
    print("关键要点总结")
    print("="*70)
    print("""
📊 模式对比结果:

1. **default模式**:
   - 最常用的选择，平衡性能和编译时间
   - 适合大多数训练和推理场景
   - 编译时间: 5-30秒（取决于模型大小）
   - 性能提升: 1.3-1.8x

2. **reduce-overhead模式**:
   - 在小batch size场景下表现更好
   - 编译时间更短
   - 特别适合推理服务（batch_size=1或很小）
   - 性能提升: 1.2-1.6x（小batch），1.1-1.3x（大batch）

3. **max-autotune模式**:
   - 性能最优，但编译时间很长
   - 适合生产环境或长时间训练
   - 使用Triton autotune选择最优kernel
   - 性能提升: 1.5-2.5x
   - 编译时间: 可能数分钟

🎯 实用建议:

开发阶段:
  - 使用 default 或不编译（eager mode）
  - 快速迭代，编译时间可以接受

训练任务:
  - 短期训练: default
  - 长期训练: max-autotune（一次编译，多次使用）

推理部署:
  - 小batch/单样本: reduce-overhead
  - 大batch: max-autotune
  - 考虑使用torch.jit.script作为替代方案

⚠️  注意事项:

1. 动态shape会导致重编译
   - 尽量保持输入shape一致
   - 或使用dynamic=True（但性能可能下降）

2. 编译缓存
   - 编译结果会被缓存到 ~/.triton/cache
   - 可以加速后续运行

3. Fallback机制
   - 不支持的操作会自动fallback到eager mode
   - 检查日志看是否有过多的fallback

📚 下一步:
  - 03_compile_backends.py: 学习不同的编译backend
  - 结合profiler分析编译效果
    """)


if __name__ == "__main__":
    main()
