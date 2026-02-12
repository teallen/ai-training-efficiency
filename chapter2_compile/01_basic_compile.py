"""
第二章：Torch Compile - 基础使用

本示例演示torch.compile的基本功能：
1. 最简单的编译用法
2. 编译前后的性能对比
3. 了解编译过程和缓存
4. 验证结果正确性

运行: python 01_basic_compile.py

torch.compile是PyTorch 2.0引入的重要特性，可以显著提升模型性能。
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path
import time

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import SimpleNet, ResNet18
from common.benchmark import benchmarkModel


def simpleExample():
    """最简单的编译示例"""
    print("="*60)
    print("示例1: 最简单的torch.compile使用")
    print("="*60)
    
    # 定义一个简单的函数
    def myFunction(x, y):
        a = torch.sin(x)
        b = torch.cos(y)
        return a + b
    
    # 编译函数
    compiledFunction = torch.compile(myFunction)
    
    # 测试
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.randn(1000, 1000, device='cuda')
    
    # 预热
    for _ in range(3):
        _ = myFunction(x, y)
        _ = compiledFunction(x, y)
    
    torch.cuda.synchronize()
    
    # 测量原始函数
    startTime = time.perf_counter()
    for _ in range(100):
        result1 = myFunction(x, y)
    torch.cuda.synchronize()
    time1 = time.perf_counter() - startTime
    
    # 测量编译后的函数
    startTime = time.perf_counter()
    for _ in range(100):
        result2 = compiledFunction(x, y)
    torch.cuda.synchronize()
    time2 = time.perf_counter() - startTime
    
    print(f"\n原始函数耗时: {time1*1000:.2f} ms")
    print(f"编译后函数耗时: {time2*1000:.2f} ms")
    print(f"加速比: {time1/time2:.2f}x")
    
    # 验证结果正确性
    print(f"\n结果是否相同: {torch.allclose(result1, result2, rtol=1e-5)}")


def modelCompileExample():
    """模型编译示例"""
    print("\n" + "="*60)
    print("示例2: 编译整个模型")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cpu':
        print("警告: 未检测到CUDA，在CPU上编译效果有限")
        return
    
    # 创建模型
    print("\n创建SimpleNet模型...")
    model = SimpleNet(numClasses=10).to(device)
    
    # 编译模型（最简单的方式）
    print("编译模型...")
    compiledModel = torch.compile(model)
    
    # 性能测试
    batchSize = 128
    inputShape = (batchSize, 3, 32, 32)
    
    print(f"\n测试配置:")
    print(f"  批大小: {batchSize}")
    print(f"  输入形状: {inputShape}")
    
    # 基准测试
    print("\n运行基准测试（原始模型）...")
    baselineResult = benchmarkModel(
        model=model,
        inputShape=inputShape,
        device='cuda',
        numWarmup=5,
        numIterations=50,
        modelName="SimpleNet",
        optimizationType="baseline"
    )
    
    print("\n运行基准测试（编译后模型）...")
    compiledResult = benchmarkModel(
        model=compiledModel,
        inputShape=inputShape,
        device='cuda',
        numWarmup=10,  # 编译需要更多预热
        numIterations=50,
        modelName="SimpleNet",
        optimizationType="torch.compile"
    )
    
    # 打印对比结果
    print("\n" + "="*60)
    print("性能对比")
    print("="*60)
    print(f"\n原始模型:")
    print(f"  平均延迟: {baselineResult.avgLatencyMs:.2f} ms")
    print(f"  吞吐量: {baselineResult.throughput:.2f} samples/s")
    print(f"  峰值显存: {baselineResult.peakMemoryMB:.2f} MB")
    
    print(f"\n编译后模型:")
    print(f"  平均延迟: {compiledResult.avgLatencyMs:.2f} ms")
    print(f"  吞吐量: {compiledResult.throughput:.2f} samples/s")
    print(f"  峰值显存: {compiledResult.peakMemoryMB:.2f} MB")
    
    speedup = baselineResult.avgLatencyMs / compiledResult.avgLatencyMs
    print(f"\n加速比: {speedup:.2f}x")
    
    if speedup > 1.1:
        print("✅ 编译带来了显著的性能提升！")
    elif speedup > 0.95:
        print("⚠️  性能提升不明显，可能模型太小或存在其他瓶颈")
    else:
        print("❌ 编译后性能反而下降，可能不适合当前场景")


def largerModelExample():
    """更大模型的编译效果"""
    print("\n" + "="*60)
    print("示例3: 在更大的模型上测试编译效果")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cpu':
        print("跳过此示例（需要CUDA）")
        return
    
    print("\n创建ResNet18模型...")
    model = ResNet18(numClasses=10).to(device)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 编译模型
    print("编译模型...")
    compiledModel = torch.compile(model)
    
    batchSize = 128
    inputShape = (batchSize, 3, 32, 32)
    
    print(f"\n测试配置:")
    print(f"  批大小: {batchSize}")
    
    # 基准测试
    print("\n运行基准测试...")
    
    baselineResult = benchmarkModel(
        model=model,
        inputShape=inputShape,
        device='cuda',
        numWarmup=5,
        numIterations=50,
        modelName="ResNet18",
        optimizationType="baseline"
    )
    
    compiledResult = benchmarkModel(
        model=compiledModel,
        inputShape=inputShape,
        device='cuda',
        numWarmup=10,
        numIterations=50,
        modelName="ResNet18",
        optimizationType="torch.compile"
    )
    
    # 结果对比
    print("\n" + "="*60)
    print("ResNet18 性能对比")
    print("="*60)
    
    speedup = baselineResult.avgLatencyMs / compiledResult.avgLatencyMs
    throughputGain = (compiledResult.throughput - baselineResult.throughput) / baselineResult.throughput * 100
    
    print(f"\n{'指标':<20} {'原始':<15} {'编译后':<15} {'提升'}")
    print(f"{'-'*60}")
    print(f"{'延迟(ms)':<20} {baselineResult.avgLatencyMs:<15.2f} "
          f"{compiledResult.avgLatencyMs:<15.2f} {speedup:.2f}x")
    print(f"{'吞吐量(s/s)':<20} {baselineResult.throughput:<15.2f} "
          f"{compiledResult.throughput:<15.2f} +{throughputGain:.1f}%")
    print(f"{'显存(MB)':<20} {baselineResult.peakMemoryMB:<15.2f} "
          f"{compiledResult.peakMemoryMB:<15.2f}")


def main():
    print("="*70)
    print("Torch Compile 基础使用教程")
    print("="*70)
    print("""
torch.compile 是 PyTorch 2.0+ 的核心特性，它能够：
1. 自动优化模型的计算图
2. 融合多个操作减少kernel启动开销
3. 生成更高效的CUDA代码
4. 在大多数情况下获得1.3-2x的加速

使用方法非常简单：
    compiled_model = torch.compile(model)
    
让我们通过几个示例来学习！
    """)
    
    if not torch.cuda.is_available():
        print("\n⚠️  警告: 未检测到CUDA设备")
        print("torch.compile在CPU上效果有限，建议在GPU上运行")
        response = input("\n是否继续? (y/n): ")
        if response.lower() != 'y':
            return
    
    # 运行示例
    simpleExample()
    modelCompileExample()
    largerModelExample()
    
    # 总结
    print("\n" + "="*70)
    print("关键要点总结")
    print("="*70)
    print("""
✅ 使用torch.compile的好处:
  1. 显著的性能提升（通常1.3-2x）
  2. 使用简单，只需一行代码
  3. 不改变模型行为，结果完全一致
  4. 自动优化，无需手动调优

⚠️  注意事项:
  1. 首次运行需要编译时间（几秒到几分钟）
  2. 编译结果会被缓存，后续运行更快
  3. 动态shape可能导致重编译
  4. 某些操作可能不支持编译（会自动fallback）

📊 性能提升预期:
  - 小模型 (~1MB): 1.1-1.3x
  - 中型模型 (~10MB): 1.3-1.8x  
  - 大模型 (>50MB): 1.5-2.5x
  - Transformer模型: 1.5-3x（效果最明显）

🔍 何时使用:
  ✓ 生产环境推理
  ✓ 训练循环（forward+backward都会被优化）
  ✓ 固定shape的场景
  ✓ 计算密集型模型
  
  ✗ 快速原型开发（编译时间长）
  ✗ 高度动态的控制流
  ✗ 频繁改变输入shape

📚 下一步:
  - 02_compile_modes.py: 学习不同的编译模式
  - 03_compile_backends.py: 学习不同的编译backend
    """)


if __name__ == "__main__":
    main()
