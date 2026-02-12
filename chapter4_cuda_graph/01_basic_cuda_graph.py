"""
第四章：CUDA Graph - 基础使用

本示例演示CUDA Graph的基本功能：
1. 理解CUDA Graph的概念
2. 捕获和重放计算图
3. 对比使用前后的性能
4. 了解CUDA Graph的限制

运行: python 01_basic_cuda_graph.py

CUDA Graph可以显著减少kernel启动开销，特别适合小batch推理场景。
"""

import torch
import torch.nn as nn
import time
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import SimpleNet


def naiveForward(model, x, numIterations=100):
    """标准的前向传播（无CUDA Graph）"""
    with torch.no_grad():
        for _ in range(numIterations):
            _ = model(x)


def cudaGraphForward(model, x, numIterations=100):
    """使用CUDA Graph的前向传播"""
    with torch.no_grad():
        # 预热：让模型在实际输入上运行一次
        _ = model(x)
        
        # 创建CUDA Graph
        graph = torch.cuda.CUDAGraph()
        
        # 捕获阶段：记录所有CUDA操作
        with torch.cuda.graph(graph):
            output = model(x)
        
        # 重放阶段：高效地重复执行
        for _ in range(numIterations):
            graph.replay()
    
    return output


def demonstrateBasicUsage():
    """演示CUDA Graph基础用法"""
    print("="*70)
    print("CUDA Graph 基础用法演示")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备，CUDA Graph需要GPU")
        return
    
    print("""
CUDA Graph的核心思想:
1. **捕获 (Capture)**: 记录一系列CUDA操作
2. **重放 (Replay)**: 高效地重复执行这些操作

好处:
- 减少CPU-GPU通信开销
- 减少kernel启动开销
- 提高小batch场景的吞吐量
    """)
    
    # 创建简单的计算
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.randn(1000, 1000, device='cuda')
    
    print("\n1. 标准PyTorch计算（无CUDA Graph）...")
    
    # 标准方式
    torch.cuda.synchronize()
    startTime = time.perf_counter()
    
    for _ in range(100):
        z = x + y
        z = z * 2
        z = torch.relu(z)
    
    torch.cuda.synchronize()
    standardTime = time.perf_counter() - startTime
    
    print(f"   耗时: {standardTime*1000:.2f} ms")
    
    print("\n2. 使用CUDA Graph...")
    
    # CUDA Graph方式
    # 步骤1: 预热
    z = x + y
    z = z * 2
    z_standard = torch.relu(z)
    
    # 步骤2: 创建graph并捕获
    graph = torch.cuda.CUDAGraph()
    
    with torch.cuda.graph(graph):
        z = x + y
        z = z * 2
        z = torch.relu(z)
    
    # 步骤3: 重放
    torch.cuda.synchronize()
    startTime = time.perf_counter()
    
    for _ in range(100):
        graph.replay()
    
    torch.cuda.synchronize()
    graphTime = time.perf_counter() - startTime
    
    print(f"   耗时: {graphTime*1000:.2f} ms")
    
    # 结果对比
    speedup = standardTime / graphTime
    print(f"\n加速比: {speedup:.2f}x")
    
    # 验证结果正确性
    isCorrect = torch.allclose(z_standard, z, rtol=1e-5)
    print(f"结果是否一致: {isCorrect}")
    
    print("""
💡 为什么CUDA Graph更快？
- 标准方式：每个操作都需要从CPU启动kernel
  - CPU发送命令 → GPU执行 → 重复
  - 每次启动都有开销（~5-10微秒）
  
- CUDA Graph：一次启动，多次重放
  - CPU发送整个graph → GPU执行所有操作
  - 启动开销只有一次
  - 对于小batch/简单操作效果显著
    """)


def compareModelPerformance():
    """对比模型推理性能"""
    print("\n" + "="*70)
    print("模型推理性能对比")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    device = 'cuda'
    model = SimpleNet(numClasses=10).to(device)
    model.eval()
    
    # 测试不同的batch size
    batchSizes = [1, 4, 16, 64]
    
    print(f"\n{'Batch Size':<12} {'Standard(ms)':<15} {'CUDA Graph(ms)':<15} {'加速比'}")
    print(f"{'-'*60}")
    
    for batchSize in batchSizes:
        x = torch.randn(batchSize, 3, 32, 32, device=device)
        
        # 标准方式
        torch.cuda.synchronize()
        with torch.no_grad():
            # 预热
            for _ in range(10):
                _ = model(x)
            
            torch.cuda.synchronize()
            startTime = time.perf_counter()
            
            for _ in range(100):
                _ = model(x)
            
            torch.cuda.synchronize()
            standardTime = (time.perf_counter() - startTime) * 1000
        
        # CUDA Graph方式
        with torch.no_grad():
            # 预热
            _ = model(x)
            
            # 捕获graph
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = model(x)
            
            # 性能测试
            torch.cuda.synchronize()
            startTime = time.perf_counter()
            
            for _ in range(100):
                graph.replay()
            
            torch.cuda.synchronize()
            graphTime = (time.perf_counter() - startTime) * 1000
        
        speedup = standardTime / graphTime
        print(f"{batchSize:<12} {standardTime:<15.2f} {graphTime:<15.2f} {speedup:.2f}x")
    
    print("""
📊 观察:
- Batch size越小，CUDA Graph的优势越明显
- 小batch推理是最佳应用场景
- 大batch时，计算时间占主导，启动开销相对较小
    """)


def demonstrateLimitations():
    """演示CUDA Graph的限制"""
    print("\n" + "="*70)
    print("CUDA Graph的限制和注意事项")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
CUDA Graph有一些重要的限制：
    """)
    
    # 限制1: 固定的内存地址
    print("\n1. 内存地址必须固定")
    print("   ❌ 每次使用不同的tensor会失败")
    print("   ✅ 重用同一个tensor的内存")
    
    x = torch.randn(100, 100, device='cuda')
    model = nn.Linear(100, 100).cuda()
    
    # 正确的做法：重用tensor
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model(x)
    
    # 可以修改x的值（但不能改变x本身）
    x.fill_(1.0)
    graph.replay()  # ✓ 成功
    
    print("   ✓ 修改tensor的值：可以")
    
    # 限制2: 不能改变tensor的形状
    print("\n2. Tensor形状必须固定")
    print("   ❌ 不同shape会失败")
    print("   ✅ 必须使用相同的shape")
    
    # 限制3: CPU同步操作
    print("\n3. 不能包含CPU-GPU同步操作")
    print("   ❌ 不能有: .item(), .cpu(), print(tensor)等")
    print("   ✅ 纯GPU操作")
    
    # 限制4: 动态控制流
    print("\n4. 控制流必须是静态的")
    print("   ❌ 不能基于tensor值做if/while")
    print("   ✅ 控制流必须在捕获时确定")
    
    print("""
💡 最佳实践:
1. 用于推理而不是训练（训练有更多动态性）
2. 固定batch size
3. 避免动态控制流
4. 在捕获前充分预热
5. 重用graph而不是每次都捕获
    """)


def demonstrateMemoryReuse():
    """演示如何重用CUDA Graph"""
    print("\n" + "="*70)
    print("重用CUDA Graph")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
正确的做法是创建一次graph，然后重复使用：
    """)
    
    model = SimpleNet(numClasses=10).cuda()
    model.eval()
    
    # 创建static tensor（内存地址不变）
    staticX = torch.randn(4, 3, 32, 32, device='cuda')
    staticOutput = torch.empty(4, 10, device='cuda')
    
    # 捕获graph（只做一次）
    print("\n1. 捕获CUDA Graph...")
    with torch.no_grad():
        _ = model(staticX)  # 预热
        
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            staticOutput = model(staticX)
    
    print("   ✓ Graph已捕获")
    
    # 重复使用graph处理不同的输入
    print("\n2. 处理多个batch...")
    
    numBatches = 5
    for i in range(numBatches):
        # 更新输入数据（重用内存）
        staticX.copy_(torch.randn(4, 3, 32, 32, device='cuda'))
        
        # 重放graph
        graph.replay()
        
        # staticOutput现在包含新的结果
        print(f"   Batch {i+1}: output shape = {staticOutput.shape}, "
              f"mean = {staticOutput.mean().item():.4f}")
    
    print("""
关键点:
- 使用 .copy_() 更新tensor内容（不改变内存地址）
- Graph只捕获一次，重复重放
- 这是生产环境的推荐做法
    """)


def main():
    print("="*70)
    print("CUDA Graph 基础教程")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备，CUDA Graph需要GPU")
        return
    
    print("""
CUDA Graph是什么？
- NVIDIA在CUDA 10引入的特性
- 将一系列CUDA操作"冻结"成一个可重放的图
- 显著减少kernel启动开销

适用场景:
✓ 推理服务（固定batch size）
✓ 小batch推理
✓ 重复执行的固定计算模式
✓ 延迟敏感的应用

不适用场景:
✗ 动态网络结构
✗ 频繁变化的输入shape
✗ 包含CPU同步的代码
✗ 动态控制流（if/while基于tensor值）
    """)
    
    # 运行示例
    demonstrateBasicUsage()
    compareModelPerformance()
    demonstrateLimitations()
    demonstrateMemoryReuse()
    
    # 总结
    print("\n" + "="*70)
    print("关键要点总结")
    print("="*70)
    print("""
✅ CUDA Graph的优势:
1. 减少kernel启动开销
2. 提高小batch吞吐量
3. 降低CPU使用率
4. 更稳定的延迟

⚠️  注意事项:
1. 内存地址必须固定
2. Tensor形状不能改变
3. 不能有CPU-GPU同步
4. 控制流必须静态

📊 性能提升预期:
- Batch size = 1: 2-4x
- Batch size = 4-16: 1.5-2x
- Batch size = 64+: 1.1-1.3x

🎯 使用建议:
1. 用于生产推理而非开发
2. 在torch.compile之后使用（组合效果更好）
3. 测试验证正确性
4. Profiler确认性能提升

📚 下一步:
- 02_training_with_graph.py: 在训练中使用CUDA Graph
- 03_dynamic_cuda_graph.py: 处理动态场景
    """)


if __name__ == "__main__":
    main()
