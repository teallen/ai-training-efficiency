"""
第一章：Torch Profiler - 基础使用

本示例演示如何使用PyTorch Profiler进行基本的性能分析：
1. CPU和GPU时间分析
2. 内存使用追踪
3. 识别热点函数
4. 生成性能报告

运行: python 01_basic_profiler.py
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import SimpleNet


def simpleForward(model: nn.Module, x: torch.Tensor, numIterations: int = 10):
    """简单的前向传播函数"""
    for _ in range(numIterations):
        _ = model(x)


def main():
    print("="*60)
    print("Torch Profiler 基础使用示例")
    print("="*60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    if device.type == 'cpu':
        print("警告: 未检测到CUDA设备，将在CPU上运行（效果有限）")
    
    # 创建模型和数据
    print("\n1. 创建模型和数据...")
    model = SimpleNet(numClasses=10).to(device)
    batchSize = 32
    x = torch.randn(batchSize, 3, 32, 32, device=device)
    
    print(f"   模型: SimpleNet")
    print(f"   输入形状: {x.shape}")
    print(f"   参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 预热
    print("\n2. 预热模型...")
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # 使用Profiler进行性能分析
    print("\n3. 使用Profiler进行性能分析...")
    print("   正在收集性能数据...")
    
    with torch.no_grad():
        # 创建profiler实例
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ] if device.type == 'cuda' else [
                torch.profiler.ProfilerActivity.CPU,
            ],
            record_shapes=True,  # 记录张量形状
            profile_memory=True,  # 记录内存使用
            with_stack=False,  # 不记录调用栈（减少开销）
        ) as prof:
            simpleForward(model, x, numIterations=10)
    
    # 打印性能报告
    print("\n" + "="*60)
    print("性能分析结果")
    print("="*60)
    
    # 按CPU时间排序的前10个操作
    print("\n【按CPU时间排序的Top 10操作】")
    print(prof.key_averages().table(
        sort_by="cpu_time_total",
        row_limit=10
    ))
    
    if device.type == 'cuda':
        # 按CUDA时间排序的前10个操作
        print("\n【按CUDA时间排序的Top 10操作】")
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=10
        ))
        
        # 按内存使用排序的前10个操作
        print("\n【按内存使用排序的Top 10操作】")
        print(prof.key_averages().table(
            sort_by="self_cuda_memory_usage",
            row_limit=10
        ))
    
    # 保存详细的trace文件（可用Chrome浏览器打开）
    outputDir = Path("./profiler_output")
    outputDir.mkdir(exist_ok=True)
    traceFile = outputDir / "basic_trace.json"
    
    print(f"\n4. 保存trace文件...")
    prof.export_chrome_trace(str(traceFile))
    print(f"   trace文件已保存到: {traceFile}")
    print(f"   可以在Chrome浏览器中打开 chrome://tracing 并加载此文件查看详细信息")
    
    # 性能统计总结
    print("\n" + "="*60)
    print("性能统计总结")
    print("="*60)
    
    events = prof.key_averages()
    totalCpuTime = sum([evt.cpu_time_total for evt in events])
    
    print(f"总CPU时间: {totalCpuTime / 1000:.2f} ms")
    
    if device.type == 'cuda':
        totalCudaTime = sum([evt.cuda_time_total for evt in events])
        totalMemory = sum([evt.cuda_memory_usage for evt in events]) / 1024 / 1024
        print(f"总CUDA时间: {totalCudaTime / 1000:.2f} ms")
        print(f"总内存使用: {totalMemory:.2f} MB")
    
    # 关键洞察
    print("\n" + "="*60)
    print("关键洞察")
    print("="*60)
    print("""
1. **CPU vs GPU时间**: 
   - 如果CPU时间远大于GPU时间，可能存在数据加载或预处理瓶颈
   - 如果GPU时间占主导，说明计算密集型操作是主要瓶颈
   
2. **内存使用**:
   - 关注内存分配最多的操作
   - 考虑使用梯度检查点(gradient checkpointing)来减少内存
   
3. **热点函数**:
   - 优化排名靠前的操作能获得最大收益
   - 考虑使用torch.compile或自定义kernel优化这些操作
   
4. **下一步**:
   - 查看trace文件了解详细的时间线
   - 运行02_advanced_profiler.py学习高级功能
    """)


if __name__ == "__main__":
    main()
