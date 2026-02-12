"""
性能测试工具

提供统一的性能测试框架，用于测量模型的吞吐量、延迟和内存使用
"""

import torch
import time
import psutil
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import json


@dataclass
class BenchmarkResult:
    """性能测试结果"""
    modelName: str
    batchSize: int
    device: str
    
    # 性能指标
    avgLatencyMs: float  # 平均延迟（毫秒）
    stdLatencyMs: float  # 延迟标准差
    throughput: float  # 吞吐量（samples/sec）
    
    # 内存使用
    peakMemoryMB: float  # 峰值显存使用（MB）
    avgMemoryMB: float  # 平均显存使用（MB）
    
    # 额外信息
    numWarmup: int
    numIterations: int
    optimizationType: str = "none"
    
    def __str__(self) -> str:
        return (f"BenchmarkResult(\n"
                f"  Model: {self.modelName}\n"
                f"  Batch Size: {self.batchSize}\n"
                f"  Device: {self.device}\n"
                f"  Optimization: {self.optimizationType}\n"
                f"  Avg Latency: {self.avgLatencyMs:.2f} ± {self.stdLatencyMs:.2f} ms\n"
                f"  Throughput: {self.throughput:.2f} samples/sec\n"
                f"  Peak Memory: {self.peakMemoryMB:.2f} MB\n"
                f")")
    
    def toDict(self) -> Dict:
        """转换为字典"""
        return asdict(self)
    
    def saveToFile(self, filepath: str):
        """保存到JSON文件"""
        with open(filepath, 'w') as f:
            json.dump(self.toDict(), f, indent=2)


def getGpuMemoryUsage(device: torch.device) -> float:
    """获取GPU显存使用量（MB）"""
    if device.type == 'cuda':
        return torch.cuda.memory_allocated(device) / 1024 / 1024
    return 0.0


def benchmarkModel(
    model: torch.nn.Module,
    inputShape: Tuple[int, ...],
    device: str = 'cuda',
    numWarmup: int = 10,
    numIterations: int = 100,
    modelName: str = "unknown",
    optimizationType: str = "none",
    dtype: torch.dtype = torch.float32,
) -> BenchmarkResult:
    """
    对模型进行性能测试
    
    Args:
        model: 要测试的模型
        inputShape: 输入张量的形状 (batchSize, ...)
        device: 设备 ('cuda' 或 'cpu')
        numWarmup: 预热迭代次数
        numIterations: 测试迭代次数
        modelName: 模型名称
        optimizationType: 优化类型（用于记录）
        dtype: 数据类型
        
    Returns:
        BenchmarkResult对象
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    
    batchSize = inputShape[0]
    
    # 创建随机输入
    x = torch.randn(*inputShape, dtype=dtype, device=device)
    
    # 预热
    print(f"预热 {numWarmup} 次迭代...")
    with torch.no_grad():
        for _ in range(numWarmup):
            _ = model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
    
    # 清空显存统计
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    
    # 性能测试
    print(f"运行 {numIterations} 次迭代进行性能测试...")
    latencies = []
    memoryUsages = []
    
    with torch.no_grad():
        for i in range(numIterations):
            # 记录内存使用
            if device.type == 'cuda':
                torch.cuda.synchronize()
                memBefore = getGpuMemoryUsage(device)
            
            # 测量延迟
            startTime = time.perf_counter()
            _ = model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            endTime = time.perf_counter()
            
            latencyMs = (endTime - startTime) * 1000
            latencies.append(latencyMs)
            
            # 记录内存使用
            if device.type == 'cuda':
                memAfter = getGpuMemoryUsage(device)
                memoryUsages.append(memAfter)
    
    # 计算统计数据
    avgLatency = np.mean(latencies)
    stdLatency = np.std(latencies)
    throughput = batchSize / (avgLatency / 1000)
    
    if device.type == 'cuda':
        peakMemory = torch.cuda.max_memory_allocated(device) / 1024 / 1024
        avgMemory = np.mean(memoryUsages) if memoryUsages else 0.0
    else:
        peakMemory = 0.0
        avgMemory = 0.0
    
    result = BenchmarkResult(
        modelName=modelName,
        batchSize=batchSize,
        device=str(device),
        avgLatencyMs=avgLatency,
        stdLatencyMs=stdLatency,
        throughput=throughput,
        peakMemoryMB=peakMemory,
        avgMemoryMB=avgMemory,
        numWarmup=numWarmup,
        numIterations=numIterations,
        optimizationType=optimizationType,
    )
    
    return result


def compareOptimizations(
    modelFactory: Callable[[], torch.nn.Module],
    inputShape: Tuple[int, ...],
    optimizations: Dict[str, Callable[[torch.nn.Module], torch.nn.Module]],
    device: str = 'cuda',
    numWarmup: int = 10,
    numIterations: int = 100,
    modelName: str = "model",
) -> Dict[str, BenchmarkResult]:
    """
    比较不同优化方法的性能
    
    Args:
        modelFactory: 创建模型的函数
        inputShape: 输入形状
        optimizations: 优化方法字典 {名称: 优化函数}
        device: 设备
        numWarmup: 预热次数
        numIterations: 测试次数
        modelName: 模型名称
        
    Returns:
        结果字典 {优化名称: BenchmarkResult}
    """
    results = {}
    
    for optName, optFunc in optimizations.items():
        print(f"\n{'='*60}")
        print(f"测试优化: {optName}")
        print(f"{'='*60}")
        
        # 创建新模型并应用优化
        model = modelFactory()
        model = optFunc(model)
        
        # 运行性能测试
        result = benchmarkModel(
            model=model,
            inputShape=inputShape,
            device=device,
            numWarmup=numWarmup,
            numIterations=numIterations,
            modelName=modelName,
            optimizationType=optName,
        )
        
        results[optName] = result
        print(result)
    
    return results


def printComparison(results: Dict[str, BenchmarkResult], 
                   baseline: str = "baseline"):
    """
    打印性能对比结果
    
    Args:
        results: 性能测试结果字典
        baseline: 基准测试的名称
    """
    if baseline not in results:
        print(f"警告: 未找到基准测试 '{baseline}'")
        baseline = list(results.keys())[0]
    
    baselineResult = results[baseline]
    
    print(f"\n{'='*80}")
    print(f"性能对比（相对于 {baseline}）")
    print(f"{'='*80}")
    print(f"{'优化方法':<20} {'延迟(ms)':<15} {'加速比':<12} {'吞吐量':<15} {'内存(MB)'}")
    print(f"{'-'*80}")
    
    for name, result in results.items():
        speedup = baselineResult.avgLatencyMs / result.avgLatencyMs
        print(f"{name:<20} "
              f"{result.avgLatencyMs:>7.2f}±{result.stdLatencyMs:<4.2f} "
              f"{speedup:>6.2f}x      "
              f"{result.throughput:>8.2f} s/s   "
              f"{result.peakMemoryMB:>8.2f}")
    
    print(f"{'='*80}\n")


if __name__ == "__main__":
    # 测试性能测试工具
    from .models import SimpleNet
    
    print("创建测试模型...")
    model = SimpleNet(numClasses=10)
    
    if torch.cuda.is_available():
        print("运行性能测试...")
        result = benchmarkModel(
            model=model,
            inputShape=(32, 3, 32, 32),
            device='cuda',
            numWarmup=5,
            numIterations=20,
            modelName="SimpleNet",
            optimizationType="baseline",
        )
        
        print("\n" + "="*60)
        print(result)
        print("="*60)
        
        # 测试保存
        result.saveToFile("/tmp/benchmark_result.json")
        print("\n结果已保存到 /tmp/benchmark_result.json")
    else:
        print("未检测到CUDA设备，跳过性能测试")
