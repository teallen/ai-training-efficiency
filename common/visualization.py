"""
可视化工具

提供性能数据可视化和Profiler结果可视化功能
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import json

from .benchmark import BenchmarkResult

# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def plotPerformanceComparison(
    results: Dict[str, BenchmarkResult],
    savePath: Optional[str] = None,
    showPlot: bool = True,
):
    """
    绘制性能对比图表
    
    Args:
        results: 性能测试结果字典
        savePath: 保存路径（可选）
        showPlot: 是否显示图表
    """
    if not results:
        print("没有结果可以绘制")
        return
    
    # 准备数据
    names = list(results.keys())
    latencies = [r.avgLatencyMs for r in results.values()]
    throughputs = [r.throughput for r in results.values()]
    memories = [r.peakMemoryMB for r in results.values()]
    
    # 创建子图
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. 延迟对比
    ax1 = axes[0]
    bars1 = ax1.bar(names, latencies, color='steelblue', alpha=0.8)
    ax1.set_ylabel('延迟 (ms)', fontsize=12)
    ax1.set_title('平均延迟对比', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)
    
    # 2. 吞吐量对比
    ax2 = axes[1]
    bars2 = ax2.bar(names, throughputs, color='forestgreen', alpha=0.8)
    ax2.set_ylabel('吞吐量 (samples/sec)', fontsize=12)
    ax2.set_title('吞吐量对比', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom', fontsize=9)
    
    # 3. 显存使用对比
    ax3 = axes[2]
    bars3 = ax3.bar(names, memories, color='coral', alpha=0.8)
    ax3.set_ylabel('峰值显存 (MB)', fontsize=12)
    ax3.set_title('显存使用对比', fontsize=14, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    
    for bar in bars3:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if savePath:
        plt.savefig(savePath, dpi=300, bbox_inches='tight')
        print(f"图表已保存到: {savePath}")
    
    if showPlot:
        plt.show()
    else:
        plt.close()


def plotSpeedup(
    results: Dict[str, BenchmarkResult],
    baseline: str = "baseline",
    savePath: Optional[str] = None,
    showPlot: bool = True,
):
    """
    绘制加速比图表
    
    Args:
        results: 性能测试结果字典
        baseline: 基准测试名称
        savePath: 保存路径（可选）
        showPlot: 是否显示图表
    """
    if baseline not in results:
        print(f"警告: 未找到基准测试 '{baseline}'")
        baseline = list(results.keys())[0]
    
    baselineLatency = results[baseline].avgLatencyMs
    
    # 计算加速比
    names = []
    speedups = []
    for name, result in results.items():
        if name != baseline:
            names.append(name)
            speedup = baselineLatency / result.avgLatencyMs
            speedups.append(speedup)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['forestgreen' if s > 1 else 'coral' for s in speedups]
    bars = ax.barh(names, speedups, color=colors, alpha=0.8)
    
    # 添加基准线
    ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, 
               label=f'Baseline ({baseline})')
    
    ax.set_xlabel('加速比', fontsize=12)
    ax.set_title(f'相对于 {baseline} 的加速比', fontsize=14, fontweight='bold')
    ax.legend()
    
    # 添加数值标签
    for i, (bar, speedup) in enumerate(zip(bars, speedups)):
        width = bar.get_width()
        label = f'{speedup:.2f}x'
        ax.text(width, bar.get_y() + bar.get_height()/2.,
               label, ha='left', va='center', fontsize=10,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    if savePath:
        plt.savefig(savePath, dpi=300, bbox_inches='tight')
        print(f"加速比图表已保存到: {savePath}")
    
    if showPlot:
        plt.show()
    else:
        plt.close()


def plotMemoryTimeline(
    memoryUsage: List[float],
    timestamps: Optional[List[float]] = None,
    savePath: Optional[str] = None,
    showPlot: bool = True,
):
    """
    绘制显存使用时间线
    
    Args:
        memoryUsage: 显存使用列表（MB）
        timestamps: 时间戳列表（可选）
        savePath: 保存路径（可选）
        showPlot: 是否显示图表
    """
    if timestamps is None:
        timestamps = list(range(len(memoryUsage)))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(timestamps, memoryUsage, linewidth=2, color='steelblue')
    ax.fill_between(timestamps, memoryUsage, alpha=0.3, color='steelblue')
    
    ax.set_xlabel('时间 / 迭代', fontsize=12)
    ax.set_ylabel('显存使用 (MB)', fontsize=12)
    ax.set_title('显存使用时间线', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 添加统计信息
    avgMem = np.mean(memoryUsage)
    maxMem = np.max(memoryUsage)
    ax.axhline(y=avgMem, color='green', linestyle='--', 
               label=f'平均: {avgMem:.1f} MB')
    ax.axhline(y=maxMem, color='red', linestyle='--', 
               label=f'峰值: {maxMem:.1f} MB')
    ax.legend()
    
    plt.tight_layout()
    
    if savePath:
        plt.savefig(savePath, dpi=300, bbox_inches='tight')
        print(f"显存时间线图表已保存到: {savePath}")
    
    if showPlot:
        plt.show()
    else:
        plt.close()


def saveProfilerResults(
    profilerOutput: str,
    outputDir: str = "./profiler_results",
):
    """
    保存Profiler结果到文件
    
    Args:
        profilerOutput: Profiler输出字符串
        outputDir: 输出目录
    """
    outputPath = Path(outputDir)
    outputPath.mkdir(parents=True, exist_ok=True)
    
    # 保存文本结果
    txtPath = outputPath / "profiler_summary.txt"
    with open(txtPath, 'w') as f:
        f.write(profilerOutput)
    
    print(f"Profiler结果已保存到: {txtPath}")
    print(f"提示: 如果生成了trace文件，可以使用以下命令查看:")
    print(f"  tensorboard --logdir {outputDir}")


def createComparisonTable(
    results: Dict[str, BenchmarkResult],
    savePath: Optional[str] = None,
) -> pd.DataFrame:
    """
    创建性能对比表格
    
    Args:
        results: 性能测试结果字典
        savePath: 保存路径（可选，.csv或.xlsx）
        
    Returns:
        pandas DataFrame
    """
    data = {
        '优化方法': [],
        '批大小': [],
        '平均延迟(ms)': [],
        '标准差(ms)': [],
        '吞吐量(samples/s)': [],
        '峰值显存(MB)': [],
        '平均显存(MB)': [],
    }
    
    for name, result in results.items():
        data['优化方法'].append(name)
        data['批大小'].append(result.batchSize)
        data['平均延迟(ms)'].append(f"{result.avgLatencyMs:.2f}")
        data['标准差(ms)'].append(f"{result.stdLatencyMs:.2f}")
        data['吞吐量(samples/s)'].append(f"{result.throughput:.2f}")
        data['峰值显存(MB)'].append(f"{result.peakMemoryMB:.2f}")
        data['平均显存(MB)'].append(f"{result.avgMemoryMB:.2f}")
    
    df = pd.DataFrame(data)
    
    if savePath:
        if savePath.endswith('.csv'):
            df.to_csv(savePath, index=False, encoding='utf-8-sig')
        elif savePath.endswith('.xlsx'):
            df.to_excel(savePath, index=False)
        print(f"对比表格已保存到: {savePath}")
    
    return df


if __name__ == "__main__":
    # 测试可视化功能
    from .benchmark import BenchmarkResult
    
    # 创建模拟数据
    results = {
        'baseline': BenchmarkResult(
            modelName='TestModel',
            batchSize=32,
            device='cuda',
            avgLatencyMs=10.5,
            stdLatencyMs=0.5,
            throughput=3047.6,
            peakMemoryMB=512.0,
            avgMemoryMB=480.0,
            numWarmup=10,
            numIterations=100,
            optimizationType='baseline'
        ),
        'torch.compile': BenchmarkResult(
            modelName='TestModel',
            batchSize=32,
            device='cuda',
            avgLatencyMs=7.2,
            stdLatencyMs=0.3,
            throughput=4444.4,
            peakMemoryMB=548.0,
            avgMemoryMB=520.0,
            numWarmup=10,
            numIterations=100,
            optimizationType='torch.compile'
        ),
        'cuda_graph': BenchmarkResult(
            modelName='TestModel',
            batchSize=32,
            device='cuda',
            avgLatencyMs=6.8,
            stdLatencyMs=0.2,
            throughput=4705.9,
            peakMemoryMB=520.0,
            avgMemoryMB=495.0,
            numWarmup=10,
            numIterations=100,
            optimizationType='cuda_graph'
        ),
    }
    
    print("生成性能对比图表...")
    plotPerformanceComparison(results, savePath="/tmp/performance_comparison.png", 
                             showPlot=False)
    
    print("\n生成加速比图表...")
    plotSpeedup(results, baseline='baseline', savePath="/tmp/speedup.png", 
               showPlot=False)
    
    print("\n生成对比表格...")
    df = createComparisonTable(results, savePath="/tmp/comparison_table.csv")
    print(df)
    
    print("\n可视化测试完成！")
