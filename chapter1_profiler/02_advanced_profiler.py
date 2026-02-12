"""
第一章：Torch Profiler - 高级功能

本示例演示PyTorch Profiler的高级功能：
1. TensorBoard集成
2. 自定义标记和分组
3. 调度器(scheduler)的使用
4. 详细的栈追踪分析

运行: python 02_advanced_profiler.py
查看结果: tensorboard --logdir ./profiler_output/tensorboard
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import ResNet18


def trainingStep(model: nn.Module, x: torch.Tensor, target: torch.Tensor, 
                optimizer: torch.optim.Optimizer, criterion: nn.Module):
    """单个训练步骤"""
    # 前向传播
    with torch.profiler.record_function("## forward"):
        output = model(x)
        loss = criterion(output, target)
    
    # 反向传播
    with torch.profiler.record_function("## backward"):
        optimizer.zero_grad()
        loss.backward()
    
    # 优化器步骤
    with torch.profiler.record_function("## optimizer_step"):
        optimizer.step()
    
    return loss.item()


def main():
    print("="*60)
    print("Torch Profiler 高级功能示例")
    print("="*60)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    if device.type == 'cpu':
        print("警告: 未检测到CUDA设备，某些功能可能受限")
    
    # 创建模型、数据和优化器
    print("\n1. 准备训练环境...")
    model = ResNet18(numClasses=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    batchSize = 64
    numBatches = 20  # 模拟20个batch
    
    print(f"   模型: ResNet18")
    print(f"   批大小: {batchSize}")
    print(f"   批次数: {numBatches}")
    print(f"   参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 预热
    print("\n2. 预热模型...")
    model.train()
    x = torch.randn(batchSize, 3, 32, 32, device=device)
    target = torch.randint(0, 10, (batchSize,), device=device)
    
    for _ in range(3):
        trainingStep(model, x, target, optimizer, criterion)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # 使用Profiler + Scheduler进行性能分析
    print("\n3. 使用Profiler + Scheduler进行分析...")
    print("   提示: Scheduler可以在训练过程中周期性地收集性能数据")
    
    outputDir = Path("./profiler_output/tensorboard")
    outputDir.mkdir(parents=True, exist_ok=True)
    
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    
    with torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            skip_first=3,  # 跳过前3个batch（预热）
            wait=2,        # 等待2个batch
            warmup=2,      # 预热2个batch
            active=3,      # 激活profiler收集3个batch的数据
            repeat=2       # 重复2次
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(outputDir)),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,  # 记录调用栈（有助于详细分析）
    ) as prof:
        
        print(f"   训练进度:")
        for batchIdx in range(numBatches):
            # 生成随机数据
            with torch.profiler.record_function("## data_loading"):
                x = torch.randn(batchSize, 3, 32, 32, device=device)
                target = torch.randint(0, 10, (batchSize,), device=device)
            
            # 训练步骤
            loss = trainingStep(model, x, target, optimizer, criterion)
            
            # 通知profiler进入下一步
            prof.step()
            
            if (batchIdx + 1) % 5 == 0:
                print(f"   Batch {batchIdx + 1}/{numBatches}, Loss: {loss:.4f}")
    
    print(f"\n4. 分析完成！")
    
    # 打印性能报告
    print("\n" + "="*60)
    print("按操作分组的性能统计")
    print("="*60)
    
    print("\n【自定义标记的操作统计】")
    print("这些是我们使用record_function手动标记的操作：")
    
    events = prof.key_averages()
    customEvents = [evt for evt in events if evt.key.startswith("##")]
    
    for evt in sorted(customEvents, key=lambda e: e.cpu_time_total, reverse=True):
        cpuTime = evt.cpu_time_total / 1000
        cudaTime = evt.cuda_time_total / 1000 if device.type == 'cuda' else 0
        count = evt.count
        
        print(f"\n{evt.key}")
        print(f"  调用次数: {count}")
        print(f"  CPU总时间: {cpuTime:.2f} ms")
        if device.type == 'cuda':
            print(f"  CUDA总时间: {cudaTime:.2f} ms")
            print(f"  平均CUDA时间: {cudaTime/count:.2f} ms")
    
    # 详细的操作统计
    print("\n" + "="*60)
    print("详细的操作统计")
    print("="*60)
    
    if device.type == 'cuda':
        print("\n【按CUDA时间排序的Top 15操作】")
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=15
        ))
    else:
        print("\n【按CPU时间排序的Top 15操作】")
        print(prof.key_averages().table(
            sort_by="cpu_time_total",
            row_limit=15
        ))
    
    # TensorBoard说明
    print("\n" + "="*60)
    print("TensorBoard可视化")
    print("="*60)
    print(f"""
TensorBoard trace文件已保存到: {outputDir}

查看方法:
1. 在终端运行: tensorboard --logdir {outputDir}
2. 在浏览器打开: http://localhost:6006
3. 切换到 "PYTORCH_PROFILER" 标签页

TensorBoard中可以查看:
- 📊 Overview: 整体性能概览，包括GPU利用率、内存使用等
- ⚡ Operator View: 按操作类型聚合的性能数据
- 📈 Kernel View: CUDA kernel级别的性能数据
- 🔍 Trace View: 详细的时间线视图，可以看到每个操作的执行顺序
    """)
    
    # 关键洞察
    print("\n" + "="*60)
    print("关键洞察")
    print("="*60)
    print("""
1. **Scheduler的作用**:
   - skip_first: 跳过初始batch，避免编译和缓存初始化的影响
   - wait/warmup: 让GPU达到稳定状态
   - active: 收集实际的性能数据
   - repeat: 重复收集以获得更稳定的统计
   
2. **自定义标记**:
   - 使用record_function标记关键代码段
   - 便于在profiler输出中快速定位
   - 可以分析数据加载、前向、反向、优化器等各个环节的耗时
   
3. **TensorBoard集成**:
   - 提供直观的可视化界面
   - 可以交互式地探索性能数据
   - 支持对比多次运行的结果
   
4. **性能优化建议**:
   - 如果data_loading占比高：使用DataLoader的num_workers和pin_memory
   - 如果forward占比高：考虑torch.compile优化
   - 如果backward占比高：检查是否有不必要的计算图
   - 如果optimizer_step占比高：考虑使用fused optimizer
   
5. **下一步**:
   - 运行03_full_training_profile.py查看完整训练流程的profiling
   - 在TensorBoard中详细分析trace数据
    """)


if __name__ == "__main__":
    main()
