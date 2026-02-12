"""
第一章：Torch Profiler - 完整训练流程

本示例演示如何在完整的训练流程中使用Profiler：
1. 集成DataLoader
2. 识别训练瓶颈
3. 对比不同配置的性能
4. 生成完整的性能报告

运行: python 03_full_training_profile.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys
from pathlib import Path
import time

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import ResNet18


def createDataLoader(numSamples: int = 1000, batchSize: int = 64, 
                     numWorkers: int = 0, pinMemory: bool = False):
    """创建数据加载器"""
    # 生成模拟数据
    data = torch.randn(numSamples, 3, 32, 32)
    labels = torch.randint(0, 10, (numSamples,))
    dataset = TensorDataset(data, labels)
    
    loader = DataLoader(
        dataset,
        batch_size=batchSize,
        shuffle=True,
        num_workers=numWorkers,
        pin_memory=pinMemory,
    )
    
    return loader


def train(model: nn.Module, dataLoader: DataLoader, criterion: nn.Module,
         optimizer: optim.Optimizer, device: torch.device, numEpochs: int = 1,
         useProfiler: bool = False, profilerOutputDir: str = None):
    """训练函数"""
    
    model.train()
    totalBatches = len(dataLoader) * numEpochs
    
    if useProfiler:
        outputDir = Path(profilerOutputDir or "./profiler_output/full_training")
        outputDir.mkdir(parents=True, exist_ok=True)
        
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == 'cuda':
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        
        prof = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                skip_first=2,
                wait=1,
                warmup=1,
                active=3,
                repeat=1
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(outputDir)),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
        prof.__enter__()
    
    startTime = time.time()
    
    for epoch in range(numEpochs):
        epochLoss = 0.0
        
        for batchIdx, (data, target) in enumerate(dataLoader):
            with torch.profiler.record_function("## data_transfer"):
                data, target = data.to(device), target.to(device)
            
            with torch.profiler.record_function("## forward"):
                output = model(data)
                loss = criterion(output, target)
            
            with torch.profiler.record_function("## backward"):
                optimizer.zero_grad()
                loss.backward()
            
            with torch.profiler.record_function("## optimizer"):
                optimizer.step()
            
            epochLoss += loss.item()
            
            if useProfiler:
                prof.step()
            
            if (batchIdx + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{numEpochs}, "
                      f"Batch {batchIdx+1}/{len(dataLoader)}, "
                      f"Loss: {loss.item():.4f}")
        
        avgLoss = epochLoss / len(dataLoader)
        print(f"Epoch {epoch+1} 完成, 平均Loss: {avgLoss:.4f}")
    
    endTime = time.time()
    totalTime = endTime - startTime
    
    if useProfiler:
        prof.__exit__(None, None, None)
    
    return totalTime


def analyzeBottlenecks(prof: torch.profiler.profile):
    """分析性能瓶颈"""
    events = prof.key_averages()
    
    # 按类别统计时间
    categories = {
        'data_transfer': 0,
        'forward': 0,
        'backward': 0,
        'optimizer': 0,
        'other': 0
    }
    
    for evt in events:
        if 'data_transfer' in evt.key:
            categories['data_transfer'] += evt.cpu_time_total
        elif 'forward' in evt.key:
            categories['forward'] += evt.cpu_time_total
        elif 'backward' in evt.key:
            categories['backward'] += evt.cpu_time_total
        elif 'optimizer' in evt.key:
            categories['optimizer'] += evt.cpu_time_total
        else:
            categories['other'] += evt.cpu_time_total
    
    return categories


def main():
    print("="*70)
    print("Torch Profiler - 完整训练流程分析")
    print("="*70)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    if device.type == 'cpu':
        print("警告: 未检测到CUDA设备，某些优化效果不明显")
    
    # 训练参数
    numSamples = 1000
    batchSize = 64
    numEpochs = 1
    learningRate = 0.01
    
    print(f"\n训练配置:")
    print(f"  样本数: {numSamples}")
    print(f"  批大小: {batchSize}")
    print(f"  训练轮数: {numEpochs}")
    print(f"  学习率: {learningRate}")
    
    # 实验1: 基础配置（无优化）
    print("\n" + "="*70)
    print("实验1: 基础配置（num_workers=0, pin_memory=False）")
    print("="*70)
    
    model1 = ResNet18(numClasses=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer1 = optim.SGD(model1.parameters(), lr=learningRate, momentum=0.9)
    
    dataLoader1 = createDataLoader(
        numSamples=numSamples,
        batchSize=batchSize,
        numWorkers=0,
        pinMemory=False
    )
    
    time1 = train(
        model1, dataLoader1, criterion, optimizer1, device,
        numEpochs=numEpochs,
        useProfiler=True,
        profilerOutputDir="./profiler_output/config1_baseline"
    )
    
    print(f"\n实验1完成，总时间: {time1:.2f}秒")
    
    # 实验2: 优化的DataLoader配置
    if device.type == 'cuda':
        print("\n" + "="*70)
        print("实验2: 优化配置（num_workers=4, pin_memory=True）")
        print("="*70)
        
        model2 = ResNet18(numClasses=10).to(device)
        optimizer2 = optim.SGD(model2.parameters(), lr=learningRate, momentum=0.9)
        
        dataLoader2 = createDataLoader(
            numSamples=numSamples,
            batchSize=batchSize,
            numWorkers=4,
            pinMemory=True
        )
        
        time2 = train(
            model2, dataLoader2, criterion, optimizer2, device,
            numEpochs=numEpochs,
            useProfiler=True,
            profilerOutputDir="./profiler_output/config2_optimized"
        )
        
        print(f"\n实验2完成，总时间: {time2:.2f}秒")
        
        # 对比结果
        print("\n" + "="*70)
        print("性能对比")
        print("="*70)
        print(f"基础配置: {time1:.2f}秒")
        print(f"优化配置: {time2:.2f}秒")
        print(f"加速比: {time1/time2:.2f}x")
        improvement = (time1 - time2) / time1 * 100
        print(f"性能提升: {improvement:.1f}%")
    
    # 性能分析建议
    print("\n" + "="*70)
    print("性能分析报告")
    print("="*70)
    print("""
📊 Profiler数据已保存到:
   - ./profiler_output/config1_baseline/
   - ./profiler_output/config2_optimized/

🔍 查看方法:
   tensorboard --logdir ./profiler_output

📈 分析要点:

1. **数据加载瓶颈**:
   - 如果数据传输占用大量时间，增加num_workers
   - 使用pin_memory可以加速CPU到GPU的传输
   - 考虑预先将数据加载到GPU（如果显存充足）

2. **前向传播优化**:
   - 使用torch.compile可以优化模型计算
   - 使用混合精度训练（AMP）减少计算量
   - 考虑使用更高效的网络架构

3. **反向传播优化**:
   - 使用梯度累积减少频繁的backward调用
   - 使用梯度检查点降低内存使用
   - 检查是否有不必要的计算图保留

4. **优化器优化**:
   - 使用fused optimizer（如apex的FusedAdam）
   - 考虑使用更高效的优化器（如AdamW）

5. **内存优化**:
   - 监控峰值内存使用
   - 使用梯度检查点trade计算换内存
   - 适当减小batch size或使用梯度累积

🎯 常见瓶颈识别:

- 数据加载 > 30%: 优化DataLoader配置
- 前向传播 > 40%: 使用torch.compile或混合精度
- 反向传播 > 40%: 检查网络架构，使用梯度检查点
- 优化器 > 10%: 使用fused optimizer
- GPU利用率 < 70%: 存在CPU-GPU同步瓶颈或batch太小

📚 下一步学习:
- 第二章: 学习torch.compile加速前向和反向传播
- 第三章: 学习Triton编写自定义高性能kernel
- 第四章: 学习CUDA Graph减少kernel启动开销
    """)


if __name__ == "__main__":
    main()
