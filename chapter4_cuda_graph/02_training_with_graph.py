"""
第四章：CUDA Graph - 训练中使用

本示例演示如何在训练循环中使用CUDA Graph：
1. 捕获完整的训练步骤
2. 处理优化器状态
3. 对比训练性能
4. 注意事项和陷阱

运行: python 02_training_with_graph.py

训练中使用CUDA Graph比推理更复杂，但收益也很显著。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import time
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import SimpleNet


def standardTraining(model, dataloader, criterion, optimizer, device, numEpochs=1):
    """标准训练循环（无CUDA Graph）"""
    model.train()
    startTime = time.perf_counter()
    
    for epoch in range(numEpochs):
        for batchIdx, (data, target) in enumerate(dataloader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            if (batchIdx + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}, Batch {batchIdx+1}, "
                      f"Loss: {loss.item():.4f}")
    
    totalTime = time.perf_counter() - startTime
    return totalTime


def cudaGraphTraining(model, dataloader, criterion, optimizer, device, numEpochs=1):
    """使用CUDA Graph的训练循环"""
    model.train()
    
    # 创建static tensors
    staticX = torch.zeros(dataloader.batch_size, 3, 32, 32, device=device)
    staticTarget = torch.zeros(dataloader.batch_size, dtype=torch.long, device=device)
    staticLoss = torch.zeros(1, device=device)
    
    # 预热：让optimizer初始化状态
    for data, target in dataloader:
        staticX.copy_(data)
        staticTarget.copy_(target)
        
        optimizer.zero_grad()
        output = model(staticX)
        loss = criterion(output, staticTarget)
        loss.backward()
        optimizer.step()
        break  # 只需一次预热
    
    # 捕获training step
    graph = torch.cuda.CUDAGraph()
    optimizer.zero_grad(set_to_none=True)
    
    with torch.cuda.graph(graph):
        output = model(staticX)
        staticLoss = criterion(output, staticTarget)
        staticLoss.backward()
        optimizer.step()
    
    # 使用graph进行训练
    startTime = time.perf_counter()
    
    for epoch in range(numEpochs):
        for batchIdx, (data, target) in enumerate(dataloader):
            # 更新static tensors
            staticX.copy_(data)
            staticTarget.copy_(target)
            
            # 重放graph
            graph.replay()
            
            if (batchIdx + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}, Batch {batchIdx+1}, "
                      f"Loss: {staticLoss.item():.4f}")
    
    totalTime = time.perf_counter() - startTime
    return totalTime


def compareTraining():
    """对比两种训练方式"""
    print("="*70)
    print("训练性能对比")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备")
        return
    
    device = 'cuda'
    
    # 准备数据
    numSamples = 1000
    batchSize = 32
    data = torch.randn(numSamples, 3, 32, 32)
    labels = torch.randint(0, 10, (numSamples,))
    dataset = TensorDataset(data, labels)
    dataloader = DataLoader(dataset, batch_size=batchSize, shuffle=False)
    
    print(f"\n训练配置:")
    print(f"  样本数: {numSamples}")
    print(f"  批大小: {batchSize}")
    print(f"  批次数: {len(dataloader)}")
    
    # 标准训练
    print("\n1. 标准训练循环...")
    model1 = SimpleNet(numClasses=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer1 = optim.SGD(model1.parameters(), lr=0.01)
    
    time1 = standardTraining(model1, dataloader, criterion, optimizer1, device)
    print(f"   完成! 总时间: {time1:.2f}秒")
    
    # CUDA Graph训练
    print("\n2. CUDA Graph训练循环...")
    model2 = SimpleNet(numClasses=10).to(device)
    optimizer2 = optim.SGD(model2.parameters(), lr=0.01)
    
    time2 = cudaGraphTraining(model2, dataloader, criterion, optimizer2, device)
    print(f"   完成! 总时间: {time2:.2f}秒")
    
    # 结果对比
    print(f"\n{'='*70}")
    print("性能对比")
    print(f"{'='*70}")
    print(f"标准训练: {time1:.2f}秒")
    print(f"CUDA Graph: {time2:.2f}秒")
    print(f"加速比: {time1/time2:.2f}x")
    print(f"性能提升: {(time1-time2)/time1*100:.1f}%")


def demonstrateGradientAccumulation():
    """演示梯度累积与CUDA Graph"""
    print("\n" + "="*70)
    print("梯度累积 + CUDA Graph")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
梯度累积可以与CUDA Graph结合：
- 捕获forward + backward步骤
- optimizer.step()可以在graph外部
- 这样可以灵活控制累积次数
    """)
    
    device = 'cuda'
    model = SimpleNet(numClasses=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    
    batchSize = 16
    accumSteps = 4  # 累积4个batch
    
    # 创建static tensors
    staticX = torch.randn(batchSize, 3, 32, 32, device=device)
    staticTarget = torch.randint(0, 10, (batchSize,), device=device)
    
    # 预热
    optimizer.zero_grad()
    output = model(staticX)
    loss = criterion(output, staticTarget)
    loss.backward()
    
    # 捕获forward + backward
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model(staticX)
        loss = criterion(output, staticTarget)
        loss.backward()
    
    print(f"\n模拟训练 (梯度累积={accumSteps})...")
    optimizer.zero_grad()
    
    for step in range(12):
        # 生成新数据
        staticX.copy_(torch.randn(batchSize, 3, 32, 32, device=device))
        staticTarget.copy_(torch.randint(0, 10, (batchSize,), device=device))
        
        # 重放graph (forward + backward)
        graph.replay()
        
        # 每accumSteps步更新一次
        if (step + 1) % accumSteps == 0:
            optimizer.step()
            optimizer.zero_grad()
            print(f"  Step {step+1}: 更新权重")


def demonstrateMultipleGraphs():
    """演示使用多个graphs"""
    print("\n" + "="*70)
    print("使用多个CUDA Graphs")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
对于不同的batch size，可以创建多个graphs：
- 每个batch size一个graph
- 根据输入选择合适的graph
    """)
    
    device = 'cuda'
    model = SimpleNet(numClasses=10).to(device)
    model.eval()
    
    # 为不同batch size创建graphs
    graphs = {}
    staticInputs = {}
    
    batchSizes = [1, 4, 16]
    
    print(f"\n创建graphs...")
    for bs in batchSizes:
        # 创建static tensor
        x = torch.randn(bs, 3, 32, 32, device=device)
        staticInputs[bs] = x
        
        # 捕获graph
        with torch.no_grad():
            _ = model(x)  # 预热
            
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = model(x)
            
            graphs[bs] = graph
        
        print(f"  ✓ Batch size {bs} 的graph已创建")
    
    # 使用graphs
    print(f"\n使用graphs处理不同batch...")
    with torch.no_grad():
        for bs in [1, 4, 1, 16, 4]:
            # 更新输入
            staticInputs[bs].copy_(torch.randn(bs, 3, 32, 32, device=device))
            
            # 重放对应的graph
            graphs[bs].replay()
            
            print(f"  处理batch size={bs}")


def demonstrateCommonPitfalls():
    """演示常见陷阱"""
    print("\n" + "="*70)
    print("常见陷阱和解决方案")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
陷阱1: optimizer.zero_grad() 的位置
    """)
    
    model = SimpleNet(numClasses=10).cuda()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    x = torch.randn(4, 3, 32, 32, device='cuda')
    target = torch.randint(0, 10, (4,), device='cuda')
    
    # ❌ 错误做法：zero_grad在graph外
    print("\n❌ 错误做法：")
    print("   optimizer.zero_grad()  # 在graph外")
    print("   graph.replay()  # 梯度会累积！")
    
    # ✅ 正确做法1：zero_grad在graph内
    print("\n✅ 正确做法1：zero_grad在graph内")
    
    optimizer.zero_grad()
    output = model(x)
    loss = criterion(output, target)
    loss.backward()
    
    graph1 = torch.cuda.CUDAGraph()
    optimizer.zero_grad(set_to_none=True)
    
    with torch.cuda.graph(graph1):
        output = model(x)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    
    print("   ✓ 整个训练步骤都在graph中")
    
    # ✅ 正确做法2：手动管理梯度
    print("\n✅ 正确做法2：手动管理梯度（用于梯度累积）")
    
    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph2):
        output = model(x)
        loss = criterion(output, target)
        loss.backward()
    
    print("   optimizer.zero_grad()  # 在graph外手动调用")
    print("   graph.replay()  # forward + backward")
    print("   optimizer.step()  # 在graph外")
    
    print("""
陷阱2: 使用inplace操作
- ✓ 可以在graph中使用inplace操作
- ⚠️  但要确保不会改变tensor的shape或stride
    """)
    
    print("""
陷阱3: 学习率调度器
- ✓ scheduler.step()应该在graph外
- ⚠️  不要在graph中改变学习率
    """)


def main():
    print("="*70)
    print("CUDA Graph在训练中的应用")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备")
        return
    
    print("""
在训练中使用CUDA Graph的挑战:
1. 需要捕获forward + backward + optimizer.step()
2. 优化器状态需要正确初始化
3. 梯度管理更复杂
4. 需要careful的内存管理

收益:
- 减少小batch训练的开销
- 提高GPU利用率
- 更稳定的训练速度

适用场景:
✓ 固定的网络结构
✓ 固定的batch size
✓ 重复的训练步骤
✓ 小batch训练

不适用:
✗ 动态网络（如AdaptiveDropout）
✗ 变化的batch size
✗ 需要频繁的CPU-GPU同步
    """)
    
    # 运行示例
    compareTraining()
    demonstrateGradientAccumulation()
    demonstrateMultipleGraphs()
    demonstrateCommonPitfalls()
    
    # 总结
    print("\n" + "="*70)
    print("关键要点总结")
    print("="*70)
    print("""
✅ 训练中使用CUDA Graph的要点:
1. 预热优化器状态
2. zero_grad要么在graph内，要么手动管理
3. optimizer.step()可以在graph内或外
4. 使用static tensors并用copy_()更新

⚠️  注意事项:
1. 首次捕获时优化器必须已初始化
2. 不要在graph中改变学习率
3. scheduler.step()在graph外调用
4. 验证梯度是否正确累积/清零

📊 性能提升:
- 小batch (1-16): 1.5-3x
- 中batch (32-64): 1.2-1.8x
- 大batch (128+): 1.1-1.3x

🎯 最佳实践:
1. 先用标准训练验证正确性
2. 对比loss曲线确保一致
3. 结合gradient accumulation
4. 为常用batch size预创建graphs

📚 下一步:
- 03_dynamic_cuda_graph.py: 处理动态场景
- 综合应用：与compile、profiler等结合
    """)


if __name__ == "__main__":
    main()
