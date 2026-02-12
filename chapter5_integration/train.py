"""
第五章：综合实战 - 完整训练脚本

整合所有优化技术的完整训练脚本：
- Profiler：性能分析
- torch.compile：模型编译
- 优化的DataLoader
- 混合精度训练
- 学习率调度

运行: python train.py --help
"""

import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import sys
from pathlib import Path
import time

# 添加路径
sys.path.append(str(Path(__file__).parent.parent))

from model import createModel
from dataset import getCifar10Dataloaders
from utils import trainEpoch, evaluate, saveCheckpoint


def parseArgs():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='PyTorch CIFAR-10 训练（优化版）')
    
    # 模型参数
    parser.add_argument('--model', default='resnet18', type=str,
                       help='模型名称')
    
    # 训练参数
    parser.add_argument('--epochs', default=10, type=int,
                       help='训练轮数')
    parser.add_argument('--batch-size', default=128, type=int,
                       help='批大小')
    parser.add_argument('--lr', default=0.1, type=float,
                       help='学习率')
    parser.add_argument('--momentum', default=0.9, type=float,
                       help='SGD动量')
    parser.add_argument('--weight-decay', default=5e-4, type=float,
                       help='权重衰减')
    
    # 数据参数
    parser.add_argument('--num-workers', default=4, type=int,
                       help='数据加载线程数')
    parser.add_argument('--data-root', default='./data', type=str,
                       help='数据存储路径')
    
    # 优化选项
    parser.add_argument('--use-compile', action='store_true',
                       help='使用torch.compile')
    parser.add_argument('--compile-mode', default='default', type=str,
                       choices=['default', 'reduce-overhead', 'max-autotune'],
                       help='编译模式')
    parser.add_argument('--use-amp', action='store_true',
                       help='使用混合精度训练')
    parser.add_argument('--use-profiler', action='store_true',
                       help='使用profiler分析性能')
    
    # 其他
    parser.add_argument('--save-dir', default='./checkpoints', type=str,
                       help='模型保存路径')
    parser.add_argument('--device', default='cuda', type=str,
                       help='设备 (cuda/cpu)')
    
    return parser.parse_args()


def main():
    args = parseArgs()
    
    print("="*70)
    print("PyTorch训练优化技术综合实战")
    print("="*70)
    
    # 设备设置
    device = args.device if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA不可用，使用CPU")
        device = 'cpu'
    
    print(f"\n训练配置:")
    print(f"  模型: {args.model}")
    print(f"  设备: {device}")
    print(f"  训练轮数: {args.epochs}")
    print(f"  批大小: {args.batch_size}")
    print(f"  学习率: {args.lr}")
    print(f"  数据加载线程: {args.num_workers}")
    
    print(f"\n优化配置:")
    print(f"  torch.compile: {'✓' if args.use_compile else '✗'}")
    if args.use_compile:
        print(f"    编译模式: {args.compile_mode}")
    print(f"  混合精度(AMP): {'✓' if args.use_amp else '✗'}")
    print(f"  Profiler: {'✓' if args.use_profiler else '✗'}")
    
    # 加载数据
    print(f"\n加载数据集...")
    trainloader, testloader = getCifar10Dataloaders(
        batchSize=args.batch_size,
        numWorkers=args.num_workers,
        pinMemory=(device == 'cuda'),
        dataRoot=args.data_root
    )
    print(f"  训练集: {len(trainloader)} batches")
    print(f"  测试集: {len(testloader)} batches")
    
    # 创建模型
    print(f"\n创建模型...")
    model = createModel(args.model, numClasses=10)
    model = model.to(device)
    numParams = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {numParams:,}")
    
    # 应用torch.compile
    if args.use_compile:
        print(f"\n编译模型...")
        print(f"  模式: {args.compile_mode}")
        print(f"  (首次运行会较慢，请耐心等待...)")
        model = torch.compile(model, mode=args.compile_mode)
        print(f"  ✓ 模型已编译")
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(args.epochs * 0.5), int(args.epochs * 0.75)],
        gamma=0.1
    )
    
    # AMP设置
    scaler = None
    if args.use_amp:
        from torch.cuda.amp import autocast, GradScaler
        scaler = GradScaler()
        print(f"\n混合精度训练已启用")
    
    # Profiler设置
    profiler = None
    if args.use_profiler:
        outputDir = Path("./profiler_output/integrated_training")
        outputDir.mkdir(parents=True, exist_ok=True)
        
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device == 'cuda':
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        
        profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                skip_first=3,
                wait=2,
                warmup=2,
                active=3,
                repeat=1
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(outputDir)),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
        profiler.__enter__()
        print(f"\nProfiler已启用")
        print(f"  输出目录: {outputDir}")
    
    # 创建保存目录
    saveDir = Path(args.save_dir)
    saveDir.mkdir(parents=True, exist_ok=True)
    
    # 训练循环
    print(f"\n{'='*70}")
    print("开始训练")
    print(f"{'='*70}\n")
    
    bestAcc = 0.0
    totalStartTime = time.time()
    
    for epoch in range(args.epochs):
        epochStartTime = time.time()
        
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"学习率: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 训练
        if args.use_amp:
            trainLoss, trainAcc = trainEpochAMP(
                model, trainloader, criterion, optimizer, scaler,
                device, args.use_profiler, profiler
            )
        else:
            trainLoss, trainAcc = trainEpoch(
                model, trainloader, criterion, optimizer,
                device, args.use_profiler, profiler
            )
        
        # 评估
        testLoss, testAcc = evaluate(model, testloader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        
        epochTime = time.time() - epochStartTime
        
        # 打印结果
        print(f"  训练 - Loss: {trainLoss:.4f}, Acc: {trainAcc:.2f}%")
        print(f"  测试 - Loss: {testLoss:.4f}, Acc: {testAcc:.2f}%")
        print(f"  耗时: {epochTime:.2f}秒")
        
        # 保存最佳模型
        if testAcc > bestAcc:
            bestAcc = testAcc
            savePath = saveDir / f"best_model.pth"
            saveCheckpoint(model, optimizer, epoch, testAcc, str(savePath))
            print(f"  ✓ 最佳模型已保存 (Acc: {bestAcc:.2f}%)")
        
        print()
    
    totalTime = time.time() - totalStartTime
    
    # 关闭profiler
    if profiler is not None:
        profiler.__exit__(None, None, None)
    
    # 训练总结
    print(f"{'='*70}")
    print("训练完成")
    print(f"{'='*70}")
    print(f"总耗时: {totalTime:.2f}秒 ({totalTime/60:.2f}分钟)")
    print(f"平均每epoch: {totalTime/args.epochs:.2f}秒")
    print(f"最佳测试准确率: {bestAcc:.2f}%")
    
    if args.use_profiler:
        print(f"\nProfiler结果已保存到: {outputDir}")
        print(f"查看方法: tensorboard --logdir {outputDir}")


def trainEpochAMP(model, trainloader, criterion, optimizer, scaler,
                  device, useProfiler, profiler):
    """使用混合精度的训练函数"""
    from torch.cuda.amp import autocast
    
    model.train()
    trainLoss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in trainloader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        
        # 混合精度前向传播
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        # 混合精度反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # 统计
        trainLoss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        if useProfiler and profiler is not None:
            profiler.step()
    
    avgLoss = trainLoss / len(trainloader)
    accuracy = 100.0 * correct / total
    
    return avgLoss, accuracy


if __name__ == "__main__":
    main()
