"""
第五章：综合实战 - 工具函数

提供训练和评估的辅助函数
"""

import torch
import torch.nn as nn
from typing import Tuple
import time


def trainEpoch(model: nn.Module, trainloader, criterion, optimizer, 
              device: str, useProfiler: bool = False, profiler=None) -> Tuple[float, float]:
    """
    训练一个epoch
    
    Args:
        model: 模型
        trainloader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
        useProfiler: 是否使用profiler
        profiler: profiler实例
        
    Returns:
        (平均损失, 准确率)
    """
    model.train()
    trainLoss = 0.0
    correct = 0
    total = 0
    
    for batchIdx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        trainLoss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Profiler步进
        if useProfiler and profiler is not None:
            profiler.step()
    
    avgLoss = trainLoss / len(trainloader)
    accuracy = 100.0 * correct / total
    
    return avgLoss, accuracy


def evaluate(model: nn.Module, testloader, criterion, device: str) -> Tuple[float, float]:
    """
    评估模型
    
    Args:
        model: 模型
        testloader: 测试数据加载器
        criterion: 损失函数
        device: 设备
        
    Returns:
        (平均损失, 准确率)
    """
    model.eval()
    testLoss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            testLoss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avgLoss = testLoss / len(testloader)
    accuracy = 100.0 * correct / total
    
    return avgLoss, accuracy


def saveCheckpoint(model: nn.Module, optimizer, epoch: int, 
                   accuracy: float, filepath: str):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy,
    }
    torch.save(checkpoint, filepath)


def loadCheckpoint(model: nn.Module, optimizer, filepath: str) -> int:
    """加载检查点，返回epoch"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch']
