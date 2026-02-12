"""
第五章：综合实战 - 数据集处理

处理CIFAR-10数据集
"""

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


def getCifar10Dataloaders(batchSize: int = 128, numWorkers: int = 4, 
                          pinMemory: bool = True, dataRoot: str = './data'):
    """
    获取CIFAR-10数据加载器
    
    Args:
        batchSize: 批大小
        numWorkers: 数据加载线程数
        pinMemory: 是否pin memory
        dataRoot: 数据存储路径
        
    Returns:
        (trainloader, testloader)
    """
    # 数据增强
    transformTrain = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                           (0.2023, 0.1994, 0.2010)),
    ])
    
    transformTest = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                           (0.2023, 0.1994, 0.2010)),
    ])
    
    # 加载数据集
    trainset = torchvision.datasets.CIFAR10(
        root=dataRoot, train=True, download=True, transform=transformTrain
    )
    
    testset = torchvision.datasets.CIFAR10(
        root=dataRoot, train=False, download=True, transform=transformTest
    )
    
    # 创建数据加载器
    trainloader = DataLoader(
        trainset, batch_size=batchSize, shuffle=True,
        num_workers=numWorkers, pin_memory=pinMemory
    )
    
    testloader = DataLoader(
        testset, batch_size=batchSize, shuffle=False,
        num_workers=numWorkers, pin_memory=pinMemory
    )
    
    return trainloader, testloader


if __name__ == "__main__":
    # 测试数据加载
    print("加载CIFAR-10数据集...")
    trainloader, testloader = getCifar10Dataloaders(batchSize=128)
    
    print(f"训练集批次数: {len(trainloader)}")
    print(f"测试集批次数: {len(testloader)}")
    
    # 查看一个batch
    images, labels = next(iter(trainloader))
    print(f"图像形状: {images.shape}")
    print(f"标签形状: {labels.shape}")
