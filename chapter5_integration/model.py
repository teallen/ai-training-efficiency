"""
第五章：综合实战 - 模型定义

定义用于训练的模型
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import ResNet18


def createModel(modelName: str = "resnet18", numClasses: int = 10):
    """
    创建模型
    
    Args:
        modelName: 模型名称
        numClasses: 分类类别数
        
    Returns:
        模型实例
    """
    if modelName == "resnet18":
        return ResNet18(numClasses=numClasses)
    else:
        raise ValueError(f"Unknown model: {modelName}")


if __name__ == "__main__":
    # 测试模型
    model = createModel("resnet18", numClasses=10)
    print(f"Model: {model.__class__.__name__}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试前向传播
    x = torch.randn(4, 3, 32, 32)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
