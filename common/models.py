"""
通用模型定义

包含用于教学演示的各种模型架构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SimpleNet(nn.Module):
    """简单的卷积神经网络，用于快速演示"""
    
    def __init__(self, numClasses: int = 10):
        super(SimpleNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, numClasses)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入: (B, 3, 32, 32)
        x = self.pool(F.relu(self.conv1(x)))  # (B, 32, 16, 16)
        x = self.pool(F.relu(self.conv2(x)))  # (B, 64, 8, 8)
        x = self.pool(F.relu(self.conv3(x)))  # (B, 128, 4, 4)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class BasicBlock(nn.Module):
    """ResNet的基础块"""
    expansion = 1
    
    def __init__(self, inPlanes: int, planes: int, stride: int = 1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inPlanes, planes, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or inPlanes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inPlanes, self.expansion * planes,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet18(nn.Module):
    """ResNet-18模型，适合CIFAR-10/100"""
    
    def __init__(self, numClasses: int = 10):
        super(ResNet18, self).__init__()
        self.inPlanes = 64
        
        # CIFAR-10专用的小型ResNet
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, 
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._makeLayer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._makeLayer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._makeLayer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._makeLayer(BasicBlock, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, numClasses)
    
    def _makeLayer(self, block, planes: int, numBlocks: int, 
                   stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (numBlocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.inPlanes, planes, stride))
            self.inPlanes = planes * block.expansion
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    
    def __init__(self, embedDim: int, numHeads: int, dropout: float = 0.1):
        super(MultiHeadAttention, self).__init__()
        assert embedDim % numHeads == 0
        
        self.embedDim = embedDim
        self.numHeads = numHeads
        self.headDim = embedDim // numHeads
        
        self.qProj = nn.Linear(embedDim, embedDim)
        self.kProj = nn.Linear(embedDim, embedDim)
        self.vProj = nn.Linear(embedDim, embedDim)
        self.outProj = nn.Linear(embedDim, embedDim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batchSize, seqLen, _ = x.shape
        
        # 线性投影并重塑为多头形式
        q = self.qProj(x).view(batchSize, seqLen, self.numHeads, self.headDim)
        k = self.kProj(x).view(batchSize, seqLen, self.numHeads, self.headDim)
        v = self.vProj(x).view(batchSize, seqLen, self.numHeads, self.headDim)
        
        # 转置以便计算注意力: (B, H, S, D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 缩放点积注意力
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.headDim ** 0.5)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attnWeights = F.softmax(scores, dim=-1)
        attnWeights = self.dropout(attnWeights)
        
        # 应用注意力权重
        attnOutput = torch.matmul(attnWeights, v)
        
        # 重塑并投影输出
        attnOutput = attnOutput.transpose(1, 2).contiguous()
        attnOutput = attnOutput.view(batchSize, seqLen, self.embedDim)
        output = self.outProj(attnOutput)
        
        return output


class TransformerBlock(nn.Module):
    """Transformer编码器块"""
    
    def __init__(self, embedDim: int, numHeads: int, ffnDim: int, 
                 dropout: float = 0.1):
        super(TransformerBlock, self).__init__()
        
        self.attention = MultiHeadAttention(embedDim, numHeads, dropout)
        self.norm1 = nn.LayerNorm(embedDim)
        self.norm2 = nn.LayerNorm(embedDim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embedDim, ffnDim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffnDim, embedDim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 自注意力 + 残差连接
        attnOut = self.attention(self.norm1(x), mask)
        x = x + attnOut
        
        # 前馈网络 + 残差连接
        ffnOut = self.ffn(self.norm2(x))
        x = x + ffnOut
        
        return x


class TinyTransformer(nn.Module):
    """小型Transformer模型，用于演示"""
    
    def __init__(self, 
                 vocabSize: int = 10000,
                 embedDim: int = 256,
                 numHeads: int = 8,
                 numLayers: int = 4,
                 ffnDim: int = 1024,
                 maxSeqLen: int = 128,
                 numClasses: int = 10,
                 dropout: float = 0.1):
        super(TinyTransformer, self).__init__()
        
        self.embedDim = embedDim
        self.tokenEmbedding = nn.Embedding(vocabSize, embedDim)
        self.positionEmbedding = nn.Embedding(maxSeqLen, embedDim)
        self.dropout = nn.Dropout(dropout)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(embedDim, numHeads, ffnDim, dropout)
            for _ in range(numLayers)
        ])
        
        self.norm = nn.LayerNorm(embedDim)
        self.fc = nn.Linear(embedDim, numClasses)
        
    def forward(self, x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batchSize, seqLen = x.shape
        
        # 生成位置索引
        positions = torch.arange(0, seqLen, device=x.device).unsqueeze(0)
        positions = positions.expand(batchSize, seqLen)
        
        # Token嵌入 + 位置嵌入
        x = self.tokenEmbedding(x) + self.positionEmbedding(positions)
        x = self.dropout(x)
        
        # Transformer块
        for block in self.blocks:
            x = block(x, mask)
        
        x = self.norm(x)
        
        # 使用[CLS] token（第一个位置）进行分类
        x = x[:, 0, :]
        x = self.fc(x)
        
        return x


def createModel(modelName: str, numClasses: int = 10) -> nn.Module:
    """
    创建模型的工厂函数
    
    Args:
        modelName: 模型名称 ('simple', 'resnet18', 'transformer')
        numClasses: 分类数量
        
    Returns:
        PyTorch模型
    """
    models = {
        'simple': lambda: SimpleNet(numClasses),
        'resnet18': lambda: ResNet18(numClasses),
        'transformer': lambda: TinyTransformer(numClasses=numClasses),
    }
    
    if modelName.lower() not in models:
        raise ValueError(f"Unknown model: {modelName}. "
                        f"Available: {list(models.keys())}")
    
    return models[modelName.lower()]()


if __name__ == "__main__":
    # 测试模型
    print("测试SimpleNet...")
    model = SimpleNet(numClasses=10)
    x = torch.randn(4, 3, 32, 32)
    y = model(x)
    print(f"输入形状: {x.shape}, 输出形状: {y.shape}")
    
    print("\n测试ResNet18...")
    model = ResNet18(numClasses=10)
    y = model(x)
    print(f"输入形状: {x.shape}, 输出形状: {y.shape}")
    
    print("\n测试TinyTransformer...")
    model = TinyTransformer(numClasses=10)
    x = torch.randint(0, 1000, (4, 128))
    y = model(x)
    print(f"输入形状: {x.shape}, 输出形状: {y.shape}")
    
    print("\n所有模型测试通过！")
