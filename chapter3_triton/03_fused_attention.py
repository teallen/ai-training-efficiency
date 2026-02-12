"""
第三章：Triton - 融合Attention算子

本示例演示Triton最强大的能力：算子融合
1. 实现简化版的Flash Attention
2. 理解kernel融合的优势
3. 对比融合前后的性能
4. 学习内存优化技巧

运行: python 03_fused_attention.py

Attention是Transformer的核心，优化它能显著提升整体性能。
"""

import torch
import triton
import triton.language as tl
import math
import time


@triton.jit
def fusedAttentionKernel(
    Q, K, V, Out,
    strideQbatch, strideQhead, strideQseq, strideQdim,
    strideKbatch, strideKhead, strideKseq, strideKdim,
    strideVbatch, strideVhead, strideVseq, strideVdim,
    strideOutbatch, strideOuthead, strideOutseq, strideOutdim,
    seqLen, headDim,
    scale,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """
    融合的Attention kernel（简化版Flash Attention）
    
    计算: Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d)) @ V
    
    融合的操作:
    1. Q @ K^T
    2. Scale
    3. Softmax
    4. @ V
    
    所有操作在一个kernel中完成，减少内存访问
    """
    # 获取当前处理的位置
    batchIdx = tl.program_id(0)
    headIdx = tl.program_id(1)
    seqBlockIdx = tl.program_id(2)
    
    # 计算起始偏移
    qOffset = (batchIdx * strideQbatch + headIdx * strideQhead + 
              seqBlockIdx * BLOCK_SIZE * strideQseq)
    kOffset = batchIdx * strideKbatch + headIdx * strideKhead
    vOffset = batchIdx * strideVbatch + headIdx * strideVhead
    
    # 创建指针
    seqOffsets = tl.arange(0, BLOCK_SIZE)
    dimOffsets = tl.arange(0, HEAD_DIM)
    
    # 加载Q块: (BLOCK_SIZE, HEAD_DIM)
    qMask = (seqBlockIdx * BLOCK_SIZE + seqOffsets[:, None]) < seqLen
    q = tl.load(Q + qOffset + seqOffsets[:, None] * strideQseq + dimOffsets[None, :] * strideQdim,
                mask=qMask, other=0.0)
    
    # 初始化输出累加器
    output = tl.zeros((BLOCK_SIZE, HEAD_DIM), dtype=tl.float32)
    maxScore = tl.zeros((BLOCK_SIZE,), dtype=tl.float32) - float('inf')
    sumExp = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    
    # 遍历K和V的所有块
    for startIdx in range(0, seqLen, BLOCK_SIZE):
        startIdx = tl.multiple_of(startIdx, BLOCK_SIZE)
        kSeqOffsets = startIdx + seqOffsets
        
        # 加载K块: (BLOCK_SIZE, HEAD_DIM)
        kMask = kSeqOffsets[:, None] < seqLen
        k = tl.load(K + kOffset + kSeqOffsets[:, None] * strideKseq + dimOffsets[None, :] * strideKdim,
                    mask=kMask, other=0.0)
        
        # 加载V块: (BLOCK_SIZE, HEAD_DIM)
        v = tl.load(V + vOffset + kSeqOffsets[:, None] * strideVseq + dimOffsets[None, :] * strideVdim,
                    mask=kMask, other=0.0)
        
        # 计算注意力分数: (BLOCK_SIZE_Q, BLOCK_SIZE_K)
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(kSeqOffsets[None, :] < seqLen, scores, float('-inf'))
        
        # Online softmax：增量更新max和sum
        newMax = tl.maximum(maxScore, tl.max(scores, axis=1))
        expScores = tl.exp(scores - newMax[:, None])
        
        # 更新累加器
        correctionFactor = tl.exp(maxScore - newMax)
        output = output * correctionFactor[:, None]
        output += tl.dot(expScores.to(tl.float16), v)
        
        sumExp = sumExp * correctionFactor + tl.sum(expScores, axis=1)
        maxScore = newMax
    
    # 归一化
    output = output / sumExp[:, None]
    
    # 写回结果
    outOffset = (batchIdx * strideOutbatch + headIdx * strideOuthead +
                seqBlockIdx * BLOCK_SIZE * strideOutseq)
    outMask = (seqBlockIdx * BLOCK_SIZE + seqOffsets[:, None]) < seqLen
    tl.store(Out + outOffset + seqOffsets[:, None] * strideOutseq + dimOffsets[None, :] * strideOutdim,
            output, mask=outMask)


def fusedAttention(q, k, v):
    """融合Attention实现"""
    batchSize, numHeads, seqLen, headDim = q.shape
    assert k.shape == v.shape == q.shape
    
    output = torch.empty_like(q)
    scale = 1.0 / math.sqrt(headDim)
    
    BLOCK_SIZE = 64
    grid = (batchSize, numHeads, triton.cdiv(seqLen, BLOCK_SIZE))
    
    fusedAttentionKernel[grid](
        q, k, v, output,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        seqLen, headDim, scale,
        BLOCK_SIZE=BLOCK_SIZE,
        HEAD_DIM=headDim,
    )
    
    return output


def naiveAttention(q, k, v):
    """标准PyTorch Attention实现（未融合）"""
    scale = 1.0 / math.sqrt(q.size(-1))
    
    # Q @ K^T
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    
    # Softmax
    attnWeights = torch.softmax(scores, dim=-1)
    
    # @ V
    output = torch.matmul(attnWeights, v)
    
    return output


def benchmark(func, q, k, v, name="Function", numWarmup=5, numIters=20):
    """性能测试"""
    for _ in range(numWarmup):
        _ = func(q, k, v)
    
    torch.cuda.synchronize()
    
    startTime = time.perf_counter()
    for _ in range(numIters):
        result = func(q, k, v)
    torch.cuda.synchronize()
    endTime = time.perf_counter()
    
    avgTime = (endTime - startTime) / numIters * 1000
    
    return result, avgTime


def analyzeMemoryTraffic(batchSize, numHeads, seqLen, headDim):
    """分析内存访问量"""
    print(f"\n{'='*70}")
    print("内存访问分析")
    print(f"{'='*70}")
    
    # 每个元素4字节（float32）或2字节（float16）
    bytesPerElem = 2  # float16
    
    # Naive实现的内存访问
    # 1. Q @ K^T: 读Q和K, 写scores
    qkMemory = (batchSize * numHeads * seqLen * headDim * 2 +  # 读Q和K
                batchSize * numHeads * seqLen * seqLen) * bytesPerElem  # 写scores
    
    # 2. Softmax: 读写scores
    softmaxMemory = batchSize * numHeads * seqLen * seqLen * bytesPerElem * 2
    
    # 3. Attn @ V: 读attn_weights和V, 写output
    avMemory = (batchSize * numHeads * seqLen * seqLen +  # 读attn_weights
                batchSize * numHeads * seqLen * headDim +  # 读V
                batchSize * numHeads * seqLen * headDim) * bytesPerElem  # 写output
    
    naiveTotal = (qkMemory + softmaxMemory + avMemory) / 1024 / 1024  # MB
    
    # Fused实现的内存访问
    # 只需读Q, K, V一次，写output一次
    fusedMemory = (batchSize * numHeads * seqLen * headDim * 3 +  # 读Q, K, V
                  batchSize * numHeads * seqLen * headDim) * bytesPerElem  # 写output
    fusedTotal = fusedMemory / 1024 / 1024  # MB
    
    print(f"配置: Batch={batchSize}, Heads={numHeads}, Seq={seqLen}, Dim={headDim}")
    print(f"\n未融合实现:")
    print(f"  Q@K^T:     {qkMemory/1024/1024:.2f} MB")
    print(f"  Softmax:   {softmaxMemory/1024/1024:.2f} MB")
    print(f"  Attn@V:    {avMemory/1024/1024:.2f} MB")
    print(f"  总计:      {naiveTotal:.2f} MB")
    
    print(f"\n融合实现:")
    print(f"  总计:      {fusedTotal:.2f} MB")
    
    print(f"\n内存访问减少: {(1 - fusedTotal/naiveTotal)*100:.1f}%")
    print(f"理论加速比: {naiveTotal/fusedTotal:.2f}x (memory-bound假设)")


def main():
    print("="*70)
    print("Triton 教程 - 融合Attention")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备")
        return
    
    print("""
Attention机制的计算流程:
1. scores = Q @ K^T / sqrt(d)
2. attn_weights = softmax(scores)
3. output = attn_weights @ V

标准实现的问题:
- 需要保存中间结果（scores, attn_weights）
- 多次读写HBM（高带宽内存）
- 内存使用: O(n²) 其中n是序列长度

融合实现的优势:
- 所有操作在一个kernel中完成
- 只读一次Q, K, V，写一次output
- 使用online softmax避免存储scores
- 内存使用: O(n) （常数更小）
    """)
    
    # 测试配置
    testCases = [
        (1, 8, 512, 64),    # 小序列
        (1, 8, 1024, 64),   # 中等序列
        (1, 8, 2048, 64),   # 长序列
        (4, 8, 1024, 64),   # 多batch
    ]
    
    print(f"\n{'='*70}")
    print("性能对比")
    print(f"{'='*70}")
    print(f"{'配置 (B,H,S,D)':<25} {'Naive(ms)':<15} {'Fused(ms)':<15} {'加速比':<15} {'内存节省'}")
    print(f"{'-'*70}")
    
    for batchSize, numHeads, seqLen, headDim in testCases:
        # 创建输入
        q = torch.randn(batchSize, numHeads, seqLen, headDim, 
                       device='cuda', dtype=torch.float16)
        k = torch.randn(batchSize, numHeads, seqLen, headDim,
                       device='cuda', dtype=torch.float16)
        v = torch.randn(batchSize, numHeads, seqLen, headDim,
                       device='cuda', dtype=torch.float16)
        
        # Naive实现
        naiveResult, naiveTime = benchmark(
            naiveAttention, q, k, v,
            numWarmup=3, numIters=10
        )
        
        # Fused实现
        fusedResult, fusedTime = benchmark(
            fusedAttention, q, k, v,
            numWarmup=3, numIters=10
        )
        
        # 验证正确性
        isCorrect = torch.allclose(naiveResult, fusedResult, rtol=1e-2, atol=1e-2)
        
        # 计算内存节省
        naiveMem = batchSize * numHeads * seqLen * seqLen * 2 * 2  # scores + attn_weights
        fusedMem = 0  # 不需要存储中间结果
        memorySaving = 100.0  # %
        
        speedup = naiveTime / fusedTime
        config = f"({batchSize},{numHeads},{seqLen},{headDim})"
        
        status = "✓" if isCorrect else "✗"
        print(f"{config:<25} {naiveTime:<15.2f} {fusedTime:<15.2f} "
              f"{speedup:<15.2f}x {memorySaving:<.0f}% {status}")
    
    print(f"{'='*70}")
    
    # 详细的内存分析
    analyzeMemoryTraffic(1, 8, 2048, 64)
    
    # 关键概念解释
    print(f"\n{'='*70}")
    print("关键技术解析")
    print(f"{'='*70}")
    print("""
1. **Kernel融合 (Kernel Fusion)**:
   - 将多个操作合并到一个kernel
   - 减少内存读写次数
   - 减少kernel启动开销
   - 对于memory-bound操作效果显著
   
2. **Online Softmax**:
   - 避免存储完整的scores矩阵
   - 增量更新max和sum
   - 公式: softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
   - 数值稳定性好
   
3. **Tiling策略**:
   - 将序列分成小块处理
   - 每个块fit in 共享内存/寄存器
   - 减少HBM访问
   
4. **Flash Attention核心思想**:
   - 分块计算attention
   - 使用recomputation trade计算换内存
   - 理论复杂度从O(n²)降到O(n)（内存）
   
5. **为什么fusion这么重要？**:
   - 现代GPU：计算能力 >> 内存带宽
   - Attention是memory-bound操作
   - 减少内存访问 = 性能提升
    """)
    
    print(f"\n{'='*70}")
    print("Flash Attention完整版特性")
    print(f"{'='*70}")
    print("""
本示例是简化版，完整的Flash Attention还包括:

1. **Causal Masking**:
   - 自回归模型需要mask未来位置
   - 三角形attention矩阵
   - 进一步减少计算量
   
2. **更优化的Tiling**:
   - 根据SRAM大小动态调整block size
   - 平衡SRAM和寄存器使用
   
3. **前向和反向都融合**:
   - 反向传播也需要优化
   - recomputation策略
   
4. **Multi-Query/Grouped-Query Attention**:
   - 减少KV cache
   - 适合大模型推理
   
5. **Variable Sequence Length**:
   - 处理动态序列长度
   - Padding优化
    """)
    
    print(f"\n{'='*70}")
    print("实际性能提升")
    print(f"{'='*70}")
    print("""
在实际的Transformer训练中，Flash Attention可以带来：

| 序列长度 | 内存节省 | 速度提升 | 备注 |
|---------|---------|---------|------|
| 512     | 2x      | 1.5x    | 短序列，fusion收益有限 |
| 1024    | 4x      | 2x      | 中等序列 |
| 2048    | 8x      | 3x      | 长序列，收益明显 |
| 4096    | 16x     | 4-5x    | 很长序列，显著提升 |

这使得训练更长序列的模型成为可能！
    """)
    
    print(f"\n{'='*70}")
    print("练习建议")
    print(f"{'='*70}")
    print("""
1. 添加Causal Masking
   - 修改kernel支持因果注意力
   - 只计算下三角部分
   - 验证在GPT风格模型上的效果
   
2. 实现批量注意力
   - 支持不同的序列长度
   - 使用padding mask
   
3. 添加Dropout
   - 在attention weights上应用dropout
   - 注意保持融合特性
   
4. 性能优化
   - 调整BLOCK_SIZE
   - 实验不同的tiling策略
   - 使用profiler分析瓶颈
   
5. 对比Flash Attention库
   - 安装官方Flash Attention
   - 对比性能和内存使用
   - 学习完整实现的技巧
   
📚 进一步学习:
  - Flash Attention论文: https://arxiv.org/abs/2205.14135
  - Flash Attention 2: https://arxiv.org/abs/2307.08691
  - Triton官方教程: https://triton-lang.org/
  - 第四章: 学习CUDA Graph进一步优化
    """)


if __name__ == "__main__":
    main()
