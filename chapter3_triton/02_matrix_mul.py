"""
第三章：Triton - 矩阵乘法

本示例演示更复杂的Triton kernel：
1. 实现矩阵乘法
2. 理解tiling和blocking
3. 使用共享内存优化
4. Autotune自动调优

运行: python 02_matrix_mul.py

矩阵乘法是深度学习的核心操作，也是展示Triton优势的绝佳例子。
"""

import torch
import triton
import triton.language as tl
import time


@triton.jit
def matmulKernel(
    # 指针
    aPtr, bPtr, cPtr,
    # 矩阵维度
    M, N, K,
    # 步长（用于处理非连续张量）
    strideAm, strideAk,
    strideBk, strideBn,
    strideCm, strideCn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Triton矩阵乘法kernel
    
    计算 C = A @ B
    其中 A: (M, K), B: (K, N), C: (M, N)
    """
    # Program ID
    pid = tl.program_id(axis=0)
    numPidM = tl.cdiv(M, BLOCK_SIZE_M)
    numPidN = tl.cdiv(N, BLOCK_SIZE_N)
    numPidInGroup = GROUP_SIZE_M * numPidN
    groupId = pid // numPidInGroup
    firstPidM = groupId * GROUP_SIZE_M
    groupSizeM = min(numPidM - firstPidM, GROUP_SIZE_M)
    pidM = firstPidM + (pid % groupSizeM)
    pidN = (pid % numPidInGroup) // groupSizeM
    
    # 创建指针偏移
    offsAm = (pidM * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offsBn = (pidN * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offsK = tl.arange(0, BLOCK_SIZE_K)
    
    aPtr = aPtr + (offsAm[:, None] * strideAm + offsK[None, :] * strideAk)
    bPtr = bPtr + (offsK[:, None] * strideBk + offsBn[None, :] * strideBn)
    
    # 初始化累加器
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    # 循环累加
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # 加载A和B的块
        a = tl.load(aPtr, mask=offsK[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(bPtr, mask=offsK[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        
        # 执行矩阵乘法
        accumulator += tl.dot(a, b)
        
        # 推进指针到下一个块
        aPtr += BLOCK_SIZE_K * strideAk
        bPtr += BLOCK_SIZE_K * strideBk
    
    c = accumulator.to(tl.float16)
    
    # 写回结果
    offsC_m = pidM * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offsC_n = pidN * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    cPtr = cPtr + strideC_m * offsC_m[:, None] + strideCn * offsC_n[None, :]
    cMask = (offsC_m[:, None] < M) & (offsC_n[None, :] < N)
    tl.store(cPtr, c, mask=cMask)


# 使用autotune自动选择最优配置
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmulKernelAutotune(
    aPtr, bPtr, cPtr,
    M, N, K,
    strideAm, strideAk,
    strideBk, strideBn,
    strideCm, strideCn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """带autotune的矩阵乘法kernel"""
    pid = tl.program_id(axis=0)
    numPidM = tl.cdiv(M, BLOCK_SIZE_M)
    numPidN = tl.cdiv(N, BLOCK_SIZE_N)
    numPidInGroup = GROUP_SIZE_M * numPidN
    groupId = pid // numPidInGroup
    firstPidM = groupId * GROUP_SIZE_M
    groupSizeM = min(numPidM - firstPidM, GROUP_SIZE_M)
    pidM = firstPidM + (pid % groupSizeM)
    pidN = (pid % numPidInGroup) // groupSizeM
    
    offsAm = (pidM * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offsBn = (pidN * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offsK = tl.arange(0, BLOCK_SIZE_K)
    
    aPtr = aPtr + (offsAm[:, None] * strideAm + offsK[None, :] * strideAk)
    bPtr = bPtr + (offsK[:, None] * strideBk + offsBn[None, :] * strideBn)
    
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(aPtr, mask=offsK[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(bPtr, mask=offsK[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator += tl.dot(a, b)
        aPtr += BLOCK_SIZE_K * strideAk
        bPtr += BLOCK_SIZE_K * strideBk
    
    c = accumulator.to(tl.float16)
    
    offsC_m = pidM * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offsC_n = pidN * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    cPtr = cPtr + strideCm * offsC_m[:, None] + strideCn * offsC_n[None, :]
    cMask = (offsC_m[:, None] < M) & (offsC_n[None, :] < N)
    tl.store(cPtr, c, mask=cMask)


def matmulTriton(a, b):
    """Triton矩阵乘法封装"""
    assert a.shape[1] == b.shape[0], "维度不匹配"
    assert a.is_cuda and b.is_cuda
    assert a.is_contiguous() and b.is_contiguous()
    
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    
    # 配置grid
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),
    )
    
    # 启动kernel
    matmulKernelAutotune[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )
    
    return c


def benchmark(func, a, b, name="Function", numWarmup=10, numIters=100):
    """性能测试"""
    for _ in range(numWarmup):
        _ = func(a, b)
    
    torch.cuda.synchronize()
    
    startTime = time.perf_counter()
    for _ in range(numIters):
        result = func(a, b)
    torch.cuda.synchronize()
    endTime = time.perf_counter()
    
    avgTime = (endTime - startTime) / numIters * 1000
    
    return result, avgTime


def main():
    print("="*70)
    print("Triton 教程 - 矩阵乘法")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备")
        return
    
    print("""
矩阵乘法是深度学习的核心操作：
- 线性层: Y = XW
- 注意力机制: Attention = softmax(QK^T)V
- 卷积也可以表示为矩阵乘法

优化矩阵乘法的关键：
1. Tiling: 将大矩阵分块处理
2. 共享内存: 减少全局内存访问
3. 内存合并: 连续访问提高带宽
4. 计算/访存比: 平衡计算和内存访问
    """)
    
    # 测试不同大小的矩阵
    testCases = [
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
    ]
    
    print(f"\n性能对比")
    print(f"{'='*80}")
    print(f"{'矩阵大小':<20} {'PyTorch(ms)':<15} {'Triton(ms)':<15} {'加速比':<15} {'TFLOPS'}")
    print(f"{'-'*80}")
    
    for M, N, K in testCases:
        # 创建随机矩阵
        a = torch.randn((M, K), device='cuda', dtype=torch.float16)
        b = torch.randn((K, N), device='cuda', dtype=torch.float16)
        
        # PyTorch实现
        pytorchResult, pytorchTime = benchmark(
            torch.matmul, a, b,
            numWarmup=5, numIters=20
        )
        
        # Triton实现
        tritonResult, tritonTime = benchmark(
            matmulTriton, a, b,
            numWarmup=5, numIters=20
        )
        
        # 验证正确性
        isCorrect = torch.allclose(pytorchResult, tritonResult, rtol=1e-2, atol=1e-2)
        if not isCorrect:
            print(f"\n⚠️  警告: {M}x{N}x{K} 结果不一致")
            maxDiff = torch.max(torch.abs(pytorchResult - tritonResult)).item()
            print(f"   最大差异: {maxDiff}")
        
        # 计算TFLOPS
        flops = 2 * M * N * K  # 矩阵乘法的浮点操作数
        pytorchTflops = flops / (pytorchTime / 1000) / 1e12
        tritonTflops = flops / (tritonTime / 1000) / 1e12
        
        speedup = pytorchTime / tritonTime
        
        matrixSize = f"{M}x{N}x{K}"
        print(f"{matrixSize:<20} {pytorchTime:<15.2f} {tritonTime:<15.2f} "
              f"{speedup:<15.2f}x {tritonTflops:<.2f}")
    
    print(f"{'='*80}")
    
    # 详细解释
    print(f"\n{'='*70}")
    print("关键概念解释")
    print(f"{'='*70}")
    print("""
1. **Tiling/Blocking**:
   - 将大矩阵分成小块（tiles/blocks）
   - 每个block由一个program处理
   - BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K控制tile大小
   
2. **共享内存**:
   - Triton自动将frequently-accessed数据放入共享内存
   - 减少全局内存访问
   - 提高访存效率
   
3. **向量化**:
   - tl.dot()使用Tensor Core（如果可用）
   - 自动向量化提高计算效率
   
4. **Autotune**:
   - @triton.autotune装饰器
   - 自动尝试多种配置
   - 选择最优的BLOCK_SIZE等参数
   
5. **TFLOPS (万亿次浮点操作/秒)**:
   - 衡量计算性能的指标
   - 矩阵乘法 FLOPS = 2*M*N*K
   - 现代GPU理论峰值: 20-300+ TFLOPS
   
6. **为什么Triton可能不如PyTorch？**
   - PyTorch使用高度优化的cuBLAS/cuDNN
   - NVIDIA投入大量工程优化
   - Triton的优势在于自定义操作和fusion
    """)
    
    print(f"\n{'='*70}")
    print("优化技巧")
    print(f"{'='*70}")
    print("""
1. **选择合适的BLOCK_SIZE**:
   - 太小: 启动开销大，occupancy低
   - 太大: 寄存器/共享内存不足，occupancy低
   - 通常: 64-256之间，使用autotune自动选择
   
2. **优化内存访问模式**:
   - 保证内存合并访问（coalesced access）
   - 使用tl.arange()生成连续偏移
   - 避免strided access
   
3. **利用Tensor Core**:
   - 使用float16/bfloat16数据类型
   - BLOCK_SIZE选择16的倍数
   - tl.dot()会自动使用Tensor Core
   
4. **Group Size**:
   - GROUP_SIZE_M控制block分组
   - 影响L2 cache利用率
   - 通常设为8
   
5. **Pipelining**:
   - num_stages控制软件流水线深度
   - 重叠计算和内存访问
   - 需要权衡寄存器使用
    """)
    
    print(f"\n{'='*70}")
    print("练习建议")
    print(f"{'='*70}")
    print("""
1. 修改autotune配置
   - 添加更多配置组合
   - 观察对性能的影响
   - 理解不同参数的权衡
   
2. 实现矩阵乘法的变体
   - 转置矩阵乘法: A.T @ B
   - 批量矩阵乘法: batch_matmul
   - 融合bias: output = A @ B + bias
   
3. 性能分析
   - 使用Profiler分析Triton kernel
   - 计算理论vs实际TFLOPS
   - 分析内存带宽利用率
   
4. 对比不同数据类型
   - float32 vs float16
   - 使用mixed precision
   
📚 下一步:
  - 03_fused_attention.py: 学习kernel融合的威力
  - 实现Flash Attention风格的优化
    """)


if __name__ == "__main__":
    main()
