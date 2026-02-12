"""
第三章：Triton - 向量加法

本示例演示最简单的Triton kernel：
1. 理解Triton编程模型
2. 实现向量加法kernel
3. 对比PyTorch原生实现
4. 学习基础的Triton语法

运行: python 01_vector_add.py

Triton是一个用于编写高效GPU kernel的Python DSL，
比CUDA C++更简单，性能接近手写CUDA。
"""

import torch
import triton
import triton.language as tl
import time
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))


@triton.jit
def vectorAddKernel(
    xPtr,  # 输入指针x
    yPtr,  # 输入指针y
    outputPtr,  # 输出指针
    n,  # 向量长度
    BLOCK_SIZE: tl.constexpr,  # block大小（编译时常量）
):
    """
    Triton kernel: 向量加法 output = x + y
    
    每个program处理BLOCK_SIZE个元素
    """
    # 获取当前program的ID
    pid = tl.program_id(axis=0)
    
    # 计算当前program处理的元素范围
    blockStart = pid * BLOCK_SIZE
    offsets = blockStart + tl.arange(0, BLOCK_SIZE)
    
    # 创建mask，处理不是BLOCK_SIZE整数倍的情况
    mask = offsets < n
    
    # 从全局内存加载数据
    x = tl.load(xPtr + offsets, mask=mask)
    y = tl.load(yPtr + offsets, mask=mask)
    
    # 执行计算
    output = x + y
    
    # 将结果写回全局内存
    tl.store(outputPtr + offsets, output, mask=mask)


def vectorAddTriton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """使用Triton实现的向量加法"""
    # 确保输入在GPU上
    assert x.is_cuda and y.is_cuda
    assert x.shape == y.shape
    
    n = x.numel()
    output = torch.empty_like(x)
    
    # 选择block size
    BLOCK_SIZE = 1024
    
    # 计算需要的block数量（向上取整）
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    
    # 启动kernel
    vectorAddKernel[grid](x, y, output, n, BLOCK_SIZE)
    
    return output


def vectorAddPytorch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """PyTorch原生实现"""
    return x + y


def benchmark(func, x, y, name="Function", numWarmup=10, numIters=100):
    """性能测试"""
    # 预热
    for _ in range(numWarmup):
        _ = func(x, y)
    
    torch.cuda.synchronize()
    
    # 测量
    startTime = time.perf_counter()
    for _ in range(numIters):
        result = func(x, y)
    torch.cuda.synchronize()
    endTime = time.perf_counter()
    
    avgTime = (endTime - startTime) / numIters * 1000  # ms
    
    return result, avgTime


def main():
    print("="*70)
    print("Triton 教程 - 向量加法")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备，Triton需要GPU")
        return
    
    print("""
Triton是什么？
- 用Python编写GPU kernel的领域特定语言(DSL)
- 自动处理内存合并、共享内存等底层优化
- 性能接近手写CUDA，但代码简单得多

向量加法是最简单的并行操作：
    output[i] = x[i] + y[i]
    
让我们用Triton实现它！
    """)
    
    # 创建测试数据
    device = 'cuda'
    n = 10_000_000  # 1000万个元素
    
    print(f"创建测试数据...")
    print(f"  向量长度: {n:,}")
    print(f"  数据大小: {n * 4 / 1024 / 1024:.2f} MB (float32)")
    
    x = torch.randn(n, device=device, dtype=torch.float32)
    y = torch.randn(n, device=device, dtype=torch.float32)
    
    # 验证正确性
    print(f"\n1. 验证正确性...")
    pytorchResult = vectorAddPytorch(x, y)
    tritonResult = vectorAddTriton(x, y)
    
    isCorrect = torch.allclose(pytorchResult, tritonResult, rtol=1e-5)
    print(f"   结果是否一致: {isCorrect}")
    
    if isCorrect:
        print("   ✓ Triton kernel实现正确！")
    else:
        print("   ✗ 结果不一致，存在bug")
        maxDiff = torch.max(torch.abs(pytorchResult - tritonResult)).item()
        print(f"   最大差异: {maxDiff}")
        return
    
    # 性能测试
    print(f"\n2. 性能测试...")
    
    # PyTorch
    pytorchResult, pytorchTime = benchmark(
        vectorAddPytorch, x, y, 
        name="PyTorch",
        numWarmup=10,
        numIters=100
    )
    
    # Triton
    tritonResult, tritonTime = benchmark(
        vectorAddTriton, x, y,
        name="Triton",
        numWarmup=10,
        numIters=100
    )
    
    # 结果对比
    print(f"\n{'='*70}")
    print("性能对比")
    print(f"{'='*70}")
    print(f"{'实现':<15} {'平均时间(ms)':<15} {'带宽(GB/s)':<15}")
    print(f"{'-'*70}")
    
    # 计算带宽（读2个向量，写1个向量，共3*n*4字节）
    bytesTransferred = 3 * n * 4  # bytes
    
    pytorchBandwidth = bytesTransferred / (pytorchTime / 1000) / 1e9
    tritonBandwidth = bytesTransferred / (tritonTime / 1000) / 1e9
    
    print(f"{'PyTorch':<15} {pytorchTime:<15.4f} {pytorchBandwidth:<15.2f}")
    print(f"{'Triton':<15} {tritonTime:<15.4f} {tritonBandwidth:<15.2f}")
    
    speedup = pytorchTime / tritonTime
    print(f"\n加速比: {speedup:.2f}x")
    
    if speedup > 1.1:
        print("✓ Triton实现更快！")
    elif speedup > 0.9:
        print("≈ 性能相当（PyTorch已经很优化了）")
    else:
        print("✗ Triton实现较慢（正常，向量加法太简单）")
    
    # 代码对比
    print(f"\n{'='*70}")
    print("代码对比")
    print(f"{'='*70}")
    print("""
【PyTorch实现】
```python
def vector_add_pytorch(x, y):
    return x + y
```
✓ 极其简单
✓ 自动优化
✗ 无法自定义优化策略

【Triton实现】
```python
@triton.jit
def vector_add_kernel(x_ptr, y_ptr, output_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    
    tl.store(output_ptr + offsets, output, mask=mask)
```
✓ 完全控制
✓ 可以进行kernel融合等高级优化
✗ 代码稍复杂
    """)
    
    # 关键概念解释
    print(f"\n{'='*70}")
    print("Triton关键概念")
    print(f"{'='*70}")
    print("""
1. **Program ID (pid)**:
   - 每个program（线程块）有唯一的ID
   - 用于确定当前program处理哪部分数据
   - pid = tl.program_id(axis=0)

2. **Block Size**:
   - 每个program处理多少个元素
   - 影响性能和占用率
   - 通常选择256/512/1024

3. **Memory Coalescing**:
   - Triton自动处理内存合并访问
   - offsets = block_start + tl.arange(0, BLOCK_SIZE)
   - 连续的线程访问连续的内存

4. **Masking**:
   - 处理边界情况（长度不是block_size的整数倍）
   - mask = offsets < n
   - load和store都使用mask

5. **Grid Launch**:
   - grid定义启动多少个program
   - grid = (triton.cdiv(n, BLOCK_SIZE),)
   - cdiv是向上取整的除法

💡 为什么向量加法Triton不会更快？
   - 向量加法是memory-bound操作
   - 瓶颈在内存带宽，不是计算
   - PyTorch的实现已经接近硬件极限
   - Triton的优势在于复杂操作和kernel融合
    """)
    
    # 练习建议
    print(f"\n{'='*70}")
    print("练习建议")
    print(f"{'='*70}")
    print("""
1. 修改BLOCK_SIZE，观察性能变化
   - 尝试128, 256, 512, 1024
   - 太小：启动开销大
   - 太大：占用率低

2. 实现其他element-wise操作
   - 向量减法: output = x - y
   - 向量乘法: output = x * y
   - ReLU: output = max(0, x)
   - GELU: 更复杂的激活函数

3. 实现fused操作
   - output = (x + y) * z
   - output = relu(x + y)
   - 对比融合前后的性能

📚 下一步:
  - 02_matrix_mul.py: 学习矩阵乘法（更复杂的内存访问模式）
  - 03_fused_attention.py: 学习kernel融合的威力
    """)


if __name__ == "__main__":
    main()
