"""
第四章：CUDA Graph - 动态场景处理

本示例演示如何在动态场景中使用CUDA Graph：
1. 处理可变的序列长度
2. 条件执行和分支
3. Make/Update graph模式
4. 实际应用技巧

运行: python 03_dynamic_cuda_graph.py

虽然CUDA Graph要求静态，但有技巧可以处理一定的动态性。
"""

import torch
import torch.nn as nn
import time
import sys
from pathlib import Path

# 添加common模块到路径
sys.path.append(str(Path(__file__).parent.parent))
from common.models import SimpleNet


def demonstrateMultipleGraphsForDynamicShapes():
    """使用多个graphs处理不同shapes"""
    print("="*70)
    print("策略1: 为不同shapes创建多个graphs")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备")
        return
    
    print("""
思路:
- 预先为常见的shapes创建graphs
- 运行时根据输入shape选择对应的graph
- 对于不常见的shape，fallback到eager mode
    """)
    
    device = 'cuda'
    model = SimpleNet(numClasses=10).to(device)
    model.eval()
    
    # 为常见batch sizes创建graphs
    commonBatchSizes = [1, 2, 4, 8, 16, 32, 64]
    graphCache = {}
    staticInputCache = {}
    
    print(f"\n预创建graphs...")
    with torch.no_grad():
        for bs in commonBatchSizes:
            x = torch.randn(bs, 3, 32, 32, device=device)
            _ = model(x)  # 预热
            
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = model(x)
            
            graphCache[bs] = graph
            staticInputCache[bs] = x
            print(f"  ✓ Batch size {bs}")
    
    print(f"\n测试推理...")
    
    # 模拟不同的batch sizes
    testBatchSizes = [1, 4, 7, 8, 16, 20, 32]
    
    with torch.no_grad():
        for bs in testBatchSizes:
            newData = torch.randn(bs, 3, 32, 32, device=device)
            
            if bs in graphCache:
                # 使用cached graph
                staticInputCache[bs].copy_(newData)
                graphCache[bs].replay()
                print(f"  Batch {bs:2d}: 使用CUDA Graph")
            else:
                # Fallback to eager
                output = model(newData)
                print(f"  Batch {bs:2d}: Fallback到eager mode (未缓存)")
    
    print("""
优点:
✓ 灵活性好，可以处理多种shapes
✓ 常见shape享受CUDA Graph加速
✓ 不常见shape自动fallback

缺点:
✗ 需要预先知道常见shapes
✗ 内存占用增加（多个graphs）
✗ 首次启动时间长（预创建）
    """)


def demonstratePaddingStrategy():
    """使用padding统一shape"""
    print("\n" + "="*70)
    print("策略2: Padding到固定大小")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
思路:
- 将所有输入pad到固定大小
- 使用单一graph处理
- 在结果中移除padding

适合序列模型（NLP等）
    """)
    
    device = 'cuda'
    
    # 简单的序列模型
    class SimpleRNN(nn.Module):
        def __init__(self, inputDim=64, hiddenDim=128):
            super().__init__()
            self.rnn = nn.GRU(inputDim, hiddenDim, batch_first=True)
        
        def forward(self, x, lengths=None):
            output, hidden = self.rnn(x)
            # 取最后一个时间步
            if lengths is not None:
                # 根据实际长度取值
                batch_size = x.size(0)
                last_outputs = output[range(batch_size), lengths - 1]
            else:
                last_outputs = output[:, -1, :]
            return last_outputs
    
    model = SimpleRNN().to(device)
    model.eval()
    
    # 固定的最大序列长度
    MAX_SEQ_LEN = 128
    BATCH_SIZE = 4
    INPUT_DIM = 64
    
    # 创建static tensors
    staticX = torch.zeros(BATCH_SIZE, MAX_SEQ_LEN, INPUT_DIM, device=device)
    staticLengths = torch.full((BATCH_SIZE,), MAX_SEQ_LEN, dtype=torch.long, device=device)
    
    # 捕获graph
    with torch.no_grad():
        _ = model(staticX, staticLengths)
        
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model(staticX)
    
    print(f"\nGraph已创建 (max_seq_len={MAX_SEQ_LEN})")
    
    # 测试不同长度的序列
    print(f"\n处理不同长度的序列...")
    
    testLengths = [32, 64, 96, 128]
    
    with torch.no_grad():
        for seqLen in testLengths:
            # 生成实际长度的数据
            actualData = torch.randn(BATCH_SIZE, seqLen, INPUT_DIM, device=device)
            
            # Pad到MAX_SEQ_LEN
            if seqLen < MAX_SEQ_LEN:
                padded = torch.zeros(BATCH_SIZE, MAX_SEQ_LEN, INPUT_DIM, device=device)
                padded[:, :seqLen, :] = actualData
            else:
                padded = actualData
            
            # 更新static tensor
            staticX.copy_(padded)
            staticLengths.fill_(seqLen)
            
            # 重放graph
            graph.replay()
            
            print(f"  序列长度 {seqLen:3d}: 已处理")
    
    print("""
优点:
✓ 单一graph，内存占用小
✓ 代码简单
✓ 适合序列长度变化不大的场景

缺点:
✗ 短序列会有计算浪费
✗ 需要额外的padding/unpadding开销
✗ 可能影响batch norm等层的行为
    """)


def demonstrateMakeGraphAPI():
    """使用make_graphed_callables API"""
    print("\n" + "="*70)
    print("策略3: 使用make_graphed_callables (高级)")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
PyTorch提供了make_graphed_callables API：
- 自动管理graph的创建和更新
- 支持一定程度的动态性
- 更高层的抽象
    """)
    
    device = 'cuda'
    model = SimpleNet(numClasses=10).to(device)
    model.eval()
    
    # 使用make_graphed_callables
    batchSize = 4
    sampleInput = torch.randn(batchSize, 3, 32, 32, device=device)
    
    print(f"\n使用make_graphed_callables...")
    
    # 创建graphed版本的模型
    graphedModel = torch.cuda.make_graphed_callables(
        model,
        (sampleInput,)
    )
    
    print(f"  ✓ Graphed model已创建")
    
    # 使用graphed model
    print(f"\n测试推理...")
    
    with torch.no_grad():
        for i in range(5):
            x = torch.randn(batchSize, 3, 32, 32, device=device)
            output = graphedModel(x)
            print(f"  推理 {i+1}: output shape = {output.shape}")
    
    print("""
make_graphed_callables的特点:
✓ 自动管理graph
✓ API简单
✓ 适合简单场景

⚠️  注意:
- 仍然需要固定的输入shape
- 不是所有情况都适用
- 较新的API，文档较少
    """)


def demonstrateConditionalExecution():
    """演示条件执行的处理"""
    print("\n" + "="*70)
    print("策略4: 处理条件执行")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("跳过此测试（需要CUDA）")
        return
    
    print("""
问题：模型中有条件分支怎么办？

示例: Dropout在训练和推理时行为不同
    """)
    
    device = 'cuda'
    
    class ModelWithDropout(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(100, 100)
            self.dropout = nn.Dropout(0.5)
            self.fc2 = nn.Linear(100, 10)
        
        def forward(self, x):
            x = self.fc1(x)
            x = torch.relu(x)
            x = self.dropout(x)  # 训练和推理行为不同
            x = self.fc2(x)
            return x
    
    model = ModelWithDropout().to(device)
    
    # 方案1: 分别为train和eval创建graphs
    print(f"\n方案1: 分别为训练和推理创建graphs")
    
    x = torch.randn(4, 100, device=device)
    
    # Training graph
    model.train()
    _ = model(x)
    trainGraph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(trainGraph):
        trainOutput = model(x)
    print(f"  ✓ Training graph已创建")
    
    # Eval graph
    model.eval()
    with torch.no_grad():
        _ = model(x)
        evalGraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(evalGraph):
            evalOutput = model(x)
    print(f"  ✓ Eval graph已创建")
    
    # 使用
    print(f"\n使用:")
    print(f"  训练时: trainGraph.replay()")
    print(f"  推理时: evalGraph.replay()")
    
    # 方案2: 移除动态行为
    print(f"\n方案2: 移除或固定动态行为")
    
    class StaticModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(100, 100)
            # 不使用Dropout，或使用固定的dropout mask
            self.fc2 = nn.Linear(100, 10)
        
        def forward(self, x):
            x = self.fc1(x)
            x = torch.relu(x)
            # 没有dropout
            x = self.fc2(x)
            return x
    
    print(f"  ✓ 移除Dropout，使模型完全静态")
    
    print("""
总结:
- 条件分支需要在捕获时确定
- 为不同分支创建不同的graphs
- 或者移除/固定动态行为
    """)


def demonstrateBestPractices():
    """最佳实践总结"""
    print("\n" + "="*70)
    print("动态场景的最佳实践")
    print("="*70)
    
    print("""
1. **优先级排序**:
   高优先级使用CUDA Graph:
   - 推理服务（shape通常固定）
   - 小batch场景
   - 延迟敏感的应用
   
   低优先级:
   - 研究/开发阶段
   - 高度动态的模型
   - Shape频繁变化

2. **混合策略**:
   if batch_size in graph_cache:
       use_cuda_graph()
   else:
       use_eager_mode()

3. **分析和监控**:
   - 记录shape分布
   - 为常见shapes创建graphs
   - 监控cache命中率

4. **内存管理**:
   - 限制cache的graph数量
   - LRU淘汰不常用的graphs
   - 权衡内存和性能

5. **测试和验证**:
   - 对比eager mode验证正确性
   - 测试边界情况
   - 确保所有code path都被测试

6. **文档和注释**:
   - 明确标注哪些部分使用了CUDA Graph
   - 说明静态假设
   - 记录fallback逻辑

7. **性能基准**:
   - 测量实际的加速比
   - 考虑graph创建的成本
   - 只在收益明显时使用
    """)


def main():
    print("="*70)
    print("CUDA Graph 动态场景处理")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ 未检测到CUDA设备")
        return
    
    print("""
CUDA Graph的核心限制：静态性
- 固定的内存地址
- 固定的tensor shapes
- 固定的控制流

但实际应用往往是动态的：
- 变化的batch size
- 可变的序列长度
- 条件分支

如何平衡？本章介绍几种策略。
    """)
    
    # 运行示例
    demonstrateMultipleGraphsForDynamicShapes()
    demonstratePaddingStrategy()
    demonstrateMakeGraphAPI()
    demonstrateConditionalExecution()
    demonstrateBestPractices()
    
    # 总结
    print("\n" + "="*70)
    print("关键要点总结")
    print("="*70)
    print("""
🎯 处理动态性的四大策略:

1. **多Graph缓存**
   - 为常见shapes预创建graphs
   - 运行时选择或fallback
   - 平衡灵活性和性能
   ✓ 最通用的方案

2. **Padding统一**
   - Pad到固定大小
   - 单一graph处理
   - 适合序列模型
   ✓ 内存开销小

3. **高级API**
   - make_graphed_callables
   - 自动管理
   - 简化使用
   ✓ 代码简洁

4. **分离动态部分**
   - 静态部分用graph
   - 动态部分用eager
   - 组合使用
   ✓ 灵活性最高

📊 选择指南:

| 场景 | 推荐策略 | 备注 |
|------|---------|------|
| 推理服务 | 多Graph缓存 | 预知常见shapes |
| NLP模型 | Padding | 序列长度变化 |
| 简单场景 | make_graphed_callables | API简单 |
| 复杂动态 | 分离动态部分 | 最大灵活性 |

⚠️  注意事项:
1. 始终验证正确性
2. 测量实际性能收益
3. 考虑内存开销
4. 准备fallback机制

💡 实用建议:
1. 从简单开始，逐步优化
2. 先profiling，找真正的瓶颈
3. 不要过早优化
4. 保持代码可维护性

📚 综合应用:
- 结合torch.compile
- 结合Triton自定义kernel
- 结合profiler分析
- 见第五章：综合实战
    """)


if __name__ == "__main__":
    main()
