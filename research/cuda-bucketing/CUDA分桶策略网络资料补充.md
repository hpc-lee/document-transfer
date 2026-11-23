# CUDA 算子分桶策略补充（基于网络一手资料）

> 本文档补充前两份调研，全部结论来自**联网获取的官方文档、源码与论文**
> 日期：2026-11

---

# 一、最重要的新发现：CUB 的真实分档阈值（源码实证）

## 1.1 CUB Reduce 的分派条件（源码原文）

来源：`NVIDIA/cub` — `cub/device/dispatch/dispatch_reduce.cuh`（第 869 行起）

```cpp
// Chained policy invocation
if (num_items <= (SingleTilePolicyT::BLOCK_THREADS *
                  SingleTilePolicyT::ITEMS_PER_THREAD))
{
    // Small, single tile size
    return InvokeSingleTile<ActivePolicyT>(...);
}
else
{
    // Regular size
    return InvokePasses<ActivePolicyT>(...);
}
```

**关键结论**：
> **分桶的唯一判据是 `num_items <= BLOCK_THREADS × ITEMS_PER_THREAD`**
> 只有两个桶：**单 tile（单 CTA 一次搞定）** vs **多 pass（两阶段）**

## 1.2 各架构的具体数值（源码实证）

来源：同文件 `DeviceReducePolicy` 结构（第 430-520 行）

| 架构 | threads_per_block | items_per_thread | items_per_vec_load | **单 tile 容量** |
|------|------------------|-----------------|-------------------|----------------|
| SM30 (Kepler) | 256 | 20 | 2 | **5,120** |
| SM35 (Kepler) | 256 | 20 | 4 | **5,120** |
| SM60 (Pascal P100) | 256 | 16 | 4 | **4,096** |

**重要洞察**：
1. **每 SM 线程数固定 256**（不是越大越好）
2. **items_per_thread 随架构递减**（20 → 16），因为新架构带宽更高，单线程抓更少数据就能喂饱
3. **单 tile 容量约 4096–5120 元素**——这就是"需要多 pass 还是单 pass"的分界线

**CUB 的注释还给出了实测性能**（可直接参考）：
```
GTX670:  154.0 GB/s  @ 48M 4B items
GTX Titan: 255.1 GB/s @ 48M 4B items (228.7 GB/s @ 192M 1B items)
P100:    591 GB/s    @ 64M 4B items (583 GB/s @ 256M 1B items)
```

---

# 二、cuBLAS 的启发式与缓存机制（官方文档实证）

## 2.1 官方原话（docs.nvidia.com/cuda/cublas/）

> "cuBLASLt uses heuristics to pick the most suitable matmul kernel for execution based on the problem sizes, GPU configuration, and other parameters. **This requires performing some computations on the host CPU, which could take tens of microseconds.**"

> "To overcome this overhead, it is recommended to query the heuristics once using `cublasLtMatmulAlgoGetHeuristic()` and then reuse the result"

## 2.2 Heuristics Cache（这是工业级分桶的核心设计）⭐

官方文档明确描述了缓存机制：

> "cuBLASLt implements a **heuristics cache** that maps matmul problems to kernels previously selected by heuristics. The heuristics cache uses an **LRU-like eviction policy** and is **thread-safe**."

| 参数 | 值 |
|------|-----|
| 默认容量 | **8192 条目** |
| 每条目大小 | 最多 **1024 字节** |
| 控制方式 | `CUBLASLT_HEURISTICS_CACHE_CAPACITY` 环境变量 或 `cublasLtHeuristicsCacheSetCapacity()` |
| 淘汰策略 | LRU-like |

**两条极有价值的官方提示**：

> **提示 1**："Setting capacity to zero disables the cache completely. This can be useful for workloads that do **not have a steady state** and for which cache operations may have higher overhead than regular heuristics computations."

> **提示 2**："The cache is not ideal for performance reasons, so it is sometimes necessary to **increase its capacity 1.5x–2x over the anticipated number of unique matmul problems** to achieve a nearly perfect hit rate."

### 💡 对你的直接建议

这两条提示说明了一个重要的工程权衡：

| 场景 | 建议 |
|------|------|
| **输入 shape 稳定**（如推理服务固定 batch） | ✅ 启用缓存，容量设为唯一 shape 数的 **1.5–2 倍** |
| **输入 shape 高度动态**（如变长序列、动态 batch） | ⚠️ 考虑关闭缓存（设 0），因为缓存命中率低，查找开销反而超过重新计算 |

**kernel 演化场景**：AVO 这类任务每次调用 shape 固定，缓存命中率 100%，是最理想的缓存场景。

## 2.3 一个容易被忽略的细节：split-K 的确定性

官方文档提到：

> "When this type of algorithm is chosen by the cuBLAS heuristics or explicitly by the user, the results of each split is **summed deterministically** into the resulting matrix"

**启示**：split-K 的分桶不只是性能问题，**顺序还会影响数值结果**。如果你的 kernel 要做位级复现（bitwise reproducibility），split-K 的归约顺序必须固定，不能因为 shape 分桶而改变。

---

# 三、Triton 的 autotune 机制（源码实证）

## 3.1 核心接口

来源：`triton-lang/triton` — `python/triton/runtime/autotuner.py`

```python
Autotuner(fn, arg_names, configs, key, reset_to_zero, restore_value,
          pre_hook=None, post_hook=None,
          prune_configs_by: Optional[Dict] = None,
          warmup=None, rep=None, use_cuda_graph=False, do_bench=None,
          cache_results=False)
```

## 3.2 最有价值的设计：配置剪枝（`prune_configs_by`）

官方 docstring 原文：

> `prune_configs_by`: a dict of functions that are used to prune configs, fields:
> - **`perf_model`**: performance model used to predicate running time with different configs, returns running time
> - **`top_k`**: number of configs to bench
> - **`early_config_prune`**: a function used to prune configs...

**这是一个非常关键的设计模式**：

```
完整搜索空间（可能几百个配置）
        ↓  ← early_config_prune（静态规则，如 shared memory 超限直接剔除）
    候选配置集
        ↓  ← perf_model（性能模型预测，如 roofline 估算）
    排序后的 top-K
        ↓  ← 只对 top-K 实测 benchmark
    最优配置
        ↓  ← 按 key 缓存
    cache[key] = best_config
```

**为什么这个设计重要**：纯暴力搜索太慢（CUTLASS 有数万个等价 kernel），纯模型预测不准。**"模型粗筛 + 实测精选"是工业界的共识最优解**。

## 3.3 桶键的设计要点（含一个官方警告）

docstring 里的警告：

> "`key`, `reset_to_zero` and `restore_value` are all documented as lists of argument names. **A name that is not one is silently dropped from the tuning key by `run()`, so a typo makes the kernel tune once and never re-tune.**"

**⚠️ 踩坑警告**：如果 `key=['M','N','K']` 里写错名字（比如写成 `'m'`），不会报错，而是**静默丢弃**——结果 kernel 只 tune 一次，之后永远用同一个配置，性能大幅退化。

**这个坑在我们的分桶实现里同样存在**：要保证分桶键的字段名和实际 shape 变量严格一致。

---

# 四、学术前沿：CUTLASS kernel 选择的量化研究 ⭐

## 4.1 论文信息

**《Hardware-Aware Features for CUTLASS Kernel Selection》**（arXiv:2609.35587，2026-09-28）

## 4.2 关键数据（原文摘要）

> "GPU libraries such as CUTLASS expose **tens of thousands of semantically equivalent kernels** for a single operation, making exhaustive autotuning expensive and execution-free selection difficult."

> "We construct a dataset of **4.9 million CUTLASS kernels** and train gradient-boosted and neural learning-to-rank models"

> "On held-out exhaustive evaluation problems, hardware-aware representations **reduce selection regret by up to 40% relative to structural baselines and 64.2% relative to NVIDIA's matrix-multiply heuristics**."

### 💡 三个重要结论

**1. CUTLASS 单个算子有数万个语义等价的 kernel**
这解释了为什么"穷举 autotune"不现实——搜索空间是几万量级。

**2. NVIDIA 的官方启发式（cuBLAS/cuBLASLt 用的）不是最优**
这篇论文的实测显示，学习型选择器比 NVIDIA 启发式**好 64.2%**（regret 降低）。

**含义**：你如果照抄 cuBLAS 的启发式规则，只能拿到"还不错"而非"最优"。**真正的调优必须自己实测。**

**3. "Hardware-aware features" 是关键
论文的核心贡献是把"候选配置诱导的硬件行为"（如 occupancy、访存次数、tensor core 利用率）**显式建模为特征**，而不是让模型从原始参数去猜。

**对分桶的启示**：分桶键不要只用 `(M,N,K,dtype)` 这种原始参数，**应该用从这些参数推导出的硬件指标**（如 CTA 数、波数、算术强度）。这样阈值才有物理意义，也才能跨架构迁移。

## 4.3 另一篇相关论文：Seer（不规则问题）

**《Seer: Predictive Runtime Kernel Selection for Irregular Problems》**（arXiv:2403.17017）

> "Modern GPUs are designed for regular problems and suffer from **load imbalance** when processing irregular data. Prior to our work, **a domain expert selects the best kernel** to map fine-grained irregular parallelism to a GPU. We instead propose Seer, an abstraction for producing a simple, reproducible, and understandable **decision tree selector model**"

> "we conduct a case study in **Sparse Matrix Vector Multiplication (SpMV)**, in which Seer predicts the best strategy for a given dataset with an improvement of **2× over the best single iteration kernel** across the entire SuiteSparse Matrix Collection dataset."

### 💡 核心启示

**不规则算子（SpMV、Segment、MoE）的分桶无法用简单的静态阈值**，因为性能取决于**数据分布**（nnz per row 的方差、专家负载均衡度），而不是 shape 本身。

**解决方案**：用**决策树 + 运行时特征**（如"nnz 方差 > 阈值"作为分裂点），而不是固定阈值表。

**2× 提升**说明这个方向收益巨大。

---

# 五、CUDA 官方最佳实践：occupancy 与启动配置

来源：`docs.nvidia.com/cuda/cuda-c-best-practices-guide/`

## 5.1 官方原话（关键几条）

> "The number of threads per block should be a **multiple of 32 threads**, because this provides optimal computing efficiency and facilitates coalescing."

> "When choosing the first execution configuration parameter—the number of blocks per grid, or grid size—the primary concern is **keeping the entire GPU busy**. The number of blocks in a grid should be **larger than the number of multiprocessors** so that all multiprocessors have at least one block to execute."

> "there is a point above which additional occupancy **does not improve performance**. However, **low occupancy always interferes** with the ability..."

> "you can also use the **Occupancy API** from the CUDA Runtime, e.g. `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, to **dynamically select launch configurations** based on runtime information."

## 5.2 一个具体的 occupancy 例子（官方给出）

> "a kernel with **128-thread blocks using 37 registers per thread results in an occupancy of 75% with 12 active 128-thread blocks per multi-processor**, whereas a kernel with 320-thread blocks..."

**启示**：寄存器用量直接决定 occupancy。分桶时如果某个桶的 kernel 寄存器用量高（如大 TILE），实际驻留 CTA 数会低于理论值，**分桶阈值必须用实测 occupancy 校正，不能用理论值**。

## 5.3 官方推荐的动态配置方法

```cpp
// 运行时查询最优 block 数（而不是硬编码）
int numBlocks = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, kernel, blockSize, sharedMemSize);
int gridSize = numBlocks * smCount;
```

**这正是"分桶"的运行时实现方式**：不用静态阈值，直接用 API 查询。

---

# 六、各类算子的分桶策略补全（综合网络资料）

## 6.1 Reduce（CUB 实证版）

```
判据：num_items <= BLOCK_THREADS × ITEMS_PER_THREAD (= 4096~5120) ?
  YES → 单 tile kernel（一个 CTA 一次完成，最快）
  NO  → 多 pass（局部归约 + 最终归约）
```

**⚠️ 注意**：CUB 只用这两个桶！比我们之前建议的四档更简单。**简单往往更好**。

## 6.2 GEMM（cuBLAS 实证版）

```
L0：算法选择
  · split-K？（K 大且 M*N 小时划算，但影响确定性）
  · workspace 限制？（CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES）

L1：启发式初筛 → 返回 N 个候选（cublasLtMatmulAlgoGetHeuristic）

L2：缓存（LRU，默认 8192 条，容量设为唯一 shape 数的 1.5-2 倍）

L3：（可选）实测精选 top-K
```

## 6.3 Autotune（Triton 实证版）

```
完整配置集
  → early_config_prune（静态规则剔除，如 shared mem 超限）
  → perf_model（性能模型预测排序）
  → top_k 实测
  → cache[key] = best
```

**关键**：`key` 必须是实际 shape 变量名，写错会静默失效。

## 6.4 不规则算子（Seer 实证版）

```
不用固定阈值表！
用决策树 + 运行时数据特征：
  · SpMV：nnz_per_row 均值/方差、行长度分布
  · MoE：专家负载最大/均值比
  · Segment：段长度方差

决策树分裂点 ← 从实测数据学习，而非人工设定
```

**收益**：Seer 在 SpMV 上比"最好的单一 kernel"快 **2×**。

## 6.5 所有算子通用的 occupancy 校正

```cpp
// 不要硬编码 grid size，用 API 查询
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel, threads, smem);
int totalResident = blocksPerSM * smCount;   // 真实驻留容量（非理论值）

// 用真实驻留容量判断波次量化
int waves = ceil_div(totalCTAs, totalResident);
double waveEfficiency = (double)totalCTAs / (waves * totalResident);
if (waveEfficiency < 0.7) {
    // 严重波次浪费 → 换 TILE 尺寸
}
```

**这是最可靠的波次量化判据**——用实测 occupancy 而非理论值。

---

# 七、对前两份文档的修订要点

## 7.1 需要修正的地方

| 原文档 | 修正 |
|--------|------|
| Reduce 分四档（R < 32 / < 1024 / < 1e6 / ≥ 1e6） | **CUB 实际只用两档**：单 tile（≤ 4096-5120）vs 多 pass。四档是理论分类，实践中两档足够 |
| 分桶键用 `(M,N,K,dtype)` | 应改用**硬件推导指标**（CTA 数、波数、算术强度），才能跨架构迁移（arXiv:2609.35587 的核心发现） |
| 阈值靠"扫 shape 找突变点" | 更准确的做法：**用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 查真实驻留容量**，再算波次 |
| 不规则算子的分桶 | 不能只用静态阈值，**必须用数据分布特征 + 决策树**（Seer，2× 提升） |

## 7.2 新增的重要认知

**1. 缓存设计是分桶系统的一半**
cuBLAS 的 heuristics cache 默认 8192 条、LRU、每条约 1KB。容量应设为唯一 shape 数的 1.5–2 倍。shape 高度动态时应关闭缓存。

**2. NVIDIA 官方启发式不是最优**
论文实测：学习型选择器比 NVIDIA 启发式 regret 低 64.2%。**不要迷信 cuBLAS 的规则**。

**3. 搜出的空间是几万量级**
CUTLASS 单个算子有"数万个语义等价 kernel"。所以必须有"模型粗筛 + 实测精选"的两段式，暴力搜索不可行。

**4. split-K 影响确定性**
官方文档明确：split-K 会对每个 split 的结果做**确定性求和**。如果要 bitwise 复现，split-K 的开销顺序必须固定。

---

# 八、参考资料（全部为联网获取）

## 官方文档

| 资料 | 链接 | 关键内容 |
|------|------|---------|
| **cuBLAS 文档** | https://docs.nvidia.com/cuda/cublas/ | Heuristics cache、split-K 确定性、`cublasLtMatmulAlgoGetHeuristic` |
| **CUDA Best Practices Guide** | https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ | Grid size 选择、occupancy、`cudaOccupancyMaxActiveBlocksPerMultiprocessor` |

## 源码（已实际读取验证）

| 文件 | 路径 | 获得的实证 |
|------|------|-----------|
| **CUB reduce dispatch** | `NVIDIA/cub/main/cub/device/dispatch/dispatch_reduce.cuh` | 分派条件 `num_items <= BLOCK_THREADS × ITEMS_PER_THREAD`；各架构 policy 数值（256×16~20） |
| **Triton autotuner** | `triton-lang/triton/main/python/triton/runtime/autotuner.py` | `prune_configs_by`(perf_model/top_k/early_config_prune)、key 静默失效警告 |

## 论文

| 论文 | 编号 | 核心贡献 |
|------|------|---------|
| **Hardware-Aware Features for CUTLASS Kernel Selection** | arXiv:2609.35587 | 490 万 kernel 数据集；比 NVIDIA 启发式 regret 低 64.2%；硬件感知特征 |
| **Seer: Predictive Runtime Kernel Selection for Irregular Problems** | arXiv:2403.17017 | 不规则算子用决策树；SpMV 上 2× 提升 |
| **TileBench** | arXiv:2609.29067 | Tile 级性能评估与瓶颈诊断 benchmark |
| **Correct but Slow** | arXiv:2607.04454 | DSL 中 GPU kernel 评估差距的实证研究 |

---

# 九、最终建议（综合三份调研）

## 9.1 分桶系统的完整架构

```
┌──────────────────────────────────────────────────────────┐
│  1. 特征提取（Feature Extraction）                        │
│     输入：shape + dtype + layout + 数据分布特征            │
│     输出：硬件推导指标（CTA数、波数、算术强度、nnz方差）    │
│     ← arXiv:2609.35587 的核心启示                         │
└──────────────────┬───────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────┐
│  2. 规则粗筛（Cheap Rules）                               │
│     · 退化情形（M==1 → GEMV）                             │
│     · 资源超限（shared mem 装不下）                        │
│     ← Triton 的 early_config_prune                        │
└──────────────────┬───────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────┐
│  3. 模型预测排序（Perf Model）                            │
│     · 规则/表格 或 机器学习模型                            │
│     输出 top-K 候选                                       │
│     ← Triton perf_model + top_k                           │
└──────────────────┬───────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────┐
│  4. 实测精选（Benchmark top-K）                           │
│     · warmup + 多次迭代 + 锁频                             │
│     ← CUTLASS 性能测量规范                                 │
└──────────────────┬───────────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────┐
│  5. 缓存（Cache）                                         │
│     · LRU，容量 = 唯一 shape 数 × 1.5~2                    │
│     · shape 高度动态时关闭                                 │
│     ← cuBLAS heuristics cache                             │
└──────────────────────────────────────────────────────────┘
```

## 9.2 落地优先级

| 优先级 | 动作 | 依据 |
|-------|------|------|
| 🔴 P0 | 用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 查真实驻留容量，替代理论 SM 数 | CUDA 官方推荐 |
| 🔴 P0 | 分桶键改用**硬件指标**（CTA数、波数）而非原始 shape | arXiv:2609.35587 |
| 🟠 P1 | 加 LRU 缓存，容量 = 唯一 shape 数 × 1.5–2 | cuBLAS 官方 |
| 🟠 P1 | Reduce 简化为两档（单 tile / 多 pass） | CUB 实证 |
| 🟡 P2 | 加 `early_config_prune` 静态剔除明显不可行的配置 | Triton |
| 🟡 P2 | perf_model 初筛 + top-K 实测（不要全搜索） | Triton |
| 🟢 P3 | 不规则算子（SpMV/MoE）改用决策树 + 数据分布特征 | Seer（2× 提升） |

## 9.3 一句话总结

> **分桶系统的本质是"特征 → 粗筛 → 预测 → 实测 → 缓存"五段流水线。
> 阈值不该拍脑袋，应该用硬件指标推导；搜索空间太大，必须模型粗筛 + 实测精选；
> 缓存是性能的一半，但要按 shape 稳定性决定开或关。**
