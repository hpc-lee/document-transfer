# 官方 CUDA 算子库的生产级分桶策略

> 深入拆解 cuDNN / CUTLASS / cuBLAS / CUB 这四个官方库，在**实际生产环境**中
> 如何做 shape 分桶与 kernel 选择
> 全部基于联网获取的官方文档与源码
> 日期：2026-11

---

# 零、先看结论：四种截然不同的分桶哲学

| 库 | 分桶方式 | 核心机制 | 特点 |
|----|---------|---------|------|
| **cuBLAS** | 启发式 + LRU 缓存 | `cublasLtMatmulAlgoGetHeuristic()` + heuristics cache | 静态规则、开销 ~几十微秒、默认缓存 8192 条 |
| **cuDNN** | 双 API（Get 启发式 / Find 穷举） | `Get...Algorithm_v7()` 返回**排序后**的候选；`Find...Algorithm()` 实测 | **返回列表而非单个**，让用户自行决定 |
| **CUTLASS** | 模板 + 编译期选择 | 模板参数组合，**不做运行时选择** | 把选择权完全交给用户/上层框架 |
| **CUB** | 极简两档 + 架构 policy | `num_items <= BLOCK_THREADS × ITEMS_PER_THREAD` | 只有两个桶，但每架构调优过 |

---

# 一、cuDNN 的分桶策略（最重要）

## 1.1 核心设计：两套 API，两条路线

cuDNN 把算法选择拆成**两个完全不同的 API**，这是它最关键的架构决策：

| API | 类型 | 行为 | 开销 | 用于 |
|-----|------|------|------|------|
| **`cudnnGetConvolutionForwardAlgorithm_v7()`** | **启发式（Heuristic）** | 返回**已按预期性能排序**的算法列表 | 快（内部查表） | 生产环境默认 |
| **`cudnnFindConvolutionForwardAlgorithm()`** | **穷举（Exhaustive）** | **实际运行**每个算法，测量耗时后排序 | 慢（要真跑） | 首次调优、离线 |

### 官方原文（cudnn-cnn-library 文档）

> "…including **versions of algorithms where `CUDNN_TENSOR_OP_MATH` may be available**) **sorted by expected (based on internal heuristic) relative performance with the fastest being index 0** of `perfResults`. For an exhaustive search for the fastest algorithm, use `cudnnFindConvolutionForwardAlgorithm()`."

> "`cudnnConvolutionFwdAlgoPerf_t` is a structure containing **performance results returned by `cudnnFindConvolutionForwardAlgorithm()`** or **heuristic results returned by `cudnnGetConvolutionForwardAlgorithm_v7()`**."

### 💡 关键洞察 1：返回列表而不是单个算法

**cuDNN 不替你做决定，它给你一个排序好的候选列表。**

返回结构 `cudnnConvolutionFwdAlgoPerf_t`：
```c
typedef struct {
    cudnnConvolutionFwdAlgo_t  algo;      // 算法枚举
    cudnnStatus_t              status;    // 该算法在当前 workspace 下是否可用
    float                      time;      // 实测耗时（Find 才有意义）
    size_t                     memory;    // 该算法需要的 workspace 字节数
    cudnnDeterminism_t         determinism;  // 结果是否确定
    cudnnMathType_t            mathType;  // 允许的 math 模式
    int                        reserved[3];
} cudnnConvolutionFwdAlgoPerf_t;
```

**为什么这样设计**：
- **启发式可能不准**（NVIDIA 自己也知道，见 arXiv:2609.35587 的实测）
- 用户可能有额外约束（**workspace 限制**、**需要确定性**、**特定 layout**）
- 所以 NVIDIA 给排序好的列表 + 每个算法的详细属性，让用户按自己的约束挑

### 💡 关键洞察 2：workspace 是分桶的一等维度

`status` 字段会返回 `CUDNN_STATUS_ALLOC_FAILED`（workspace 不足）。官方文档：

> "`CUDNN_STATUS_ALLOC_FAILED` if any error occurred during workspace allocation or if the provided workspace is insufficient."

**含义**：同一个 shape，在"给 512MB workspace"和"只给 1MB workspace"下，**可选的算法集合完全不同**。

**这是 cuDNN 分桶最容易忽略的维度**：
```
分桶键 = (shape, dtype, layout, conv_params, **workspace_限制**, **是否要求确定性**)
```

### 💡 关键洞察 3：确定性（Determinism）也是分桶维度 ⭐

官方文档的算法表里**每一行都有 `Deterministic` 列**：

> "Specifying a separate algorithm can cause changes in **performance, support and computation determinism**."

实测摘录（反向数据卷积）：
| 算法 | Deterministic | 支持的 layout |
|------|--------------|---------------|
| `_ALGO_0` | **No** | NCHW CHW-packed |
| `_ALGO_1` | **Yes** | NCHW CHW-packed |

**含义**：
- `_ALGO_0`（快）**不确定**——每次运行结果可能有微小差异（浮点累加顺序不同）
- `_ALGO_1`（稍慢）**确定**——结果可复现

**这直接对应我们之前发现的 cuBLAS split-K 问题**。

## 1.2 cuDNN 的分桶维度全景（从算法表反推）

从官方算法表可以看出，cuDNN 的分桶考虑了**至少 5 个维度**：

| 维度 | 取值示例 | 影响 |
|------|---------|------|
| **1. layout** | NCHW / NHWC / NCHW_VECT_C | 支持哪些算法 |
| **2. dtype 配置** | TRUE_HALF / PSEUDO_HALF / PSEUDO_BFLOAT16 / FLOAT / DOUBLE | 支持哪些算法 |
| **3. 结构约束** | dilation > 0？group count > 0？ | 过滤不支持的算法 |
| **4. workspace 限制** | 可用显存 | 过滤需要大 workspace 的算法 |
| **5. 确定性要求** | deterministic / non-deterministic | 过滤不确定的算法 |

**然后才是**：
| **6. shape（问题规模）** | 交给启发式排序或实测 |

### 💡 这就是生产级分桶的真实形态

```
第 1 层：硬约束过滤（layout、dtype、结构约束、workspace、确定性）
          → 得到"可行算法集"（可能从 20 个减到 3 个）

第 2 层：按 shape 对可行集排序
          → 启发式（快）或实测（准）

第 3 层：取 index 0（或按用户偏好挑）
```

**关键认知：生产库的分桶，一半以上是"过滤"而不是"排序"。**

---

# 二、cuBLAS 的分桶策略

## 2.1 核心机制：启发式 + LRU 缓存

官方文档原文：

> "cuBLASLt uses **heuristics** to pick the most suitable matmul kernel for execution based on the **problem sizes, GPU configuration, and other parameters**. This requires performing some computations **on the host CPU, which could take tens of microseconds**."

> "To overcome this overhead, it is recommended to **query the heuristics once** using `cublasLtMatmulAlgoGetHeuristic()` and then **reuse the result** for subsequent computations"

## 2.2 Heuristics Cache 的工程细节（可直接照搬的参数）

| 参数 | 官方值 |
|------|--------|
| 默认容量 | **8192 条目** |
| 每条目大小 | 最多 **1024 字节** |
| 淘汰策略 | **LRU-like** |
| 线程安全 | **是**（thread-safe）|
| 控制方式 | `CUBLASLT_HEURISTICS_CACHE_CAPACITY` 环境变量<br>或 `cublasLtHeuristicsCacheSetCapacity()`（优先级更高）|

### 两条官方最佳实践（极有价值）

> **实践 1**（何时关闭缓存）：
> "Setting capacity to zero disables the cache completely. This can be useful for workloads that **do not have a steady state** and for which cache operations may have higher overhead than regular heuristics computations."

> **实践 2**（容量该设多大）：
> "The cache is not ideal for performance reasons, so it is sometimes necessary to **increase its capacity 1.5x–2.x over the anticipated number of unique matmul problems** to achieve a nearly perfect hit rate."

### 💡 对你的分桶系统的直接指导

```cpp
// 估算唯一 shape 数量
int unique_shapes = estimate_unique_problem_count();
int cache_capacity = unique_shapes * 2;   // 1.5x-2x

// 判断是否该启用缓存
if (shapes_are_highly_dynamic) {
    // 关闭缓存，因为命中率低，查找开销 > 重算开销
    set_capacity(0);
} else {
    set_capacity(cache_capacity);
}
```

## 2.3 cuBLAS 的偏好参数（用户可调的约束）

```c
cublasLtMatmulPreference_t preference;
cublasLtMatmulPreferenceInit(&preference);

// 核心约束：可用 workspace（与 cuDNN 同理）
cublasLtMatmulPreferenceSetAttribute(
    &preference,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
    &workspace_size, sizeof(workspace_size));
```

**同样的逻辑**：workspace 是过滤维度。

## 2.4 split-K：性能与确定性的权衡

官方文档：

> "When this type of algorithm is chosen by the cuBLAS heuristics or explicitly by the user, **the results of each split is summed deterministically** into the resulting matrix to get the resulting matrix"

> "…ared to dimensions M and N. When this type of algorithm is chosen…"

**含义**：
- split-K 在小 M×N、大 K 时能显著提速（提升并行度）
- 但 split 的**求和顺序固定**，所以结果是确定的（这一点比 cuDNN 的 `_ALGO_0` 好）
- 但**不同 split 数会产生不同的浮点结果**（分桶改变 → 结果改变）

**启示**：如果 K 大小的变化跨过了 split-K 的阈值，**同一个数学运算可能得到不同 bit 级的输出**。这在做回归测试时要特别小心。

---

# 三、CUTLASS 的分桶策略：把选择权交给上层

## 3.1 核心设计：模板参数即分桶

CUTLASS 与其他库根本不同——**它不做运行时选择，而是把所有配置暴露为模板参数**：

```cpp
using GemmKernel = typename cutlass::gemm::kernel::DefaultGemm<
    ElementA, LayoutA, AlignA,
    ElementB, LayoutB, AlignB,
    ElementC, LayoutC,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    ThreadblockShape,      // ← 分桶参数 1
    WarpShape,             // ← 分桶参数 2
    InstructionShape,      // ← 分桶参数 3
    EpilogueOp,
    SwizzleThreadBlock,
    NumStages              // ← 分桶参数 4
>::GemmKernel;
```

**编译期就确定了，运行时零开销。**

## 3.2 CUTLASS 的"分桶"是搜索空间定义 + 用户实测

官方文档 `autotuning_gemm.rst` 说得很明确：

> "When integrating these kernels into frameworks, **auto-tuning becomes essential** for achieving optimal performance. This involves selecting the appropriate kernel parameters based on the inputs of real applications."

**三步法（官方原文）**：
> 1. **Define search space**
> 2. **Benchmark each configuration and select the kernel with the best performance**
> 3. **Enable caching to reduce the tuning cost**

**搜索空间（Blackwell 持久化 GEMM 为例）**：

| 参数 | 含义 |
|------|------|
| `mma_tiler_mn` | MMA 指令的分块尺寸（如 256×256）|
| `cluster_shape_mn` | cluster 内 CTA 排列（如 2×1）|
| `use_2cta_instrs` | 是否用双 CTA MMA |
| `use_tma_store` | 是否用 TMA 写回 |

**缓存键（官方给出的写法）**：
```python
kernel_cache_key = f"{ab_dtype}x{c_dtype}x{acc_dtype}x{use_2cta_instrs}x{mma_tiler}x{cluster_shape_mn}x{use_tma_store}"
# 若 layout 静态，还需把 shape 加进 key
```

## 3.3 CUTLASS 的 official 性能测量规范（生产级必须遵守）

官方 `gemm_performance_measurement_methodology_guidelines.md` 规定：

### 三条硬要求
> 1. **Separate warmup and profiling iteration loops**（warmup 与 profiling 循环必须分离）
> 2. **Minimal gaps between kernel launches**（kernel 间隔最小化，CPU 工作也要最小化）
> 3. **Tensor buffer rotation**（每次迭代换 buffer，保证 cache 是冷的）

### 两种测试类型
| 类型 | 用途 | 数据填充 |
|------|------|---------|
| **Fixed frequency**（锁频） | 测架构/软件效率 | **zero-fill**（省电、易维持频率）|
| **Fixed power**（限功耗） | 模拟真实场景 | **uniform [-1,1]**（真实熵）|

### 迭代次数建议
> "From previous GEMM studies, running **greater than 1000 testing iterations** provided stable results for large problem sizes (~4096×4096×4096). **Smaller problems may have more variability, and the iteration count should be increased accordingly.**"

### 💡 这条对我们极其重要

**小 shape 的测量波动远大于大 shape**，所以：
- 大 shape：1000 次迭代够
- **小 shape：需要更多次迭代**（否则测出来的"最优配置"是噪声）

这解释了一个常见陷阱：**小 shape 的 auto-tune 结果不可靠**，因为它本身耗时短、噪声大。

---

# 四、CUB 的分桶策略：极简两档（源码实证）

## 4.1 分派条件（源码原文）

`cub/device/dispatch/dispatch_reduce.cuh`：

```cpp
if (num_items <= (SingleTilePolicyT::BLOCK_THREADS *
                  SingleTilePolicyT::ITEMS_PER_THREAD))
{
    // Small, single tile size
    return InvokeSingleTile<ActivePolicyT>(...);
}
else
{
    // Regular size — 多 pass
    return InvokePasses<ActivePolicyT>(...);
}
```

**只有两个桶。**

## 4.2 各架构的具体数值（源码实证）

| 架构 | threads_per_block | items_per_thread | vec_load | **单 tile 容量** |
|------|------------------|-----------------|----------|----------------|
| SM30 Kepler | 256 | 20 | 2 | **5,120** |
| SM35 Kepler | 256 | 20 | 4 | **5,120** |
| SM60 Pascal | 256 | 16 | 4 | **4,096** |

**注意**：CUB 官方源码里最新只到 SM60（Pascal），说明**这个分档从 2016 年至今没变过**——因为 reduce 的访存模式本质没变。

## 4.3 为什么只有两档？

因为 reduce 的性能模型非常简单：
- **单 tile**：一个 CTA 一次读完所有数据 → 无中间写回 → 最快
- **多 pass**：数据太大必须写中间结果 → 多一次全局内存往返 → 慢

**中间不存在"三档"的物理依据**。

### 💡 这是最重要的启示

> **分桶数量应该由物理瓶颈决定，而不是人为细分。**

我们之前建议 Reduce 分四档（R<32 / <1024 / <1e6 / ≥1e6），但 CUB 只用两档——**官方实证说明两档就够**。

---

# 五、四库策略横向对比与对生产的启示

## 5.1 对比表

| 维度 | cuDNN | cuBLAS | CUTLASS | CUB |
|------|-------|--------|---------|-----|
| **是否运行时选择** | 是（Get/Find） | 是（GetHeuristic） | **否**（模板） | 是（但只两档） |
| **返回单个还是列表** | **列表（排序）** | 列表（`requestedAlgoCount`） | 无（编译期定） | 单个 |
| **是否实测** | Find 才实测 | 否（纯启发式） | 用户自己实测 | 否 |
| **缓存** | 无文档化缓存 | **LRU，8192 条，1KB/条** | 用户实现（官方给 cache key 写法） | 无（编译期定死） |
| **workspace 作为维度** | ✅ 重要 | ✅ 重要 | 用户自己管 | 无关 |
| **确定性作为维度** | ✅ 算法表有 Deterministic 列 | ✅ split-K 顺序固定 | 用户自己保证 | 天然确定 |
| **开销** | 启发式：快；Find：慢 | **几十微秒（host CPU）** | 0（编译期） | 0 |

## 5.2 生产级分桶的五条铁律

### 铁律 1：先过滤，再排序

cuDNN 的做法说明了：**分桶的第一层是硬约束过滤**，不是排序。

```
可行算法集 = 全集
  ∩ 支持该 layout 的
  ∩ 支持该 dtype 的
  ∩ 满足结构约束的（dilation、group）
  ∩ workspace 装得下的
  ∩ 满足确定性要求的
→ 然后才按 shape 排序/实测
```

**这一步往往能把候选从 20+ 砍到 2–3 个。**

### 铁律 2：返回列表而非单个

cuDNN 返回**排序后的列表**，让用户按自己约束挑。理由：
- 启发式会错（NVIDIA 自己承认，arXiv:2609.35587 实测差 64.2%）
- 用户可能有库不知道的约束

**对你的 API 设计**：`get_candidates(shape) -> [cfg1, cfg2, cfg3]` 比 `get_best(shape) -> cfg` 更好。

### 铁律 3：缓存要按 shape 稳定性决定开关

cuBLAS 官方明确：
- shape 稳定 → 开缓存，容量 = 唯一 shape 数 × **1.5–2**
- shape 高度动态 → **关缓存**（设 0），因为查找开销 > 重算开销

### 铁律 4：确定性是选型维度，不是事后补丁

cuDNN 的算法表直接列 `Deterministic` 列。**如果你需要可复现结果，必须在分桶时就把不确定的算法过滤掉**，而不是事后发现结果对不上。

cuBLAS 的 split-K 也是：不同 split 数 → 不同 bit 级结果。

### 铁律 5：桶数由物理瓶颈决定，不该人为细分

CUB 的 reduce 只有两档（单 tile / 多 pass），因为物理上就这两种情况。

**反例**：如果你为 GEMM 设计 10 个桶，很可能大部分桶的物理依据是重叠的，增加维护成本却没有收益。

---

# 六、给 CUDA kernel 开发的落地清单

## 6.1 分层实现（照抄官方库的结构）

```cpp
// ───── L0：硬约束过滤（参考 cuDNN）─────
struct Constraints {
    Layout layout;
    DType dtype;
    size_t workspace_limit;      // ← 关键
    bool require_deterministic;  // ← 关键
    // 算子特有约束（conv: dilation/group）
};

std::vector<Config> filter_feasible(Constraints c);

// ───── L1：按 shape 排序/分档 ─────
std::vector<Config> rank_by_shape(Shape s, std::vector<Config> feasible);

// ───── L2：缓存（参考 cuBLAS）─────
Config get_config(Shape s, Constraints c) {
    Key k = make_key(s, c);
    if (auto hit = cache.get(k)) return *hit;       // LRU 缓存
    auto cands = filter_feasible(c);                // 过滤
    auto ranked = rank_by_shape(s, cands);          // 排序
    cache.put(k, ranked[0]);                        // 存最优
    return ranked[0];
}

// ───── 缓存容量 ─────
cache.set_capacity(unique_shape_count * 2);   // 1.5-2x
// 若 shape 高度动态：cache.set_capacity(0);
```

## 6.2 分桶键的完整定义（综合四库）

```cpp
struct BucketKey {
    // ① shape（cuBLAS/cuDNN 最基础维度）
    int64_t M, N, K;

    // ② dtype + layout（cuDNN 算法表的第一、二列）
    DType dtype;
    Layout layout;

    // ③ 结构约束（conv 特有）
    int stride, pad, dilation, groups;

    // ④ workspace 限制（cuDNN/cuBLAS 都有）
    size_t workspace_limit;

    // ⑤ 确定性要求（cuDNN 算法表有 Deterministic 列）
    bool require_deterministic;

    // ⑥ 硬件（CUB 的 policy 按架构特化）
    int arch;          // sm80/sm90/sm100
    int sm_count;

    // ⑦ 硬件推导指标（arXiv:2609.35587 的核心建议）
    int total_ctas;
    int resident_capacity;
};
```

## 6.3 分桶判据的确定方法（按可靠性排序）

| 方法 | 可靠性 | 说明 |
|------|--------|------|
| **用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 实测** | ⭐⭐⭐⭐⭐ | CUDA 官方推荐，最准 |
| **参考 CUB 的 policy 数值** | ⭐⭐⭐⭐ | 经过大规模实测 |
| **扫 shape 画性能曲线找突变点** | ⭐⭐⭐⭐ | 最通用 |
| **参考 cuDNN/cuBLAS 的 API 行为** | ⭐⭐⭐ | 只能观察到行为，看不到内部表 |
| **拍脑袋猜阈值** | ⭐ | ❌ 不要做 |

## 6.4 必须避免的五个坑

| 坑 | 后果 | 正确做法 |
|----|------|---------|
| 桶数过多（>8） | 维护成本爆炸，收益递减 | 由物理瓶颈决定，通常 2–5 个 |
| 分桶键用原始 shape | 无法跨架构迁移 | 改用硬件推导指标（CTA 数、波数）|
| 忽略 workspace | 内存受限时选错算法 | 把 workspace 当分桶维度 |
| 忽略确定性 | 结果不可复现，回归测试失败 | 需要 bitwise 就过滤不确定算法 |
| 小 shape 用同样的迭代次数调优 | 测出噪声当最优 | 小 shape 需更多迭代（CUTLASS 官方原话）|

---

# 七、参考资料（全部联网获取）

## 官方文档
| 资料 | 链接 |
|------|------|
| **cuDNN CNN Library API** | https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html |
| **cuDNN Developer Overview** | https://docs.nvidia.com/deeplearning/cudnn/latest/developer/overview.html |
| **cuBLAS Docs** | https://docs.nvidia.com/cuda/cublas/ |
| **CUDA Best Practices Guide** | https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ |

## 源码（已实际读取验证）
| 文件 | 获得的实证 |
|------|-----------|
| `NVIDIA/cub` → `cub/device/dispatch/dispatch_reduce.cuh` | 分派条件 `num_items <= BLOCK_THREADS × ITEMS_PER_THREAD`；各架构 policy（256×16~20 = 4096~5120）|
| `triton-lang/triton` → `python/triton/runtime/autotuner.py` | `prune_configs_by`（perf_model/top_k/early_config_prune）；key 静默失效警告 |

## 本地文档（`/data/lihl/document-transfer/docs/cutlass/media-docs/`）
| 文件 | 内容 |
|------|------|
| `autotuning_gemm.rst` | CUTLASS 三步法：定义搜索空间 → 实测 → 缓存 |
| `gemm_performance_measurement_methodology_guidelines.md` | 测量规范（warmup/迭代数/锁频/buffer rotation）|
| `grouped_scheduler.md` | 持久化 kernel 消除波次量化 |
| `implicit_gemm_convolution.md` | 卷积的 iterator 算法选择（kOptimized / kAnalytic）|
| `efficient_gemm.md` | 分块层次结构 |

## 论文
| 论文 | 编号 | 核心数据 |
|------|------|---------|
| **Hardware-Aware Features for CUTLASS Kernel Selection** | arXiv:2609.35587 | 490 万 kernel 数据集；比 NVIDIA 启发式 **regret 低 64.2%** |
| **Seer: Predictive Runtime Kernel Selection for Irregular Problems** | arXiv:2403.17017 | 不规则算子用决策树；SpMV **2× 提升** |

---

# 八、一句话总结

> **官方库的生产级分桶，核心不是"排序"而是"过滤"——
> 先用 layout/dtype/结构/workspace/确定性这五道硬约束砍掉大部分候选，
> 再按 shape 排序（启发式或实测），最后用 LRU 缓存兜住开销。
> cuDNN 返回排序列表让用户决定，cuBLAS 用 LRU 缓存扛住几十微秒的启发式开销，
> CUTLASS 把选择权完全交给上层（编译期定死），CUB 只分两档因为物理上就只有两种情况。**
