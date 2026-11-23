# CUDA 算子开发的 Shape 分桶（Shape Bucketing）调研报告

> 主题：kernel 级算子开发中，如何按输入 shape 分桶、分派不同 kernel 路径
> 适用范围：GEMM、Reduce、Elementwise 等各类 CUDA 算子
> 日期：2026-11

---

# 一、什么是 Shape 分桶

## 1.1 问题本质

同一个算子（如 GEMM）在不同 shape 下的**性能瓶颈完全不同**：

| Shape | M=N=K | 瓶颈 | 说明 |
|-------|-------|------|------|
| 极小 | 100 | **启动开销 + 并行度不足** | 才 1 万次浮点运算，kernel launch 开销占主导；SM 利用率极低 |
| 中小 | 500 | **波次量化（wave quantization）** | 块数不能整除 SM 数，出现"尾波"空转 |
| 中等 | 2048 | **共享内存带宽 / 寄存器压力** | 分块策略成为关键 |
| 大 | 10000 | **DRAM 带宽 + 计算密度** | 已接近计算密集，考验 MMA 流水与数据复用 |
| 极端长条 | M=1, N=100000 | **访存效率、GEMV 退化** | 本质变成向量-矩阵乘法，tensor core 无用 |

**结论：一个 kernel 打天下是不可能的。必须有分桶（bucketing）+ 分派（dispatch）。**

## 1.2 行业术语对照

| 术语 | 含义 |
|------|------|
| **Shape Bucketing** | 把连续的 shape 空间划成若干桶（bucket） |
| **Kernel Dispatch / Selection** | 依据 shape 选择具体 kernel 实现 |
| **Heuristic-based Selection** | 用规则（阈值）而非实测来选择 |
| **Auto-tuning** | 实测跑 benchmark 选最优配置 |
| **Tile Configuration** | 分块参数（CTA tile / warp tile / MMA atom） |
| **Wave Quantization** | 总 tile 数 ÷ (SM 数 × 每 SM 驻留 CTA 数) 的小数部分导致的浪费 |

---

# 二、官方的三种分派策略

## 2.1 策略一：启发式规则（Heuristic）—— cuBLAS / cuDNN 的做法

NVIDIA 的 cuBLAS 和 cuDNN 都是**闭源启发式**：

- 内部维护一个**庞大的决策表 / 决策树**
- 输入 (M, N, K, dtype, layout, transa, transb, arch) → 输出 (kernel 编号 + tile 配置)
- 表是通过**离线大规模 profile** 生成的

**cuBLAS 的公开接口**：

```c
// cuBLAS 允许用户拿启发式建议（但不保证最优）
cublasLtMatmulAlgoGetHeuristic(handle, computeDesc, Adesc, Bdesc, Cdesc, Ddesc,
                               preference, requestedAlgoCount,
                               heuristicResultsArray, &returnedAlgoCount);
```

`cublasLtMatmulPreference_t` 里可以设置：
- `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`（可用 workspace）
- 算法按顺序尝试，返回多个候选

**关键参考**：[cuBLAS Documentation — cublasLtMatmulAlgoGetHeuristic](https://docs.nvidia.com/cuda/cublas/)

> 这告诉我们：**官方自己也承认"没有万能最优"，只能给候选列表 + 启发式初筛**。

## 2.2 策略二：自动调优（Auto-tuning）—— CUTLASS / Triton 的做法

### CUTLASS 官方方法论（`autotuning_gemm.rst`）

CUTLASS 文档明确给出三步：

> 1. **定义搜索空间（Define search space）**
> 2. **对每个配置 benchmark，选最优**
> 3. **启用缓存以降低调优成本**

**搜索空间的维度**（以 Blackwell 持久化 GEMM kernel 为例）：

| 参数 | 含义 |
|------|------|
| `mma_tiler_mn` | 单条 MMA 指令处理的分块尺寸（如 256×256） |
| `cluster_shape_mn` | 一个 cluster 内 CTA 的排列（如 2×1） |
| `use_2cta_instrs` | 是否用 Blackwell 双 CTA MMA/Copy 指令 |
| `use_tma_store` | 是否用 TMA 指令写回结果 |

**缓存键（cache key）设计**：

```python
kernel_cache_key = f"{ab_dtype}x{c_dtype}x{acc_dtype}x{use_2cta_instrs}x{mma_tiler}x{cluster_shape_mn}x{use_tma_store}"
# 若 tensor layout 静态，还需把 shape 加入 key
```

**Benchmark 的规范性要求**（官方原文）：

1. 5–10 次 warmup 稳定 GPU 温度
2. 100–1000 次带计时迭代保证统计显著性
3. 用 CUDA events + 同步精确计时
4. 用 `nvidia-smi` 锁定 SM / memory 频率
5. 剔除离群值，取 min/avg

> 来源：`cutlass/media/docs/cpp/autotuning_gemm.rst`

### Triton 的做法

Triton 的 `@triton.autotune` 是**运行时 auto-tuning** 的典型：

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 256, 'BLOCK_K': 32}, num_stages=4, num_warps=4),
        ...
    ],
    key=['M', 'N', 'K'],   # ← 分桶键
)
@triton.jit
def matmul_kernel(...):
    ...
```

**关键设计**：`key=['M', 'N', 'K']` 就是"桶"的定义——相同 key 的调用复用同一份调优结果。

## 2.3 策略三：混合式（启发式初筛 + 少量实测）

**生产环境的实际做法**（推荐）：

```
1. 用启发式规则把 shape 映射到 2-3 个候选配置
2. 只对候选做实测（而非全搜索空间）
3. 结果按 shape bucket 缓存
```

代表：
- **cuDNN**：`CUDNN_CONVOLUTION_FWD_SPECIFY_WORKSPACE_LIMIT` + `cudnnGetConvolutionForwardAlgorithm_v7`（返回多个候选，按性能排序）
- **PyTorch**：`torch.backends.cudnn.benchmark = True` —— 首次遇到新 shape 时实测所有候选，之后缓存

---

# 三、Shape 分桶的具体判据（干货）

## 3.1 判据一：并行度是否足够（最首要）

**核心公式**：

```
总 CTA 数 = ceil(M / TILE_M) × ceil(N / TILE_N)

理想驻留 CTA 数 = SM 数量 × 每 SM 可驻留 CTA 数
```

- GPU 有 100+ SM（A100: 108, H100: 132, A40: 84）
- 每 SM 可驻留 1–4 个 CTA（取决于共享内存/寄存器用量）

**分桶阈值建议**：

| 总 CTA 数 / 理想驻留数 | 判定 | 策略 |
|----------------------|------|------|
| < 0.5 | **严重欠并行** | 减小 TILE（如 64×64），让 CTA 数涨上去 |
| 0.5 – 1.0 | **欠并行** | 用中等 TILE（128×128） |
| 1.0 – 3.0 | **勉强够** | 注意 wave quantization |
| > 3.0 | **并行充足** | 用大 TILE（256×128 / 256×256）+ 持久化 kernel |

**以 A40（84 SM）为例**：

| M × N | TILE 128×128 的 CTA 数 | 判定 |
|-------|----------------------|------|
| 100 × 100 | 1 × 1 = **1** | ❌ 严重欠并行（1 个 CTA 占 84 个 SM 的 1.2%） |
| 500 × 500 | 4 × 4 = **16** | ❌ 欠并行 |
| 1024 × 1024 | 8 × 8 = **64** | ⚠️ 接近够（64/84） |
| 2048 × 2048 | 16 × 16 = **256** | ✅ 充足（3 波） |
| 10000 × 10000 | 79 × 79 = **6241** | ✅ 非常充足 |

## 3.2 判据二：波次量化（Wave Quantization）

**定义**：

```
波数 = 总 CTA 数 / (SM 数 × 每 SM 驻留 CTA 数)
实际耗时 ∝ ceil(波数)
```

**例子**：84 SM，每 SM 驻留 2 CTA（共 168 个 CTA 槽）

| 总 CTA 数 | 波数 | 效率 |
|----------|------|------|
| 168 | 1.00 | **100%** ✅ |
| 170 | 1.01 → ceil = 2 | **50%** ❌ 极差！ |
| 336 | 2.00 | 100% ✅ |
| 340 | 2.02 → ceil = 3 | **67%** ⚠️ |

**分桶建议**：把总 CTA 数**对齐到驻留容量的整数倍**。如果不能，说明该 TILE 尺寸不合适，换一个使 CTA 数更接近整数倍的 TILE。

**CUTLASS 的处理**：用 **persistent kernel + grouped scheduler**（`grouped_scheduler.md`）——固定 launch 少量 CTA（正好等于驻留容量），让每个 CTA 循环领取 tile，彻底消除波次量化。

## 3.3 判据三：K 维度的迭代次数

K 维度决定 mainloop 迭代次数：

```
mainloop 迭代数 = ceil(K / TILE_K)
```

| K 值 | TILE_K=32 的迭代数 | 判定 |
|------|-------------------|------|
| K < 32 | < 1 | ❌ 一次都跑不满，pipeline 完全无法展开（prologue/epilogue 开销主导）|
| K = 32–64 | 1–2 | ⚠️ 迭代太少，流水线建立不起来 |
| K = 64–256 | 2–8 | ✅ 可以接受 |
| K > 256 | > 8 | ✅ 流水线充分 |

**分桶建议**：**K 很小时（<64）应该单独一个桶**，用更小的 TILE_K（如 16）以减少 padding 浪费，或者干脆用 SIMT kernel 而非 tensor core。

## 3.4 判据四：算术强度（Arithmetic Intensity）

```
算术强度 I = 2MNK / (2(MN + MK + NK))  ≈ MNK / (MN + MK + NK)
```

- **I 高** → 计算密集 → 收益于大 TILE、深流水
- **I 低** → 访存密集 → 收益于减少重复读取

**极端案例**：M=1（GEMV）
```
I = 2·1·N·K / (2(N + K + NK)) ≈ 2NK / NK = 2 FLOP/Byte
```
远低于 A40 的机器平衡点（TFLOPS/带宽 ≈ 150×10¹²/696×10⁹ ≈ **215 FLOP/Byte**）

→ **GEMV 本质上是访存受限，绝不能走 tensor core GEMM 路径**，应该单独分桶到专门的 GEMV kernel。

## 3.5 判据五：数据类型的对齐与尾块

```
M % TILE_M == 0 ?  → 无尾块，可用更激进的 TMA / 无边界检查
M % TILE_M != 0 ?  → 有尾块，需要 predication，性能下降 10-30%
```

**分桶建议**：
- **对齐桶**（M、N、K 都是 TILE 的整数倍）→ 无边界检查的快路径
- **非对齐桶** → 带谓词（predication）的通用路径

CUTLASS 的做法：`0y_predication.md` 专门讲谓词处理；实际产品里通常有"aligned" 和 "unaligned" 两条路径。

---

# 四、按算子类型的分桶建议

## 4.1 GEMM（矩阵乘）

### 推荐分桶维度

```cpp
if (M == 1 || N == 1) {
    // 桶 0：GEMV / GEVM —— 访存受限，用 SIMT kernel
} else if (K < 64) {
    // 桶 1：小 K —— SIMT 或小 TILE_K tensor core
} else if (M * N < 4096) {          // 例如 64×64
    // 桶 2：小矩阵 —— 小 TILE（64×64），追求并行度
} else if (M * N < 65536) {         // 例如 256×256
    // 桶 3：中矩阵 —— 中 TILE（128×128）
} else {
    // 桶 4：大矩阵 —— 大 TILE（256×128）+ 持久化 kernel + TMA
}
```

### 具体阈值参考（A40 / Ampere，128 线程 CTA）

| 桶 | 条件 | TILE | 其他 |
|----|------|------|------|
| GEMV | M==1 或 N==1 | — | SIMT，warp 按 N 分段 |
| 极小 | M·N·K < 1e6 | 64×64×32 | 减少 CTA 内空转 |
| 小 | M·N < 65536 | 128×64×32 | |
| 中 | M·N < 1e6 | 128×128×32 | stages=3 |
| 大 | M·N ≥ 1e6 | 256×128×64 | stages=4，TMA（Ampere 用 cp.async） |
| 瘦长 | min(M,N) < 16 | 特殊 | 避免 tensor core 浪费 |

**业界参考值**：
- cuBLAS 在处理 M<32 或 N<32 时会切到"small GEMM"专用 kernel
- CUTLASS 提供 `GemmShape` 的多种预设，按 SM 数选择

## 4.2 Reduce（归约）

Reduce 的分桶逻辑和 GEMM 完全不同，关键看**归约维度长度**和**内层连续维度**。

### 关键分类：内层归约 vs 外层归约

```cpp
// 例：对 [B, R] 张量沿 dim=1 归约（内层，连续）
//     对 [R, B] 张量沿 dim=0 归约（外层，跨步）
```

| 类型 | 特征 | 分桶策略 |
|------|------|---------|
| **内层归约**（contiguous reduce） | 每行连续，天然合并访问 | 一个 CTA 处理一行或多行，warp 内 reduce |
| **外层归约**（strided reduce） | 跨步访问，cache 不友好 | 先做转置 或 用二维 CTA 让相邻线程读相邻行 |

### 按归约长度分桶

| 归约长度 R | 策略 |
|-----------|------|
| R < 32 | **单 warp 内归约**（shfl），不要跨 CTA |
| 32 ≤ R < 1024 | **单 CTA + 多 warp**，shared memory 二次归约 |
| 1024 ≤ R < 1e6 | **CTA 内循环累加**（每个线程处理多个元素），末尾跨 warp |
| R ≥ 1e6 | **多 CTA 两阶段**（grid-stride + 第二次 kernel 合并） |

### 按输出规模分桶

| 输出元素数 B | 策略 |
|-------------|------|
| B 很小（< SM 数） | 严重欠并行 → 用 grid-stride，让每个 CTA 处理多个输出 |
| B 适中 | 一输出一 CTA |
| B 很大 | 一 CTA 多输出，减少 launch 数量 |

**PyTorch / CUB 的做法参考**：
- `cub::DeviceReduce` 内部有 `AgentReduceKernel`，按 items-per-thread 自动分档
- 阈值来自 `cub::detail::DeviceReducePolicy`，按架构（SM 数、带宽）特化

## 4.3 Elementwise（元素级）

元素级算子（add、relu、gelu）分桶最简单：

```cpp
// 唯一判据：总元素数 vs 向量化宽度 vs SM 容量
if (N < SM_COUNT * 32) {
    // 极小 → 单 CTA 或单波次
} else if (N % 4 == 0) {
    // 可向量化 → float4 读写
} else {
    // 不对齐 → 标量路径
}
```

**关键点**：
- **元素数 < ~1e5**：launch 开销主导，考虑融合（fusion）而非优化
- **对齐（N % 4 == 0 且指针 16 字节对齐）**：用 `float4` / `int4`，带宽能提升 2-3 倍
- **不对齐**：走标量路径 + 尾部处理

**PyTorch 的做法**：`TensorIterator` 会把 shape 归并（collapse dims），然后按元素数选 grid/block 配置。

---

# 五、分桶设计的工程实践

## 5.1 分桶的两层结构（推荐）

```
┌───────────────────────────────────────────────┐
│  第一层：粗分桶（按问题类型）                   │
│  · GEMV / GEMM                                 │
│  · 内层 reduce / 外层 reduce                    │
│  · 对齐 / 非对齐                                │
└───────────────────┬───────────────────────────┘
                    ▼
┌───────────────────────────────────────────────┐
│  第二层：细分桶（按规模）                       │
│  · 极小 / 小 / 中 / 大 / 超大                   │
│  每桶绑定一组具体的 tile 配置                   │
└───────────────────────────────────────────────┘
```

## 5.2 分桶键（Cache Key）设计

```cpp
struct DispatchKey {
    int64_t M, N, K;
    int dtype;          // fp16/bf16/fp8/fp32
    int layout;         // row/col major
    bool trans_a, trans_b;
    int arch;           // sm80/sm90/sm100
    int sm_count;
};
```

**注意**：
- **不要直接拿原始 shape 当 key**（组合爆炸），要先**量化到桶**
- CUTLASS 官方建议：`{dtype + kernel configs}`，若 layout 静态则加入 shape

## 5.3 分桶 vs 完全 auto-tune 的权衡

| 方案 | 优点 | 缺点 | 适用 |
|------|------|------|------|
| **固定分桶（静态表）** | 零调优开销、可预测 | 需大量离线调优、跨架构可能要重做 | 生产库（cuBLAS/cuDNN） |
| **运行时 auto-tune** | 自适应、无需离线工作 | 首次调用慢（JIT + 实测） | 研究、Triton |
| **混合（启发式 + 缓存）** | 平衡 | 实现复杂 | **推荐** |

**PyTorch 的做法**：
```python
torch.backends.cudnn.benchmark = True   # 首次遇到新 shape 实测，之后缓存
# benchmark = False（默认）→ 只用启发式，适合输入 shape 变化频繁的场景
```

## 5.4 分桶的验证方法

1. **测波次效率**：`NCU` 里看 `sm__cycles_active.avg` 与 `sm__cycles_elapsed.avg` 比例
2. **测是否欠并行**：看 `sm__ctas_launched` 是否 < SM 数
3. **测尾块浪费**：比较 aligned vs unaligned shape 的性能差
4. **扫 shape 看性能曲线**：画 "shape → TFLOPS" 图，**曲线突变处就是桶边界应该放的位置**

> 💡 **最实用的方法**：对 M=N=K 从 64 扫到 8192，画出性能曲线。你会看到明显的"台阶"和"悬崖"——那些位置就是分桶边界。

---

# 六、权威参考资料（可直接查）

## 6.1 NVIDIA 官方文档

| 文档 | 内容 | 链接 |
|------|------|------|
| **CUTLASS Autotuning GEMM** | 自动调优方法论、搜索空间定义、缓存策略 | `cutlass/media/docs/cpp/autotuning_gemm.rst`（本地已有）|
| **CUTLASS GEMM Performance Measurement** | benchmark 规范（warmup/迭代/时钟锁定）| `gemm_performance_measurement_methodology_guidelines.md`（本地已有）|
| **CUTLASS Grouped Kernel Schedulers** | 持久化 kernel + tile 调度，消除波次量化 | `grouped_scheduler.md`（本地已有）|
| **CUTLASS Efficient GEMM** | 分块层次结构、threadblock/warp/MMA 三层 | `efficient_gemm.md`（本地已有）|
| **CUTLASS Predication** | 尾块与边界检查处理 | `0y_predication.md`（本地已有）|
| **cuBLAS Docs** | `cublasLtMatmulAlgoGetHeuristic` 等 | https://docs.nvidia.com/cuda/cublas/ |
| **CUDA Best Practices Guide §11.3** | Thread and Block Heuristics | 本地 `CUDA_C_Best_Practices_Guide.txt` |

## 6.2 代码仓库

| 仓库 | 参考点 |
|------|--------|
| **NVIDIA/cutlass** | `include/cutlass/gemm/` 的 tile 配置；`examples/` 里的各 shape 预设；`tools/library/` 里的 profiler 与 dispatch |
| **NVIDIA/cuBLAS** (闭源) | 只能看 API 文档 |
| **triton-lang/triton** | `@triton.autotune` 的 key 机制、`triton/runtime/autotuner.py` |
| **NVIDIA/cub** | `cub/device/dispatch/` —— **Reduce/Scan 的分桶典范** |
| **pytorch/pytorch** | `aten/src/ATen/native/cuda/` 里的 `TensorIterator`、`Reduce.cuh` |
| **flash-attention** | 按 head_dim 分桶（64/128/256 各有专门 kernel）|

## 6.3 特别推荐：CUB 的 dispatch 设计 ⭐

CUB 是**学习 shape 分桶的最佳范本**，因为它的 dispatch 代码完全开源且结构清晰：

```
cub/device/dispatch/
├── dispatch_reduce.cuh        # ← Reduce 的分桶逻辑
├── dispatch_scan.cuh
├── dispatch_radix_sort.cuh
└── tunings/
    └── make_reduce_policy.cuh # ← 按架构选择策略
```

**核心模式**（`DispatchReduce` → `AgentReducePolicy`）：

```cpp
// 1. 按 items-per-thread 决定每线程工作量
int items_per_thread = Nominal4BItemsToItems<...>(...);

// 2. 按 items_per_thread 选 policy
using policy = AgentReducePolicy<
    /* nominal_block_threads */ 256,
    /* nominal_items_per_thread */ items_per_thread,
    /* block_algorithm */ BLOCK_REDUCE_WARP_REDUCTIONS
>;

// 3. 按 prefix/vs main 选择 kernel
if (is_large) InvokeSingleTile(...);
else          InvokePasses(...);
```

**建议你去读** `cub/device/dispatch/dispatch_reduce.cuh` 和 `cub/device/dispatch/tuning/make_reduce_policy.cuh` —— 这是业界最清晰的 reduce 分桶实现。

---

# 七、给你的落地建议

## 7.1 建立分桶的三步法

**第一步：扫 shape，找边界**
```python
# 对每个算子，扫 M=N=K = 64, 128, 256, ..., 8192
# 记录 TFLOPS，画曲线
# 曲线上的"台阶"和"突变点"就是桶边界候选
```

**第二步：定判据，写规则**
按本报告第三章的五个判据（并行度、波次量化、K 迭代数、算术强度、对齐），
把 shape 映射到桶。

**第三步：每桶配最优 tile**
对每个桶，用 CUTLASS 式 auto-tune 找到最优 (TILE_M, TILE_N, TILE_K, stages)。

## 7.2 最小可用版本（MVP）

先实现一个**三层分派**，覆盖 80% 场景：

```cpp
void gemm_dispatch(int M, int N, int K, ...) {
    // 判据 1：退化情形
    if (M == 1 || N == 1)  return gemv_kernel(...);

    // 判据 2：K 太小
    if (K < 64)            return gemm_small_k(...);

    // 判据 3：并行度是否足够
    int ctas = ceil_div(M, 128) * ceil_div(N, 128);
    if (ctas < SM_COUNT)   return gemm_small_tile(...);   // 64×64

    // 判据 4：大矩阵走持久化
    if (M * N >= 1<<20)    return gemm_persistent_large(...);

    return gemm_default(...);
}
```

## 7.3 避免的坑

| 坑 | 说明 |
|----|------|
| ❌ 桶太多 | 每多一个桶就多一份维护成本和调优工作。先 3-5 个桶，按需增加 |
| ❌ 桶边界靠拍脑袋 | 一定要**扫 shape 画曲线**找边界，不能猜 |
| ❌ 忽略波次量化 | CTA 数 170 而容量 168 时效率腰斩，这种边界必须处理 |
| ❌ 不锁定频率做 benchmark | 频率漂移会让测量结果不可比（见 CUTLASS 官方规范）|
| ❌ 只看大 shape | 小 shape 恰恰是最容易做优化的地方（收益比大）|

---

# 八、结论

## 核心答案

**Shape 分桶没有统一的"国家标准"，但有明确的工程共识和方法论：**

1. **判据有标准**：并行度（CTA 数 vs SM 数）、波次量化、K 迭代次数、算术强度、对齐性 —— 这五条是业界通用的

2. **方法有标准**：CUTLASS 官方文档给出了完整的三步法（定义搜索空间 → 实测 → 缓存）

3. **具体阈值没有标准**：不同架构（A40/H100/B200）、不同 dtype、不同 tile 库，阈值都不同，**必须自己扫 shape 实测**

4. **最佳范本是 CUB**：`cub/device/dispatch/` 目录是公开的最清晰的 shape 分桶实现，强烈建议阅读

5. **实用起点**：先用 `M*N < SM_COUNT * TILE^2` 判断欠并行，这是最粗但最有效的分桶线

## 一句话

> **分桶的本质是"让每个 shape 都工作在它最舒服的配置上"，判据是硬件资源匹配度，方法是扫 shape 找性能曲线的突变点。**
