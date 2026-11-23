# CUDA 各类算子 Shape 分桶（Bucketing）全面调研

> 覆盖算子：GEMM / GEMV / Attention / Convolution / Reduce / Scan / Sort / Elementwise / Norm / Gather-Scatter / FFT / Sparse / MoE
> 日期：2026-11

---

# 一、核心思想：分桶判据取决于「算子属于哪一类」

不同算子的**性能受限因素（bottleneck）完全不同**，因此分桶判据必须按类别选。先把所有算子分成 6 大类：

| 类别 | 代表算子 | 决定性瓶颈 | 分桶首要判据 |
|------|---------|-----------|-------------|
| **① 稠密计算型** | GEMM、Conv、Attention | 计算密度 + 数据复用 | 并行度、波次量化、K 迭代 |
| **② 访存受限型** | GEMV、Elementwise、Transpose | 带宽 | 向量化宽度、对齐、融合 |
| **③ 归约型** | Reduce、Softmax、Norm | 跨线程归约深度 | 归约长度、内层/外层 |
| **④ 扫描型** | Scan/Prefix-Sum、Sort | 跨块依赖 | 元素数、是否跨 CTA |
| **⑤ 索引型** | Gather/Scatter、Embedding | 随机访存 | 索引规律性、cache 命中 |
| **⑥ 稀疏/不规则型** | Sparse、MoE、Segment | 负载不均 | 每行非零数分布、专家路由均衡度 |

---

# 二、逐类算子的分桶方案

## 2.1 ① 稠密计算型：GEMM / Conv / Attention

### GEMM（矩阵乘）

**五条判据**（详见前次调研）：

| 判据 | 阈值（A40/84SM 参考） | 处理 |
|------|---------------------|------|
| 退化 | M==1 或 N==1 | → GEMV 桶 |
| K 太小 | K < 64 | → small-K 桶（SIMT 或小 TILE_K）|
| 欠并行 | CTA 数 < SM 数 | → 小 TILE（64×64）|
| 波次量化 | CTA 数接近但略超驻留容量 | → 调整 TILE 或持久化 kernel |
| 对齐 | M/N/K 非 TILE 整数倍 | → predication 路径 |

### Convolution（卷积）

**卷积的分桶维度和 GEMM 完全不同**，因为卷积有额外的结构参数：

```cpp
struct ConvShape {
    int N, C, H, W;        // batch, 输入通道, 高, 宽
    int K, R, S;           // 输出通道, kernel 高, kernel 宽
    int stride, pad, dil;
};
```

**关键判据**：

| 判据 | 说明 | 分桶建议 |
|------|------|---------|
| **Implicit GEMM 的 M/N/K 映射** | Conv 转 GEMM：M = N×P×Q（输出像素数），N = K（输出通道），K = C×R×S | 按等效 GEMM 规模分桶 |
| **C×R×S 大小** | 决定 mainloop 长度 | < 256 → 小核桶（3×3 小通道）；≥ 1024 → 大核桶 |
| **stride > 1** | 输出像素少 → 并行度低 | 单独桶，用更小 tile |
| **dilation > 1** | 访存不连续 | 单独桶 |
| **depthwise conv** | 通道独立 → 不能直接 implicit GEMM | **必须单独 kernel**（每个通道独立，本质是 reduce）|
| **1×1 conv** | 等价于 GEMM | 走 GEMM 路径，用 GEMM 分桶 |
| **大 kernel（R,S ≥ 7）** | 用 FFT 或 Winograd 更优 | 单独算法桶 |

**CUTLASS 的做法**：`implicit_gemm_convolution.md` 里通过 `IteratorAlgorithm` 区分：
- `kOptimized` — 有专门优化的 iterator（快路径）
- `kAnalytic` — 通用模运算 iterator（慢路径，用于不规则 shape）

> 这本身就是一种"分桶"：**规则 shape 走优化 iterator，不规则 shape 走通用 iterator**。

### Attention（注意力）

Attention 的分桶主要看 **head_dim** 和 **seq_len**：

| 判据 | 阈值 | 分桶 |
|------|------|------|
| **head_dim** | 64 / 128 / 256 | **每个 head_dim 一个专门 kernel**（FlashAttention 就这么做） |
| **seq_len** | < 512 / 512–2048 / > 2048 | 小 seq 用非分块；大 seq 用分块 + 在线 softmax |
| **causal vs non-causal** | — | causal 有三角稀疏，可用更激进的跳过策略 |
| **是否 GQA/MQA** | — | KV head 数 < Q head 数 → 需要 head 广播，单独桶 |
| **decode vs prefill** | seq_q == 1 | decode 本质是 GEMV + softmax，**完全不同的 kernel** |
| **是否 varlen** | — | varlen 需要 cu_seqlens，单独桶 |

**FlashAttention 的实际分桶**（业界参考）：
```
head_dim=64   → 专门 kernel（寄存器布局不同）
head_dim=128  → 专门 kernel
head_dim=256  → 专门 kernel
seq_q == 1    → decode kernel（split-KV）
```

**对你的 AVO 项目直接相关**：lineage 里 s1024_c1 是短板（86.82 TFLOPS），而 s4096_c0 能到 121.79 —— 这就是典型的"短序列 + causal 欠并行"，应该单独分桶。

---

## 2.2 ② 访存受限型：GEMV / Elementwise / Transpose

### GEMV（矩阵-向量乘）

**本质是访存受限**，与 GEMM 的分桶逻辑完全不同。

| 判据 | 说明 | 分桶 |
|------|------|------|
| **是否 batch** | 单 GEMV vs batched GEMV | batched 可 2D grid |
| **N 的大小** | 输出维度 | N < SM×32 → 欠并行，需 split-K 归约 |
| **是否 transposed** | A×x 还是 Aᵀ×x | Aᵀ 时访存跨步，需特殊处理 |
| **量化 dtype** | int8/int4 权重 | 需要 dequant 融合，单独 kernel |

**关键技巧**：GEMV 提速靠 **split-K + 两阶段归约**（把 K 维切分给多个 CTA，最后归约），这是应对"输出只有 N 个元素、并行度不够"的标准解法。

### Elementwise（元素级）

**最简单**，判据只有两条：

| 判据 | 分桶 |
|------|------|
| 总元素数 < 1e5 | 启动开销主导 → 考虑融合（fusion），不要单独 launch |
| 对齐（N%4==0 且指针 16B 对齐） | 向量化路径（float4/uint4），带宽 2-3× |
| 不对齐 | 标量路径 + 尾部处理 |

**进阶**：多输入 elementwise（如 a*b+c）时，判据变成"所有输入的对齐情况是否一致"——不一致则退化为标量。

### Transpose / Permute

| 判据 | 分桶 |
|------|------|
| **二维转置** | 用 tile + shared memory（32×32 tile + padding 避免 bank conflict）|
| **高维 permute** | 按"连续维是否保留"分：只交换外层维 → 本质是 memcpy 分块；交换内层维 → 按转置处理 |
| **元素大小** | 1/2/4/8/16 字节 → 不同 tile 尺寸 |

---

## 2.3 ③ 归约型：Reduce / Softmax / Norm

### Reduce（通用归约）

**两级判据**（详见前次调研）：

**A. 归约方向**
| 类型 | 特征 | 策略 |
|------|------|------|
| 内层归约（contiguous） | 每行连续 | 一 CTA 一行，warp 内 shfl 归约 |
| 外层归约（strided） | 跨步 | 先转置或用 2D CTA 保证合并访问 |

**B. 归约长度 R**
| R | 策略 |
|---|------|
| < 32 | 单 warp 内 shfl |
| 32–1024 | 单 CTA 多 warp + shared 二次归约 |
| 1024–1e6 | CTA 内循环累加 |
| ≥ 1e6 | 多 CTA 两阶段（grid-stride + 二次 kernel） |

**C. 输出规模 B（并行度）**
| B | 策略 |
|---|------|
| B < SM 数 | 欠并行 → grid-stride，一 CTA 多输出 |
| B 适中 | 一输出一 CTA |

**最佳参考实现**：`cub/device/dispatch/dispatch_reduce.cuh` + `tuning/make_reduce_policy.cuh`

### Softmax

Softmax = reduce(max) → exp → reduce(sum) → div，但分桶逻辑有特殊性：

| 判据 | 阈值 | 分桶 |
|------|------|------|
| **行长度（归约长度）** | < 1024 / 1024–8192 / > 8192 | 小行：整行放 shared；中行：warp 内多轮；大行：多 CTA + 两阶段 |
| **行数（batch）** | < SM 数 | 欠并行需 grid-stride |
| **是否 online softmax** | — | 超长行（> 数万）必须用 online 算法（一遍扫描） |
| **dtype** | fp16/fp32 | 影响 shared memory 用量，进而影响每 SM 驻留 CTA 数 |

**典型阈值**（PyTorch/CUDA 实现参考）：
```
行宽 ≤ 1024  → 每 row 一个 warp 或一个 block，行数据放 register/shared
行宽 1024–8192 → 每 row 一个 block，多轮 warp reduce
行宽 > 8192  → 必须 online softmax 或两遍（先求 max 再求 sum）
```

### Norm（LayerNorm / RMSNorm / BatchNorm）

| 算子 | 归约维度 | 分桶要点 |
|------|---------|---------|
| **LayerNorm** | 每个样本的所有特征（行内归约） | 同 softmax：按隐藏维度大小分桶（768/1024/4096/8192 差异巨大） |
| **RMSNorm** | 同上，但省略均值 | 更简单，少一趟归约 |
| **BatchNorm** | 跨 batch 维度（外层归约） | 训练时要跨 batch 求统计，归约方向与外层 reduce 相同 |

**LayerNorm 的关键分桶线**：hidden_size 是否能放进一个 warp（≤1024，fp16 时 2048 字节）或一个 block 的 shared memory。

---

## 2.4 ④ 扫描型：Scan / Sort

### Scan（前缀和）

**本质困难是跨 CTA 的串行依赖**。

| 判据 | 分桶 |
|------|------|
| N < CTA 容量（约 4096–8192） | **单 CTA 单遍**（block scan）|
| N < 多 CTA 但可两阶段 | **两遍法**：第一遍算每块局部和，第二遍（小）算块前缀，再回填 |
| N 极大（> 1e7） | **多级 decoupled lookback**（CUB 的做法，单遍但要 memory fence）|

**分桶依据就是"元素数 vs CTA 处理容量"**，非常清晰。

### Sort（排序）

| 判据 | 分桶 |
|------|------|
| N < 一个 block 容量（约 2048–4096 键） | **BlockRadixSort**（寄存器内，最快）|
| N 中等 | **DeviceRadixSort**（多 pass radix，每 pass 一个 kernel）|
| N 很大且 key 位宽小 | 减少 radix pass 次数 |
| 需要稳定排序 | 必须用 radix（不能 quick/merge） |
| **key value 类型** | 1/2/4/8 字节，通道数不同 → 不同 tile |

**radix bits 是核心调优参数**（通常 4–8 bits/pass），bits 越多 pass 越少但 shared memory 需求越大。

---

## 2.5 ⑤ 索引型：Gather / Scatter / Embedding

### Gather / Scatter

**随机访存，性能高度依赖索引规律性**。

| 判据 | 分桶 |
|------|------|
| **索引是否有规律**（如 strided / 连续块） | 有规律 → 可向量化；无规律 → 标量 + 依赖 cache |
| **单索引元素量** | 每个 index 搬 4B / 16B / 128B → 决定向量化策略 |
| **索引重复度** | 高重复 → 可用 shared memory 缓存热点行 |
| **是否原子操作**（scatter） | 需要 atomicAdd → 冲突严重时用 warp-aggregated atomics |

### Embedding Lookup

| 判据 | 分桶 |
|------|------|
| **embedding dim** | 64/128/256/512… → 决定每个 token 的载入宽度 |
| **num_indices** | 少的用一 CTA 多个；多的按 warp 分 |
| **是否有 padding_idx / 重复 idx** | 有重复可优化 |
| **是否 tied weights**（输出层复用） | 单独路径 |

---

## 2.6 ⑥ 稀疏与不规则型：Sparse / MoE / Segment

### SpMV（稀疏矩阵向量乘）

| 判据 | 分桶 |
|------|------|
| **每行平均非零数（nnz_per_row）** | < 4 / 4–32 / > 32 → 三类 kernel |
| **nnz 分布均匀度** | 均匀 → 一 warp 一行；不均 → 需负载均衡（按 nnz 排序分区） |
| **格式** | CSR / COO / ELL / BSR → 不同 kernel |
| **是否是结构化稀疏（2:4）** | 结构化可用 tensor core（sparse MMA）|

### MoE（混合专家）

| 判据 | 分桶 |
|------|------|
| **tokens_per_expert 分布** | 均衡 → 固定容量;不均衡 → 需 dynamic dispatch |
| **expert 数量** | 8 / 64 / 256 → 影响 all-to-all 的粒度 |
| **是否 capacity factor 溢出** | 溢出率高的需 drop 或 reroute 路径 |
| **top-k** | top-1 / top-2 / top-8 |

**MoE 的"分桶"本质上是 load balancing**——按每专家的 token 数决定用哪种 dispatch 策略（dense padding vs sparse scatter）。

### Segment Reduce（分段归约）

（如 segment_sum，每段长度不同）

| 判据 | 分桶 |
|------|------|
| **段长度分布是否均匀** | 均匀 → 固定分配；不均 → 需预处理（前缀和定位） |
| **最大段长度** | 决定每 CTA 迭代次数 |

---

## 2.7 其他重要算子

### FFT（快速傅里叶变换）

| 判据 | 分桶 |
|------|------|
| **N 是否为 2 的幂** | 是 → radix-2/4/8 快速路径；否 → Bluestein 算法（慢很多） |
| **N 大小** | ≤ 1024（shared 内完成）/ 1024–1e6（多 CTA）/ 超大 |
| **是否 batch** | batched FFT 用 2D grid |
| **是否 real-to-complex** | R2C 可省一半计算 |

### Loss 类（CrossEntropy、Softmax+Log）

| 判据 | 分桶 |
|------|------|
| **类别数 V** | < 1024 / 1024–32768 / > 32768（词表大小）|
| **是否 label smoothing** | 影响是否需要完整 softmax |
| **是否 fused backward** | 单独 kernel |

### 激活函数

| 判据 | 分桶 |
|------|------|
| 元素数（同 elementwise） | 同上 |
| **是否近似实现**（如 fast gelu/silu） | 精度换速度，单独路径 |
| **是否融合到前一个算子** | 优先 fusion，避免独立 launch |

---

# 三、跨算子的统一分桶判据表

把 6 类算子的判据归纳，可以看出一套统一框架：

| 判据维度 | 适用算子 | 判断方法 |
|---------|---------|---------|
| **① 并行度** | 全部 | 总并行单元数 vs SM 数 × 驻留数 |
| **② 波次量化** | GEMM/Conv/Attention | CTA 数 ÷ 驻留容量 的小数部分 |
| **③ 归约深度** | Reduce/Softmax/Norm | 归约长度 vs warp/CTA/shared 容量 |
| **④ 跨块依赖** | Scan/Sort | 元素数 vs 单 CTA 容量 |
| **⑤ 算术强度** | 全部 | FLOP / Byte vs 机器平衡点 |
| **⑥ 访存规律性** | Gather/Sparse/MoE | 索引是否有规律、是否合并 |
| **⑦ 对齐性** | Elementwise/GEMM | 尺寸是否对齐向量宽度 |
| **⑧ 负载均衡** | MoE/Sparse/Segment | 分布均匀度 |

## 关键洞察：**不同算子的"最粗一条线"不同**

| 算子类 | 最粗的分桶线 |
|-------|-------------|
| GEMM | **M==1 → GEMV**（算术强度塌陷） |
| Conv | **是否 depthwise / 1×1**（映射到不同算法） |
| Attention | **head_dim 和 seq_q==1**（不同 kernel 家族） |
| Reduce | **归约长度 vs 1024**（单 CTA 还是多 CTA） |
| Scan | **元素数 vs CTA 容量**（单遍还是多遍） |
| Elementwise | **是否对齐 + 元素数** |
| MoE | **专家负载是否均衡** |

---

# 四、分桶的通用工程范式

## 4.1 三层分派架构（推荐）

```
┌──────────────────────────────────────────────────────┐
│ L1：算法选择（Algorithm Dispatch）                     │
│  · GEMM / GEMV / SpMV                                  │
│  · Implicit GEMM / Direct / Winograd / FFT (Conv)      │
│  · Dense / Sparse / Structured (Sparse)                │
│  · Online / Two-pass (Softmax)                         │
└──────────────────┬───────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────┐
│ L2：规模分桶（Size Bucketing）                         │
│  · tiny / small / medium / large / huge                │
│  · 每桶绑定一组配置模板                                 │
└──────────────────┬───────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────┐
│ L3：配置微调（Tile / Thread Tuning）                   │
│  · TILE_M/N/K、threads、stages、vector width           │
│  · 可由 auto-tune 生成并缓存                            │
└──────────────────────────────────────────────────────┘
```

**CUB 就是这个范式的典范**：
- L1：`DeviceReduce` / `DeviceScan` / `DeviceRadixSort` 各自独立
- L2：`dispatch_reduce.cuh` 里按 items_per_thread 分档
- L3：`make_reduce_policy.cuh` 按架构选 block 大小

## 4.2 分桶键设计（统一）

```cpp
struct DispatchKey {
    // 算子标识
    OpKind op;
    // 核心规模
    int64_t problem_size[3];
    // 数据类型与布局
    int dtype, layout;
    // 结构参数（各类特有）
    union { int stride, dilation, nnz_per_row, head_dim, ... };
    // 硬件
    int arch, sm_count;
};
```

## 4.3 阈值来源（不要拍脑袋）

| 方法 | 说明 |
|------|------|
| **扫 shape 画性能曲线** | 最实用：突变点 = 桶边界 |
| **NCU 分析瓶颈** | 看是 compute-bound 还是 memory-bound，据此定判据 |
| **参考 CUB/CUTLASS 源码** | 它们的分档阈值经过大规模实测 |
| **参考 cuBLAS/cuDNN 的行为** | 用 `cublasLtMatmulAlgoGetHeuristic` 观察它的建议 |

---

# 五、权威参考资料清单

## 5.1 按算子分类的资料

| 算子 | 最佳参考 | 位置 |
|------|---------|------|
| **GEMM** | CUTLASS `autotuning_gemm.rst`、`efficient_gemm.md` | 本机 `document-transfer/docs/cutlass/media-docs/` |
| **Conv** | CUTLASS `implicit_gemm_convolution.md` | 同上 |
| **Reduce / Scan / Sort** | **CUB `cub/device/dispatch/`** ⭐ | https://github.com/NVIDIA/cub |
| **Attention** | FlashAttention 源码（按 head_dim 分 kernel） | https://github.com/Dao-AILab/flash-attention |
| **Softmax / LayerNorm** | Apex `contrib/layer_norm`、PyTorch `SoftMax.cu` | https://github.com/NVIDIA/apex |
| **GEMV** | cuBLAS gemv 文档、CUTLASS `gemv` 目录 | — |
| **Sparse** | cuSPARSE 文档、CUTLASS sparse（2:4）| — |
| **MoE** | vLLM `fused_moe`、Megatron-LM | — |
| **FFT** | cuFFT 文档 | — |

## 5.2 通用方法论

| 文档 | 内容 |
|------|------|
| **CUDA C Best Practices Guide §11** | Thread/Block Heuristics、occupancy 计算 |
| **CUDA C Programming Guide** | 各类内存、occupancy、cooperative groups |
| **NCU Profiling Guide** | 如何判断瓶颈（roofline、memory workload analysis）|
| **CUTLASS Performance Measurement Guidelines** | benchmark 规范（warmup、时钟锁定、buffer rotation）|

## 5.3 必读代码仓库 ⭐

| 仓库 | 学什么 |
|------|--------|
| **NVIDIA/cub** | **分桶的最佳范本**，`device/dispatch/` 目录结构清晰 |
| **NVIDIA/cutlass** | tile 配置、predication、grouped scheduler |
| **Dao-AILab/flash-attention** | 按 head_dim/seq_len 分 kernel 的实战 |
| **pytorch/pytorch** | `aten/src/ATen/native/cuda/` 里各算子的 kernel 选择逻辑 |
| **triton-lang/triton** | `@triton.autotune(key=...)` 的桶机制 |

---

# 六、按算子类型的推荐分桶表（速查）

## GEMM
```
M==1||N==1        → GEMV
K<64              → small-K（SIMT / TILE_K=16）
M*N < SM*4096     → 小矩阵 TILE 64×64
M*N < SM*65536    → 中矩阵 TILE 128×128
else              → 大矩阵 TILE 256×128 + persistent
```

## Conv
```
1×1 kernel        → 走 GEMM
depthwise         → 专用 kernel（通道独立）
R*S*C < 256       → 小核（小通道）
stride>1 或 dil>1 → 不规则桶（kAnalytic iterator）
R,S >= 7          → 考虑 Winograd / FFT
else              → implicit GEMM 标准路径
```

## Attention
```
head_dim 64/128/256  → 各自专用 kernel
seq_q == 1           → decode kernel（split-KV）
causal               → 三角跳过
GQA/MQA              → head 广播路径
varlen               → cu_seqlens 路径
seq_len < 512        → 非分块
seq_len > 2048       → 分块 + online softmax
```

## Reduce
```
R < 32            → 单 warp shfl
R < 1024          → 单 CTA 多 warp
R < 1e6           → CTA 内循环
R >= 1e6          → 多 CTA 两阶段
外层归约(strided)  → 转置或 2D CTA
```

## Softmax / LayerNorm
```
行宽 <= 1024      → 单 warp 或单 block，行数据在 register
行宽 1024–8192    → 单 block 多轮
行宽 > 8192       → online 两遍
行数 < SM 数      → grid-stride 一 CTA 多行
```

## Scan
```
N <= 4096         → 单 CTA block scan
N <= 1e7          → 两遍法（局部和 + 前缀 + 回填）
N > 1e7           → decoupled lookback（单遍）
```

## Sort
```
N <= 2048         → BlockRadixSort（寄存器）
N 中等            → DeviceRadixSort（多 pass）
radix bits        → 4–8 bits/pass 调优
```

## Elementwise
```
N < 1e5           → 考虑融合
N%4==0 && 16B对齐 → float4 向量化
else              → 标量 + 尾部
```

## Gather/Scatter
```
索引有规律        → 向量化
索引随机          → 标量 + shared 缓存热点
scatter 有冲突    → warp-aggregated atomics
```

## Sparse (SpMV)
```
nnz_per_row < 4   → 一 warp 多行
4–32              → 一 warp 一行
> 32              → 一 warp 一行 + 多轮
2:4 结构化        → sparse tensor core
```

## MoE
```
均衡              → 固定容量 dispatch
不均衡            → dynamic scatter
top-k 小          → 直接 gather
top-k 大          → 排序后分桶
```

---

# 七、核心结论

## 1. 分桶判据随算子类型变化，但有统一框架

所有算子都能归结到 **8 条通用判据**（并行度、波次量化、归约深度、跨块依赖、算术强度、访存规律性、对齐性、负载均衡），只是**权重不同**。

## 2. 每个算子类有一条"最粗的线"

| 算子 | 最粗分桶线 |
|------|-----------|
| GEMM | M==1 → GEMV |
| Conv | depthwise / 1×1 → 换算法 |
| Attention | head_dim + seq_q==1 |
| Reduce | 归约长度 vs 1024 |
| Scan | 元素数 vs CTA 容量 |
| Elementwise | 对齐性 |
| MoE | 负载均衡度 |

## 3. 最佳学习范本是 CUB

`cub/device/dispatch/` 目录下，每个算子的 dispatch 都是 **L1 算法选择 → L2 规模分档 → L3 策略模板** 的三层结构，代码清晰、注释完整，是理解"如何工程化分桶"的最佳教材。

## 4. 阈值必须实测，但有起点

- **起点**：本报告的速查表（基于业界常用值）
- **校准**：扫 shape 画性能曲线，找到突变点
- **验证**：用 NCU 确认瓶颈类型是否与分桶假设一致

## 5. 先少后多

**先实现 3–5 个桶覆盖 80% 场景，再按实测数据扩展。** 桶越多维护成本越高，且容易过拟合到某个特定 shape。
