# document-transfer

CUDA / GPU 编译 / CUTLASS / CUTE 相关技术文档资料仓库。

## 目录结构

```
docs/
├── cuda/                  # CUDA 编程指南
│   ├── CUDA_C_Programming_Guide.pdf   # CUDA C 编程指南（官方 PDF）
│   └── CUDA_C_Programming_Guide.txt   # 纯文本版
├── gpu/                   # GPU 编译与优化
│   ├── CUDA_C_Best_Practices_Guide.pdf / .txt   # CUDA C 最佳实践指南
│   ├── PTX_ISA.pdf / .txt                        # PTX ISA 指令集文档
├── compilation/           # 编译相关
│   └── cuda-compiler-driver-nvcc.pdf    # nvcc 编译器驱动文档
├── ncu/                   # NVIDIA Nsight Compute 性能分析工具
│   ├── ncu_*_NsightCompute.txt         # NCU 用户指南（纯文本）
│   ├── ncu_*_ProfilingGuide.txt/.pdf   # 性能分析指南
│   └── ncu_latest_*.pdf                # PDF 版
├── cutlass/               # CUTLASS（CUDA 线性代数模板库）
│   ├── README.md / CHANGELOG.md / PUBLICATIONS.md ...
│   └── media-docs/        # CUTLASS 官方 media/docs 文档（124 个 md/rst）
├── cute/                  # CUTE（CUTLASS 的布局/张量抽象库）
    ├── 00_quickstart.md   # 快速入门
    ├── 01_layout.md       # 布局（Layout）
    ├── 02_layout_algebra.md  # 布局代数
    ├── 03_tensor.md       # 张量（Tensor）
    ├── 04_algorithms.md   # 算法
    ├── 0t_mma_atom.md     # MMA 原子操作
    ├── 0x_gemm_tutorial.md# GEMM 教程
    ├── 0y_predication.md  # 谓词（Predication）
    └── 0z_tma_tensors.md  # TMA 张量（Hopper+）
└── cudnn/                 # cuDNN / cuBLAS 集成参考
    ├── CUTLASS_cuDNN_integration.cmake  # CUTLASS 中 cuDNN 集成配置
    └── CUTLASS_cuBLAS_integration.cmake # CUTLASS 中 cuBLAS 集成配置

papers/                    # LLM/Agent 驱动 kernel 生成与优化论文（151 篇，2026 年 1-12 月）
├── 2606.*.pdf             # 2026 年 6 月（11 篇）
├── 2607.*.pdf             # 2026 年 7 月
├── 2608.*.pdf             # 2026 年 8 月
├── 2609.*.pdf             # 2026 年 9 月
├── 2610.*.pdf             # 2026 年 10 月
├── 2611.*.pdf             # 2026 年 11 月（17 篇）
├── 2612.*.pdf             # 2026 年 12 月（最新，19 篇）
└── rua/                   # RUA（Robot-Use Agent，具身智能）论文 58 篇（含 6 篇综述，2026 年 8-12 月）

books/                     # 书籍
├── Machine-Learning-Systems-Vol1.pdf    # Harvard CS249r Vol1（1493 页）
├── Machine-Learning-Systems-Vol2.pdf    # Harvard CS249r Vol2（1686 页）
└── Hermes-Agent橙皮书2.0.pdf             # Hermes Agent 实战指南（122 页）

research/                  # 专题调研报告（Markdown + Word）
├── agent-survey/          # Agent 架构深度调研（5 个 Agent × 12 维度）
├── embodied-ai/           # 无问芯穹具身智能调研（4 个开源项目）
└── cuda-bucketing/        # CUDA 算子 Shape 分桶调研（13 类算子）
```

### papers/ 论文覆盖方向
- **CUDA 算子生成与优化**：CUDA-Harness、CAKE、AsmEvo、KernelZero、KernelOPT
- **Triton 算子**：RealisticTritonBench、AI as a Compiler（绕过 Triton 编译器）、Trident、TileBench
- **DSL / Tile 抽象**：TileCas、A Simplified Layout Algebra for GPU Kernels、TileSight
- **CUTLASS / CuTe**：CuTeGen、Hardware-Aware Features for CUTLASS Kernel Selection
- **Benchmark**：KernelGenBench、PTXBench、MetaKernelBench、D2K-Bench、EdgeKernelBench
- **验证与正确性**：Proving LLM-Generated GPU Kernels Correct and Safe、RESOLVE
- **RUA / 具身智能**：见 `papers/rua/`（下述）

### papers/rua/ — RUA（Robot-Use Agent）论文 58 篇

**RUA = Robot-Use Agent**：把预训练视觉语言模型（VLM）扩展为多轮控制器的具身智能体，通过「使用」机器人（调用技能 / 生成代码 / 操作接口）完成长时程操作任务，区别于 VLA（Vision-Language-Action）直接输出动作策略。方向文献集中在 2026 年 9–12 月，尚无独立综述。

| 内容 | 篇数 | 说明 |
|---|---|---|
| 综述 / Survey | 6 | Agentic Robotics: A Functional Perspective（2611.39572）、Toward Agentic Robotics: Harness 设计大规模研究（2611.34778）、Physical AI Survey（2610.21171）、World-Action Models Survey（2609.16074）、Weights or Skills? Survey（2608.01851）、Recursive Self-Improvement in Embodied Agents（2612.06775）|
| 研究论文 | 52 | Native-RUA、RUABench、StreamRUA、Bayesian-RUA、Nav-RUA、PyRUA-Coder、Unified-RUA、SpecRUA、MobileRUA、FlashRUA、RUAcc-3D、e2RUA、Fast-RUA、JustRUA、OpenRUA、RUIBench、Toward Agentic Robotics、Robota-RSI、SEEK、GrimoDex 等 |
| 索引 | — | 见 `papers/rua/README.md`（含全部 58 篇的 arXiv 编号、日期、标题与方向归类）|

主要方向：RUA 系统与模型 / Benchmark 与评测 / 训练与自进化 / 接口·Harness·芯片-云边协同。

## books/ 书籍

| 文件 | 页数 | 说明 |
|------|------|------|
| `Machine-Learning-Systems-Vol1.pdf` | 1493 | Harvard CS249r《Introduction to Machine Learning Systems》—— AI 系统基础 |
| `Machine-Learning-Systems-Vol2.pdf` | 1686 | Harvard CS249r《Scaling Machine Learning Systems》—— 规模化系统 |
| `Hermes-Agent橙皮书2.0.pdf` | 122 | 《Hermes Agent 从入门到精通》—— Nous Research 开源 Agent 框架实战 |

来源：[harvard-edge/cs249r_book](https://github.com/harvard-edge/cs249r_book)（mlsysbook.ai）、[alchaincyf/hermes-agent-orange-book](https://github.com/alchaincyf/hermes-agent-orange-book)。

## research/ 调研报告

本目录收录自行完成的专题调研文档（Markdown + Word 双版本）。

### research/agent-survey/ — Agent 架构深度调研

对 5 个主流 Agent 的 12 维度横向对比（Claude Code / Hermes Agent / Codex CLI / DeepSeek Harness / Pi）。

| 文件 | 内容 |
|------|------|
| `01-架构对比报告.md` | 维度 1-10：定位、生态、技术栈、模型、Harness 核心、工具权限、多 Agent、能力、体验、成本 |
| `02-速查对比表.md` | 6 张速查对比表 |
| `03-架构哲学与AVO迁移.md` | 维度 11-12：四种架构哲学对比 + AVO 项目可迁移清单 |
| `README.md` | 总索引与核心结论 |

核心发现：四种架构哲学（大而全 / 安全优先 / 极简 / 插件化），以及 Pi 的会话树、DSH 的可替换 agent-loop、Hermes 的压缩不变量三大设计。

### research/embodied-ai/ — 无问芯穹具身智能调研

无问芯穹（Infinigence AI）具身智能开源生态的四个核心项目（GitHub 组织 `RLinf`）。

| 文件 | 内容 |
|------|------|
| `无问芯穹具身智能调研.md` | 全景分析：RLinf（RL 训练基础设施）、RPent（递归物理 Agent）、ApxInf-robo（Rust 边缘推理）、RLark（云原生编排） |

核心发现：四层架构（训练→Agent→推理→云平台）；RPent 的「Harness VLA」思路（冻结 VLA + 记忆引导 Agent，RoboTwin 48%→72%）；ApxInf 的 Agentically optimized CUDA Kernels。

### research/cuda-bucketing/ — CUDA 算子 Shape 分桶调研

针对 kernel 级算子开发中"按输入 shape 分桶、分派不同 kernel 路径"的系统调研。

| 文件 | 内容 |
|------|------|
| `CUDA-Shape分桶调研.md` | GEMM 的五条分桶判据（并行度、波次量化、K 迭代、算术强度、对齐） |
| `CUDA算子类型分桶全面调研.md` | 13 类算子的分桶方案（GEMM/Conv/Attention/Reduce/Scan/Sort/Elementwise/Norm/Gather/Sparse/MoE/FFT） |
| `CUDA分桶策略网络资料补充.md` | CUB/Triton 源码实证 + arXiv 论文（CUTLASS kernel selection、Seer） |
| `官方CUDA库生产分桶策略.md` | cuDNN/cuBLAS/CUTLASS/CUB 四个官方库的生产级分桶实践 |

核心发现：生产库的分桶**一半以上是"过滤"而非"排序"**（layout/dtype/结构/workspace/确定性五道硬约束）；cuBLAS heuristics cache 参数（8192 条、1KB/条、LRU）；CUB reduce 只用两档；NVIDIA 官方启发式并非最优（实测比学习型选择器差 64.2%）。

## 内容说明

- **CUDA 编程指南**：CUDA C++ 编程模型、线程层次、内存层次、性能优化的权威文档。
- **PTX ISA**：并行线程执行（Parallel Thread Execution）指令集完整规范。
- **NCU 文档**：NVIDIA Nsight Compute 性能分析工具的使用与 Profiling 指南。
- **CUTLASS**：NVIDIA 的开源 CUDA 模板库，提供高性能 GEMM/卷积的模板化实现，是 flash-attention 等高性能算子的重要参考。
- **CUTE**：CUTLASS 的布局与张量抽象层，用于描述 GPU 内存布局（Layout）、张量（Tensor）和 MMA 原子操作，是现代 CUDA 内核开发（特别是 tensor core 编程）的核心概念库。

材料主要来自 NVIDIA 官方文档（docs.nvidia.com）与 NVIDIA/cutlass 仓库。
