# Agent 架构哲学深度对比 + AVO 可迁移清单

> 维度 11-12：架构哲学对比 & 对 AVO / CUDA Kernel 优化项目的可迁移经验
> 承接《01-架构对比报告.md》（前 10 维度）

---

# 维度 11：架构哲学对比 ⭐

## 一、四种架构哲学的本质

把 5 个 Agent 按"什么是不可让渡的核心"来划分，得到四种截然不同的路线：

```
                    可替换程度
          低 ◄──────────────────────────────► 高

  大而全派              安全派         极简派        插件派
  ┌──────────┐      ┌─────────┐    ┌────────┐   ┌──────────┐
  │Claude Code│      │  Codex  │    │   Pi   │   │   DSH    │
  │  Hermes   │      │         │    │        │   │          │
  └──────────┘      └─────────┘    └────────┘   └──────────┘
   核心即产品         沙箱即核心    会话即核心    无核心
```

### 1. 大而全派（Claude Code / Hermes）

**核心主张：开箱即用的完整体验**

- Claude Code：把编码场景做到极致——子 Agent、Hooks、Skills、MCP、Checkpoints 全部内建
- Hermes：**一套 agent core，驱动 20+ 种外壳**（CLI/TUI/桌面/Web/IM 网关）——「一次编写，到处运行」

**共同特征**：
- 有明确的产品形态和使用场景
- 扩展性通过**受控的扩展点**实现（Hooks、Skills、Plugins）
- 核心不可替换，但周边完全可扩展

**代价**：核心复杂（Hermes 的 agent/ 目录下有几十个模块），定制被限制在框架预设的扩展点内。

---

### 2. 安全派（Codex CLI）

**核心主张：安全边界高于一切**

- **Rust 实现**：内存安全 + 性能
- **bubblewrap + seccomp**：Linux 原生沙箱，不是应用层模拟
- **3 种 sandbox_mode**：read_only / workspace_write / danger_full_access
- **4 种 approval_policy**：never / on_request / on_request_rule / unless_trusted

**关键洞察**：
> Codex 的架构设计起点不是"Agent 能做多少事"，而是"Agent 做错事时最多能造成多大伤害"。

这是**风险优先**的设计思维，与其余四家（能力优先）正好相反。

---

### 3. 极简派（Pi）

**核心主张：Adapt Pi to your workflows, not the other way around**

Pi 的三条"不做"：
1. ❌ 不做 sub-agents
2. ❌ 不做 plan mode
3. ❌ 不加额外沙箱（用 OS 进程权限）

官方原话：
> "Pi ships with powerful defaults but skips features like sub-agents and plan mode. **Ask Pi to build what you want, or install a package that does it your way.**"

**这是极致的"不做决定"哲学**——把功能取舍的决定权交还用户。

**Pi 的杀手级设计：会话树（Session Tree）**

```
当前 entry（active branch 的末端）
        ↑
    ┌───┴───┐
    │ turn3 │
    └───┬───┘
    ┌───┴───┐      ┌────────┐
    │ turn2 ├─────►│ turn2' │  ← 分支！
    └───┬───┘      └────────┘
    ┌───┴───┐
    │ turn1 │
    └───────┘
```

- 消息和事件形成**树**，每条路径是一个 **branch**
- active branch 供给模型上下文
- **fork / clone / 回退成为架构内建能力**，而非后加的功能
- 持久化：JSONL，每条 entry 有 ID + parent 引用
- 压缩：插入 summary entry，**原始 entries 保留在会话树中**

> 💡 **这个设计对 AVO 极其重要**——详见维度 12。

---

### 4. 插件派（DeepSeek Harness）⭐ 最激进

**核心主张：Everything is a Plugin —— 没有特权内核**

DSH 的架构声明：
> "产品的每一部分都是插件，包括模型适配器、工具注册表、会话日志，以及 **agent loop（智能体循环）本身**，因此每个都可以从配置替换。**不存在需要打补丁的特权内核**：扩展 dsh 的方式是把插件挂载到其他插件旁边。"

**理论基础**：Cordis 框架 + 论文《A Programming Paradigm for Spatiotemporal Composability》（arXiv:2608.25512）

**三大机制**：

1. **可逆副作用**
   > "各项注册都是副作用，会在其插件卸载时撤销。"
   —— 插件可以干净地热插拔，不留残留

2. **Cordis 上下文（ctx）**
   每个核心包向共享 ctx 贡献服务、类型化事件：
   | 包 | 职责 | ctx 键 |
   |---|---|---|
   | core/session | 仅追加的 SessionEvent 日志 | `ctx.sessions` |
   | core/system-prompt | 提示词片段与工具 schema 组装 | `ctx.systemPrompt` |
   | core/tools | 作用域化工具注册表 + 把关执行 | `ctx.tools` |
   | core/agent | Agent 接口 + 活跃注册表 | `ctx.agents` |
   | **core/agent-loop** | **默认驱动器（可整体替换）** | `ctx.agentLoop` |
   | core/scope | 按 agent 划分作用域的注册原语 | 库 |
   | llm/llm | 消息与流式词汇表 + 适配器 seam | `ctx.llm` |

3. **Profile + Bundle + 分层 Patch**
   - **profile**：具名组装（web / headless / sdk / sdk-minimal / acp）
   - **bundle**：Cordis 配置项 + 挂载代码的分发格式
   - **patch 分层**：
     ```
     profile 中的有序 bundles
          ↓
     cordis.patch.yml
          ↓
     home patch
          ↓
     --patch overlay（最高优先级）
     ```
   - 一条 patch 按 id 定位条目，替换其整个 config，或插入新条目

**Agent 生命周期的事件驱动模型**（从 agent-lifecycle.md 提取）：
```
User → Agent.followup(content)
  → agent/inbox/spliced, agent/inbox/inserted
  → Driver: agent/status=running
  → turn/start
  → 认领 pending 输入 + 一个 queued prompt
  → Tools.resolve()  ← 每个 proposed step 一次
  → system-prompt/assemble (waterfall)  ← 中间件模型
  → agent/pre-step (waterfall)  ← Hooks 可否决
  → step/start
  → agent/request (waterfall)
  → LLM.prepareCall(config, signal)
  → session 记录 system/message, user/message, request/header
  → 「从日志派生并冻结 request」
  → llm/stream (waterfall)
  → StreamChunk*
  → assistant/attempt → session 提交
```

**关键设计亮点**：
- **waterfall 中间件模型**：每个阶段都是可插拔的瀑布流，Hooks 可以否决或改写
- **「从日志派生并冻结 request」**：请求不是凭空构建，而是从 append-only 会话日志派生——可重放、可审计
- **取消语义严谨**：「取消发生在任一异步阶段时，system 和 users 都不提交」——保证原子性

---

## 二、"什么是一等公民"决定架构形态

| Agent | 一等公民 | 架构后果 |
|-------|---------|---------|
| Claude Code | **编码任务流** | 围绕开发场景深度优化（/review /commit /test 等） |
| Hermes | **Agent Core** | 一套核心驱动 20+ 外壳，跨端一致性 |
| Codex | **安全执行** | 沙箱成为架构基石，而非附加功能 |
| DSH | **插件** | 无内核，一切可换，但概念门槛高 |
| Pi | **会话树** | 简洁到极致，branch/fork 天然 |

---

## 三、核心张力：扩展性 vs 可用性

```
扩展性高
   ▲
   │  DSH ●
   │        （理论最强，但门槛最高）
   │  Pi ●
   │      （简单可扩展，但功能需自建）
   │           Hermes ●
   │           （扩展点丰富，核心复杂）
   │  Codex ●
   │         （安全优先，功能克制）
   │                    Claude Code ●
   │                    （开箱即用，扩展受控）
   └──────────────────────────────────────► 开箱可用性高
```

**没有最优解，只有取舍：**

| 如果你是... | 选 |
|------------|-----|
| 只想赶紧写代码 | Claude Code |
| 要跨平台长期陪伴 | Hermes |
| 在敏感环境跑 Agent | Codex |
| 要建自己的 Agent 产品 | DSH |
| 要嵌入自有系统 | Pi |

---

## 四、三个值得深思的设计选择

### 1. Pi 为什么"不做"子 Agent？

**表面理由**：保持极简
**深层逻辑**：子 Agent 会引入**上下文分裂**和**状态同步**问题——一旦有了并行，会话树的分支管理就开始复杂化。Pi 选择"不做"来保持架构纯度。

**启示**：不是所有功能都该内建。有时候"不做"比"做好"更难。

### 2. DSH 为什么把 agent-loop 也做成插件？

**表面理由**：一切皆插件
**深层逻辑**：**不同任务的循环语义不同**——编码任务需要 ReAct，长任务可能需要 Plan-Execute，评测可能需要单步。如果 loop 硬编码，就只能打补丁。

**启示**：**唯一值得硬编码的是"可替换性"本身。**

### 3. Claude Code 为什么保持闭源？

**表面理由**：商业考虑
**深层逻辑**：Claude Code 的价值很大程度在**提示词工程和模型协同调优**上——这部分是 Anthropic 的核心竞争力，开源等于交出 Know-how。

**启示**：开源与商业化的边界，往往取决于"护城河在哪里"。

---

# 维度 12：对 AVO / CUDA Kernel 优化项目的可迁移经验 ⭐

## 背景回顾

AVO 项目（`/data/lihl/code/AVO`）当前的挑战：
- **7 天连续自主演化**（论文数据）
- 基于 Triton/CUDA 实现 flash-attention kernel
- 演化到 v6 = 107.78 TFLOPS
- 架构：`Agent(P_t, K, f)` —— 谱系 + 知识库 + 评分函数

**核心问题：从 5 个 Agent 的架构里，能学到什么？**

---

## 一、【最重要】会话树模型 ↔ AVO 的谱系（Lineage）

### Pi 的会话树 vs AVO 的 lineage

| Pi 会话树 | AVO Lineage |
|-----------|-------------|
| 消息和事件形成树 | 版本形成谱系 |
| 每条路径是 branch | 每个演化分支 |
| active branch 供给上下文 | 当前最佳版本作为变异基础 |
| JSONL 持久化，entry 有 parent 引用 | `lineage.jsonl` + `versions/kernel_v{N}.py` |
| 压缩插入 summary entry，原始保留 | 历史版本全部保留，只追加 |

### 💡 关键洞察

**AVO 的谱系本质上就是一棵树，但当前实现可能偏线性。**

**建议改进**：
1. **显式化谱系树结构**：在 `lineage.jsonl` 中记录每个版本的 `parent_version`，而不仅是版本号
2. **支持多分支并行演化**：从同一个父版本出发探索多个方向（对应 Pi 的 branch）
3. **"回退"作为一等操作**：如果 v7 变差，能干净地回到 v6 并尝试另一条路径（Pi 的 fork/clone）
4. **压缩而非删除**：当谱系太长时，插入 summary 记录，但原始版本永久保留（Pi 的做法）

---

## 二、上下文压缩策略：7 天演化的生命线

### 各家的压缩机制对比

| Agent | 策略 | 关键参数 |
|-------|------|---------|
| Claude Code | 自动压缩 + Checkpoints | /compact 手动控制 |
| **Hermes** | **两层压缩** | 会话卫生 85%，ContextCompressor 50%（可配 per-model 覆盖） |
| DSH | 会话事件日志 + 派生 | append-only，可重放 |
| **Pi** | **summary entry 替换** | 原始 entries 保留在树中 |

### Hermes 的压缩算法（值得直接借鉴）

从 Hermes 源码文档提取的流程：
```
1. 先剪枝旧工具结果（无 LLM 调用，零成本）
2. 再选择压缩边界
3. 用 auxiliary 压缩模型生成结构化 summary
4. 保留 protect_first_n（前 N 条，通常是 system + 首批用户输入）
5. 保留 protect_last_n（最近 N 条，保证连续性）
```

**关键设计不变量**（Hermes 的硬性规定）：
> "Prompt caching 神圣不可侵犯。**永远不要**在对话中途改动过去的上下文、切换工具集、重新加载记忆、或重建 system prompt。**唯一的例外是压缩。**"

### 💡 对 AVO 的建议

**问题场景**：AVO 跑 7 天，agent 对话历史会爆掉。

**可落地方案**：
```python
# 在 avo/agent.py 中实现分层压缩
def compress_if_needed(messages):
    if tokens(messages) > THRESHOLD * context_window:
        # 1. 先无损剪枝：旧工具的完整输出 → 只保留摘要行
        prune_old_tool_results(messages, keep_recent=5)
        
        # 2. 若仍超限，做 LLM 摘要
        if tokens(messages) > THRESHOLD * context_window:
            summary = llm_summarize(
                messages[protect_first: -protect_last],
                focus="保留所有已证伪的方向、关键性能数字、失败的尝试"
            )
            # 3. 重组成 [system, 前N条, summary, 后M条]
            messages = reassemble(messages, summary, protect_first_n=3, protect_last_n=20)
```

**关键**：压缩时要**保留"已证伪方向"清单**——这是 AVO 最有价值的知识，丢了会重复踩坑。

---

## 三、可替换的 Agent Loop：对比不同变异策略

### DSH 的启示

DSH 把 `ctx.agentLoop` 做成可替换插件。对 AVO 意味着：

```python
# 当前 AVO 的变异算子是固定的 agent 循环
# 可改为可插拔的算子注册表

class VariationOperator(ABC):
    @abstractmethod
    def vary(self, lineage, knowledge, score_fn) -> Candidate:
        ...

class AgenticVariation(VariationOperator):
    """论文原版：自主 agent 循环"""
    def vary(self, ...):
        # 提案 → 编辑 → 评估 → 诊断 → 修复
        ...

class SimpleMutation(VariationOperator):
    """基线：固定启发式变异"""
    def vary(self, ...):
        ...

class CrossoverVariation(VariationOperator):
    """交叉算子"""
    def vary(self, ...):
        # 组合两个高分版本的特征
        ...

# evolve.py 中
OPERATORS = {"agentic": AgenticVariation(), "simple": SimpleMutation(), ...}
op = OPERATORS[config.operator]
```

**价值**：
- 能在**同一评分框架**下对比不同变异策略（这正是论文的核心对比）
- 便于 ablation study
- 新算子即插即用

---

## 四、原语化的工具设计

### DSH 的 ctx 划分启示

DSH 把能力拆成**作用域化的 ctx 原语**（sessions / systemPrompt / tools / agents / agentLoop / llm）。

**对 AVO 的映射**：

| DSH ctx 键 | AVO 对应 |
|-----------|---------|
| `ctx.sessions` | 演化步记录、transcript |
| `ctx.systemPrompt` | 变异 agent 的提示词组装 |
| `ctx.tools` | 工具集（读写 kernel、跑 eval、查谱系） |
| `ctx.agentLoop` | **变异算子**（可替换）|
| `ctx.llm` | GLM/DeepSeek 客户端 |
| — | **`ctx.knowledge`**（AVO 独有：CUDA/PTX 知识库）|
| — | **`ctx.scoring`**（AVO 独有：评分函数 f）|

**建议**：把 `avo/` 包重构为可组合的 ctx 原语，每个模块只负责一件事，通过显式注册互相发现。

---

## 五、沙箱与安全：长时间无人值守的关键

### Codex 的启示

AVO 跑 7 天无人值守，agent 有 shell 权限——**风险极高**。

**Codex 的分级策略**：
| sandbox_mode | 权限 | 适用 |
|-------------|------|------|
| read_only | 只读 | 分析阶段 |
| workspace_write | 只能写工作区 | **AVO 推荐** |
| danger_full_access | 全权限 | 测试/沙箱机 |

| approval_policy | 行为 |
|----------------|------|
| never | 从不询问（危险） |
| on_request | 每次申请 |
| on_request_rule | 按规则申请 |
| unless_trusted | 受信目录外才问 |

### 💡 对 AVO 的防御性建议

```python
# 关键防护
1. 限制工具范围：
   - 只允许写 task/candidate/ 和 lineage/ 目录
   - 禁止 rm -rf、git reset --hard 等危险操作
   - 网络访问白名单（只允许 arxiv/nvidia docs）

2. 资源限额：
   - 每步工具调用上限（当前已有 60 次）
   - 单次 eval 超时（如 300s）
   - GPU 显存保护（防止 OOM 拖垮机器）

3. 断点恢复：
   - 每步结束强制 checkpoint
   - 崩溃后从最近 checkpoint 恢复，不丢演化进度
```

---

## 六、Hook/事件驱动的可观测性

### DSH 的 waterfall 事件模型

DSH 的每个生命周期阶段都是一个 **waterfall**（瀑布流）：
```
agent/pre-step   ← 可在这一步否决或改写
agent/request    ← 可在请求发出前修改
agent/request-error ← 可在失败时决定重试策略
```

### 💡 对 AVO 的建议

给演化循环加上事件钩子：
```python
EVENTS = {
    "before_proposal": [],   # 提案前（可注入知识）
    "after_edit": [],        # 编辑后（可静态检查）
    "before_eval": [],       # 评估前（可验证）
    "after_eval": [],        # 评估后（可记录/告警）
    "before_commit": [],     # 提交前（可审查）
    "on_stagnation": [],     # 停滞时（触发监督者）
}

def emit(event, **kwargs):
    for hook in EVENTS[event]:
        result = hook(**kwargs)
        if result is False:  # hook 可否决
            return False
    return True
```

**价值**：
- 监督者（supervisor）可以挂到 `on_stagnation` 上
- 评估结果可以挂到 `after_eval` 上做实时监控
- 未来加新功能不用改主循环

---

## 七、记忆机制对比与 AVO 改进

| Agent | 记忆层次 | AVO 对应 |
|-------|---------|---------|
| Claude Code | CLAUDE.md（项目/用户/本地）+ Auto-Memory | 缺少跨项目的 kernel 优化经验 |
| Hermes | memory（agent 笔记 + user profile）+ Skills + session_search | `lineage/memory.md` |
| DSH | append-only SessionEvent 日志 | `lineage/run.log` |
| Pi | JSONL 会话树 + summary entry | `lineage/lineage.jsonl` |

### 💡 AVO 记忆系统的三层建议

```
L1 工作记忆（单步内）
  └─ agent.messages（当前变异步的对话）

L2 短期记忆（跨步）
  └─ 最近 N 步的版本、分数、关键发现
  └─ 压缩摘要

L3 长期记忆（跨重启）
  └─ lineage/memory.md：agent 主动维护的结论
  └─ knowledge/：领域知识（CUDA/PTX/FA4）
  └─ NEW: failures.md ← 建议新增
         「已证伪方向清单」——哪些优化尝试失败了、为什么
```

**`failures.md` 的价值**：AVO 论文里监督者会生成"3-5 个新方向"，如果能知道"哪些已经试过且失败"，就能避免重复探索。

---

## 八、优先级排序的落地清单

按**投入产出比**排序，给 AVO 项目的改进建议：

| 优先级 | 改进项 | 预估工作量 | 预期收益 |
|-------|-------|-----------|---------|
| 🔴 P0 | **分层上下文压缩**（借鉴 Hermes） | 2-3 天 | 支撑 7 天连续运行不崩 |
| 🔴 P0 | **failures.md 失败记忆** | 0.5 天 | 避免重复踩坑 |
| 🟠 P1 | **lineage 显式树结构**（借鉴 Pi） | 1-2 天 | 支持多分支探索/干净回退 |
| 🟠 P1 | **可插拔变异算子**（借鉴 DSH） | 2-3 天 | 支持策略对比实验 |
| 🟡 P2 | **事件钩子系统** | 1-2 天 | 可观测性 + 易扩展 |
| 🟡 P2 | **工具沙箱与限额**（借鉴 Codex） | 1-2 天 | 无人值守安全 |
| 🟢 P3 | **ctx 原语化重构**（借鉴 DSH） | 3-5 天 | 长期可维护性 |

---

## 九、一句话总结

> **AVO 已经抓住了论文的核心（Agent 作为变异算子），但 5 个成熟 Agent 教会我们的是"工程化细节"：
> 如何在 7 天里不死（压缩）、如何不重复犯错（失败记忆）、如何探索多条路径（谱系树）、
> 如何安全地跑（沙箱）、如何换策略（可插拔 loop）。
> 这些细节决定了复现能否真的跑完 7 天并超越论文。**
