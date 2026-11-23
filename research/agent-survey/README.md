# Agent 深度调研 · 总索引

> 调研对象：Claude Code、Hermes Agent、Codex CLI、DeepSeek Harness、Pi
> 完成时间：2026-11
> 覆盖维度：全部 12 项

## 📁 文档结构

| 文件 | 内容 | 大小 |
|------|------|------|
| `01-架构对比报告.md` | **维度 1-10**：定位、生态、技术栈、模型、Harness 核心、工具权限、多Agent、能力、体验、成本 | 15.7 KB |
| `02-速查对比表.md` | 6 张速查表，快速横向对比 | 3.1 KB |
| `03-架构哲学与AVO迁移.md` | **维度 11-12**：四种架构哲学深度对比 + AVO 可迁移清单 | 19.5 KB |

## 🎯 核心结论速览

### 5 个 Agent 的定位

| Agent | Stars | 一句话 |
|-------|-------|--------|
| **DeepSeek Harness** | 282.5k | 一切皆插件，连 agent loop 都可替换（3个月冲到第一） |
| **Hermes Agent** | 264.0k | 一套 core 驱动 20+ 平台，自进化 |
| **Claude Code** | 155.9k | 终端编码 Agent 行业标杆 |
| **Codex CLI** | 135.6k | Rust + 原生沙箱，安全优先 |
| **Pi** | 122.4k | 极简主义，会话树设计 |

### 四种架构哲学

```
大而全              安全优先         极简              插件化
Claude Code / Hermes  →  Codex  →  Pi  →  DeepSeek Harness
   （开箱即用）        （沙箱）  （不做）   （无内核）
```

### 三个最值得深思的设计

1. **Pi 的会话树**：消息形成树，branch 是天然能力 → **直接对应 AVO 的 lineage**
2. **DSH 的可替换 agent-loop**：唯一值得硬编码的是"可替换性"本身
3. **Hermes 的压缩不变量**：prompt caching 神圣，压缩是唯一允许的 cache break

### AVO 项目 7 项可迁移改进（按优先级）

| 优先级 | 改进 | 借鉴自 |
|-------|------|--------|
| 🔴 P0 | 分层上下文压缩 | Hermes |
| 🔴 P0 | failures.md 失败记忆 | - |
| 🟠 P1 | lineage 显式树结构 | Pi |
| 🟠 P1 | 可插拔变异算子 | DSH |
| 🟡 P2 | 事件钩子系统 | DSH |
| 🟡 P2 | 工具沙箱与限额 | Codex |
| 🟢 P3 | ctx 原语化重构 | DSH |

## 📊 主要资料来源

- GitHub API 元数据（stars/forks/language/license）
- `anthropics/claude-code` README
- `NousResearch/hermes-agent` AGENTS.md（架构不变量 + 压缩算法）
- `openai/codex` README + docs/sandbox.md + codex-rs 结构
- `deepseek-ai/deepseek-harness` README.zh.md + docs/architecture.zh.md + agent-lifecycle.zh.md
- `earendil-works/pi` README + docs/how-pi-works.md
