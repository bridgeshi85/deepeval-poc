# 备忘：LangChain v1 的 Agent API 迁移

记录日期：2026-10-20。用途：后续文章写作参考。

## 官方来源

- [LangChain v1 migration guide — Migrate to create_agent](https://docs.langchain.com/oss/python/migrate/langchain-v1#migrate-to-create_agent)
- [create_agent API reference](https://reference.langchain.com/python/langchain/agents/factory/create_agent)

官方迁移指南的核心观点（中文转述，非原文引用）：
LangChain 在 v1.0 之前推荐使用 `langgraph.prebuilt.create_react_agent` 构建 Agent；
现在推荐使用 `langchain.agents.create_agent`。

## 文章中需要区分的两条路径

1. **旧代码兼容修复**：`create_tool_calling_agent` 和 `AgentExecutor` 的旧版用法
   可以从 `langchain_classic.agents` 导入。此前遇到的 `ImportError` 属于这一类，
   改导入路径不等于完成新版 Agent API 迁移。
2. **新版 API 迁移**：新开发优先使用 `langchain.agents.create_agent`。
   官方上述段落主要对比的是 `langgraph.prebuilt.create_react_agent` 与
   `create_agent`，并非 `create_tool_calling_agent` 的逐项替换说明。

## 与本项目相关的迁移要点

| 维度 | 旧版研究员实现 | 使用 `create_agent` 后 |
| --- | --- | --- |
| 构建方式 | `create_tool_calling_agent` + `AgentExecutor` | `create_agent`，返回基于 LangGraph 的 Agent 图 |
| 系统提示词 | `ChatPromptTemplate` 中的 system 消息 | `system_prompt` 参数 |
| 用户输入 | 模板变量，如 `question`、`options` | 将题目、选项等组织为 `messages` |
| 工具调用历史 | 提示词中声明 `agent_scratchpad` | 框架维护消息和工具调用循环 |
| 答案读取 | `result["output"]` | 从 `result["messages"]` 的最终 AI 消息读取；内容可能是文本或内容块 |
| 教授反思链 | `prompt \| llm.with_structured_output(...)` | 可以保留，不必因研究员迁移而改写 |

注意：表格是针对本项目旧版实现的迁移整理，不是官方对照表的逐字翻译。
真正迁移时需要同步检查初始研究员、接收批评的研究员及其调用方，
不能只替换 import。

## 可用于文章的切入点

“复现书中的 Agent 示例时，首先遇到的可能不是模型问题，而是框架 API 代际差异。”
可以从本次导入报错展开，说明“使用 classic 包保留旧接口”与
“迁移到当前推荐的 `create_agent`”是两个不同决策，再引出
LangChain 的高层 Agent API 与 LangGraph 底层执行图的关系。

发表前应重新核对官方文档及示例依赖版本；以上是写作素材，不代表项目已完成迁移。


### 🎯 选题 2（实战篇）：给客服 Agent 搭评测 Harness——一个 Task Completion 过了但 Tool Correctness 没过的真实案例

**💡 素材关联**：已跑通的客服 Agent Demo（`agent_plain.py` → `agent_instrumented.py` → 三个测试文件），尤其是那个"故意设计成边界情况"的第三个 golden

**文章价值**：这是选题 1 的落地版——不讲抽象指标定义，直接复盘一个真实跑出来的分歧案例：为什么任务完成度过了，工具调用正确性却没过，这种分歧到底暴露了 Agent 的什么问题。有真实分数、真实 trace 截图，比纯教程更有说服力。

**目标用户**：已经理解概念、想看"评测到底怎么落地成代码"的读者；正在把自己的 Agent 接入 DeepEval 的工程师。

**关键问题**：

1. 4 行埋点代码（`CallbackHandler` + `@observe`）具体做了什么，为什么改造成本这么低？
2. `test_agent.py`、`test_agent_extended.py`、`test_agent_correctness.py` 三个文件分别验证了什么，为什么要拆开写？
3. 那个边界案例里，Task Completion 和 Tool Correctness 具体在哪个环节出现分歧？这说明了什么设计问题？

**参考资料**：自己的 Agent 评测 Demo repo（GitHub 可直接放代码链接引流）

---

### 🎯 选题 3（可观测篇）：DeepEval Trace 数据不出内网——自建 OTel Collector 追踪 Agent 调用链

**💡 素材关联**：自建 Collector 方案 + Chapter 9《Production Deployment and Observability》

**文章价值**：三部曲的收尾——评测跑通之后，下一个问题是"生产环境的 Agent trace 数据能不能不出公司内网"。这篇直接给出可落地的自建方案，是中文互联网目前几乎空白的方向，也最贴合 K8s/Helm 的技术背景，写出来差异化最强。

**目标用户**：数据合规要求高、想把 Agent 可观测性纳入现有基础设施（ELK/Grafana）的团队。

**关键问题**：

1. DeepEval 默认的 `ConfidentSpanExporter` 把数据发到哪，怎么替换成自定义 `OTLPSpanExporter`？
2. 用 Helm 部署 OTel Collector 的具体步骤，Collector 后面接 ELK 要配什么 exporter？
3. 用选题 2 那个客服 Agent 案例做验证——自建链路能不能同样定位到 Task Completion / Tool Correctness 分歧的那次调用？

**参考资料**：OTel Collector Helm Chart、Confident AI OpenTelemetry 文档
