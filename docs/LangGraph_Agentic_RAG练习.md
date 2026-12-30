# Build Agentic RAG System — 6 小时实战跟练指南

我检查了 Eden Marco 的 [langgraph-course / project/agentic-rag](https://github.com/emarco177/langgraph-course/tree/project/agentic-rag) 分支，包括 README、依赖配置、`ingestion.py`、`graph.py` 和项目文件结构。

建议采用 **按照课程逐步实现 + 每阶段独立验证 + 最后进行工作流测试** 的方式，而不是直接运行最终代码就结束。

最终目标是完成一个可以在本地运行、支持 Corrective RAG、Self-RAG 和 Adaptive RAG 的 LangGraph Demo。

**学习进度** 预计 6 小时

/

## 一、先理解最终要实现什么

**User Question**

**Query Router**

判断使用本地知识库还是 Web Search

**Retrieve**

Chroma

**Grade Documents**

有效文档

**Web Search**

Tavily

网页结果

**Generate Answer**

**Reflection**

Hallucination Grader → Answer Grader

三个反馈结果分别结束流程，或回到生成和搜索阶段。

这些概念的区别：

| 模式 | 核心能力 |
|--------|--------|
| Naive RAG | Retrieve → Generate |
| Corrective RAG | 评估文档相关性，不足时搜索 |
| Self-RAG | 评估答案质量，必要时重新生成 |
| Adaptive RAG | 根据问题类型选择检索来源 |

本次项目将以上机制组合到同一个 Graph 中。

## 二、阶段一：搭建项目并跑通本地检索

对应课程第 1–5 课 · 建议 1.5 小时

### Step 1. 克隆仓库并切换分支

建议使用 Windows 11 + VS Code + PowerShell；如果你更习惯 WSL Ubuntu，命令基本相同。

```powershell
git clone https://github.com/emarco177/langgraph-course.git

cd langgraph-course

git switch project/agentic-rag
```

确认当前分支：

```powershell
git branch --show-current
git log -1 --oneline
```

应该看到 `project/agentic-rag`。

**这里有个重要细节：** README 把每一课对应到一个 Git Commit。建议使用这些 Commit 对比每一课新增的代码，不要一开始就直接修改最终版本。

例如：

[Lesson 3 — Ingestion](https://github.com/emarco177/langgraph-course/commit/12bd85e)

[Lesson 4 — GraphState](https://github.com/emarco177/langgraph-course/commit/55f26d8)

[Lesson 5 — Retrieve Node](https://github.com/emarco177/langgraph-course/commit/1cb0579)

你可以保留当前最终版本作为参考，在自己的练习分支中逐步实现。

### Step 2. 安装 Python 依赖

仓库当前的 `pyproject.toml` 要求：

- Python 3.13 或更高版本。
- `uv` 包管理器。
- LangGraph、LangChain、Chroma、Tavily 等依赖。

注意：仓库 README 中写了 Python 3.10+，但实际依赖文件是 `requires-python = ">=3.13"`，所以建议以依赖文件为准。

首先检查工具：

```powershell
python --version
uv --version
```

如果没有安装 uv：

```powershell
winget install --id astral-sh.uv -e
```

然后执行：

```powershell
uv python install 3.13
uv sync --python 3.13
```

验证：

```powershell
uv run python --version
uv run python -c "import langgraph, langchain_chroma; print('OK')"
```

### Step 3. 配置环境变量

在项目根目录创建 `.env`：

```dotenv
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=agentic-rag-learning
```

其中：

- OpenAI：生成、Embedding、LLM 评分。
- Tavily：外部搜索。
- LangSmith：记录 Graph 执行过程。

如果暂时没有 LangSmith API Key，将 `LANGCHAIN_TRACING_V2` 设置为 `false`。

不要将真实 API Key 提交到 Git。

### Step 4. 理解项目结构

根据仓库当前实际文件：

```text
langgraph-course/
├── ingestion.py
├── main.py
├── pyproject.toml
├── uv.lock
├── langgraph.json
└── graph/
    ├── graph.py
    ├── state.py
    ├── consts.py
    ├── chains/
    │   ├── generation.py
    │   ├── retrieval_grader.py
    │   ├── hallucination_grader.py
    │   ├── answer_grader.py
    │   └── router.py
    └── nodes/
        ├── retrieve.py
        ├── grade_documents.py
        ├── web_search.py
        └── generate.py
```

注意划分职责：

- `ingestion.py`：负责文档获取、切分、建立向量索引。
- `chains/`：定义 Prompt 和 LLM Chain。
- `nodes/`：实现 Graph 节点逻辑。
- `state.py`：定义共享状态。
- `graph.py`：定义节点和执行路径。

### Step 5. 构建 Chroma 向量索引

打开 `ingestion.py`。

仓库使用 Lilian Weng 的三篇技术文章作为知识来源：

- LLM Powered Autonomous Agents
- Prompt Engineering
- Adversarial Attacks on LLMs

使用 `UnstructuredLoader` 加载，再通过 `RecursiveCharacterTextSplitter` 将内容分割成 Chunk。

当前仓库的配置：

```python
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250,
    chunk_overlap=0,
)
```

接下来你会发现，`Chroma.from_documents(...)` 是被注释掉的。

需要先取消注释，以便第一次运行时创建索引：

```python
vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=OpenAIEmbeddings(),
    persist_directory="./.chroma",
)
```

执行：

```powershell
uv run ingestion.py
```

验收标准：

- 程序能够成功加载文档。
- 能够调用 OpenAI Embeddings。
- 项目根目录生成 `.chroma/`。
- Chroma 中存在 `rag-chroma` Collection。

完成第一次索引后，建议重新注释建库代码，避免每次运行时重复写入文档。

### Step 6. 验证 Retrieve 节点

在项目根目录直接测试检索器：

```powershell
uv run python -c "from ingestion import retriever; docs = retriever.invoke('What is agent memory?'); print(len(docs)); print(docs[0].page_content[:500] if docs else 'NO DOCUMENTS')"
```

预期结果：

- `docs` 数量大于 0。
- 文档内容与 Agent Memory 或 Agent Architecture 相关。

特别提醒：仓库的 `ingestion.py` 在模块导入时仍会加载网页，所以这条验证命令也可能重新访问原始文章。后续可以将建库逻辑移至 `if __name__ == "__main__":` 中，把 Retriever 初始化与 Ingestion 分离。

**阶段一验收标准**

你应该可以回答三个问题：

1. Document 如何经过 Chunking 和 Embedding 存入 Chroma？
2. `GraphState` 如何在不同节点之间传递数据？
3. Retriever 如何根据 Question 返回 Documents？

只要检索能够正常返回相关文档，第一阶段就算完成。

---

## 三、阶段二：实现 Corrective RAG

对应课程第 6–9 课 · 建议 2 小时

本阶段的目标是：**当本地文档与问题不相关时，通过 Tavily 搜索补充知识，而不是直接使用不相关的上下文生成答案。**

### Step 7. 实现 Document Relevance Grader

参考：

[graph/chains/retrieval_grader.py](https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/chains/retrieval_grader.py)

定义 `GradeDocuments` Pydantic 模型，让 LLM 对每个检索到的文档进行相关性判断。

仓库采用：

```python
class GradeDocuments(BaseModel):
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )
```

输入：

```python
{
    "question": "What is agent memory?",
    "document": "..."
}
```

输出：

```python
GradeDocuments(binary_score="yes")
```

然后将其组合成：

```python
retrieval_grader = grade_prompt | structured_llm_grader
```

在 `graph/nodes/grade_documents.py` 中调用 Grader，对检索文档逐个评分。

仓库实际采用的策略是：

- 相关文档保留。
- 不相关文档过滤。
- 只要有任意文档不相关，就设置 `web_search=True`。

这意味着，即使部分文档相关，仍可能触发 Web Search。它是课程采用的简化策略，而不是唯一或最优的生产策略。

你首先应该保持和课程一致，后续再优化。

**验收：** 使用两份固定文档进行测试，一份包含 Agent Memory 信息，另一份包含完全无关的内容，检查 Grader 是否分别返回 `yes` 和 `no`。

### Step 8. 实现 Tavily Web Search

参考：

[graph/nodes/web_search.py](https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/nodes/web_search.py)

仓库使用：

```python
from langchain_tavily import TavilySearch

web_search_tool = TavilySearch(max_results=3)
```

执行：

```python
results = web_search_tool.invoke(
    {"query": "What is agent memory?"}
)
```

返回的 `results` 中包含网页搜索结果。

在 `web_search` 节点中，将搜索结果转换为 LangChain `Document`，然后补充到 Graph State 的 `documents` 中。

要特别检查：

- 搜索结果是否为空。
- Web Search 是否成功返回。
- 新文档是否被追加到已有文档。
- 是否可能重复追加同一批网页结果。

### Step 9. 实现 Generation Chain

参考：

[graph/chains/generation.py](https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/chains/generation.py)

Generation Chain 负责读取 Question 和 Documents，并生成答案：

```python
generation = generation_chain.invoke({
    "context": documents,
    "question": question,
})
```

Node 将生成结果保存到 `GraphState["generation"]`。

建议单独测试 Generation Chain，不必一开始就通过完整 Graph 测试。

给它一个固定问题和两段固定 Document，验证能否生成有依据的答案。

### Step 10. 组装 Corrective RAG Graph

打开 `graph/graph.py`。

此时需要以下节点：

- `RETRIEVE`
- `GRADE_DOCUMENTS`
- `WEBSEARCH`
- `GENERATE`

基本流程：

```mermaid
flowchart TD
    A[START] --> B[Retrieve]
    B --> C[Grade Documents]
    C --> D{Need Web Search?}
    D -->|No| E[Generate]
    D -->|Yes| F[Web Search]
    F --> E
    E --> G[END]
```

条件判断函数：

```python
def decide_to_generate(state):
    if state["web_search"]:
        return "websearch"
    return "generate"
```

条件边：

```python
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "websearch": "websearch",
        "generate": "generate",
    },
)
```

然后添加：

```python
workflow.add_edge("websearch", "generate")
workflow.add_edge("generate", END)
```

这部分完成之后，先不接入 Self-RAG。

### Step 11. 验证两条路径

**Test CRAG-01：本地文档命中** (预期路径)

输入：What is agent memory?

---

**Test CRAG-02：网页搜索回退** (预期路径)

输入：与当前知识库无关的问题，例如一项近期科技新闻。

注意：这两条路径是本阶段（还没有加入 Query Router）的预期。由于 LLM 评分具有不确定性，实际测试时应该通过 Stub 或 Mock 固定评分结果，保证测试结果可重复。

---

## 四、阶段三：实现 Self-RAG 与 Adaptive Router

对应课程第 10–12 课 · 建议 1.5 小时

### Step 12. 实现 Hallucination Grader

参考：

[hallucination_grader.py](https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/chains/hallucination_grader.py)

输入：

- Documents
- Generation

输出：

- True：答案有文档依据。
- False：答案没有文档依据。

建议测试两个场景：

1. 回答内容能被文档支持。
2. 回答包含文档中不存在的信息。

### Step 13. 实现 Answer Grader

参考：

[answer_grader.py](https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/chains/answer_grader.py)

输入：

- Question
- Generation

输出：

- True：回答了问题。
- False：没有回答问题。

例如：

Question：

`What is agent memory?`

Generation：

`Agent memory enables an agent to retain information across interactions.`

预期 Answer Grader 给出 True。

而如果生成文本是关于其他主题的介绍，应该得到 False。

### Step 14. 创建 Reflection 条件边

在 `graph.py` 中定义：

`grade_generation_grounded_in_documents_and_question()`

判断逻辑为：

```python
if hallucination_grade:
    if answer_grade:
        return "useful"
    return "not useful"

return "not supported"
```

对应的 Graph：

```python
workflow.add_conditional_edges(
    "generate",
    grade_generation_grounded_in_documents_and_question,
    {
        "not supported": "generate",
        "useful": END,
        "not useful": "websearch",
    },
)
```

这里有一个需要特别处理的地方。

我检查了当前分支的 `graph.py`，它除了上面的条件边，还包含：

```python
workflow.add_edge(GENERATE, END)
```

对于练习 Demo，我建议在引入 Reflection 后删除这条无条件边，避免 Generate 同时触发条件路由和直接结束路径。

同时，课程代码对重新生成没有设置明确的次数限制，可能出现重复调用。建议在完成原始课程之后增加 `retry_count` 与 `max_retries`。

### Step 15. 添加 Query Router

参考：

[graph/chains/router.py](https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/chains/router.py)

Router 负责在执行检索之前判断应该使用哪个数据源。

当前仓库定义：

```python
class RouteQuery(BaseModel):
    datasource: Literal[
        "vectorstore",
        "websearch"
    ]
```

路由原则：

- Agent、Prompt Engineering、Adversarial Attacks：优先 Vectorstore。
- 其他问题：优先 Web Search。

测试例子：

| 问题 | 预期路由 |
|--------|--------|
| What is agent memory? | vectorstore |
| What is prompt engineering? | vectorstore |
| What happened in a recent technology announcement? | websearch |

此时还需要注意：有了 Router 之后，与知识库完全无关的问题通常会被直接送往 Web Search，不再经过 Retrieve 和 Grade Documents。

因此，**为了验证 Corrective RAG 的回退能力，应该在测试中让 Router 固定返回 `vectorstore`，然后由 Document Grader 触发 Web Search。**

这样才能真正区分两种路径：

- Adaptive Routing：一开始就选择 Web Search。
- Corrective Retrieval：本地检索之后发现不足，再回退 Web Search。

### Step 16. 使用 LangGraph Studio 调试

仓库的 `langgraph.json` 定义了：

```json
{
  "python_version": "3.13",
  "dependencies": ["."],
  "graphs": {
    "agent": "./graph/graph.py:app"
  },
  "env": ".env"
}
```

可以通过以下命令启动：

```powershell
uv run langgraph dev
```

也可以直接运行：

```powershell
uv run main.py
```

当前 `main.py` 已经包含默认问题：

`agent memory?`

建议你主要使用 LangGraph Studio 查看节点调用，LangSmith 记录真实 LLM 调用和评分结果。

---

## 五、阶段四：自动化测试与 Demo 验收

建议 1 小时

这一部分建议发挥你的 SDET 经验：**不仅验证最终答案，还要验证 LangGraph 的实际执行路径。**

### Step 17. 建立三个核心验收场景

| 测试 ID | 场景 | 预期关键路径 |
|--------|--------|--------|
| RAG-001 | 本地知识库命中 | Router → Retrieve → Grade → Generate → END |
| RAG-002 | 本地检索不足 | Retrieve → Grade → Web Search → Generate |
| RAG-003 | 答案未通过 Grounding | Generate → Reflection → Generate |

此外，建议增加一条路由测试：

`RAG-004: Router → Web Search → Generate`

用于覆盖 Adaptive RAG 的直接网页搜索分支。

### Step 18. 记录 LangGraph 实际执行路径

LangGraph 提供 `stream()` 方法，可以获取节点执行信息。

你可以新建 `trace_demo.py`：

```python

from dotenv import load_dotenv

load_dotenv()

from graph.graph import app

question = "What is agent memory?"

config = {"recursion_limit": 20}

for event in app.stream(
    {"question": question},
    config=config,
    stream_mode="updates",
):
    for node, output in event.items():
        print(f"Executed node: {node}")
```

执行：

```powershell
uv run trace_demo.py
```

输出类似：

```text
Executed node: retrieve
Executed node: grade_documents
Executed node: generate
```

需要注意：条件边的评分函数不一定作为独立节点出现在 `updates` 事件中。因此，想完整追踪路由结果，还需要结合 LangSmith Trace 或显式记录路由决策。

### Step 19. 自动化验证 Graph Routing

相比真实调用 LLM 进行测试，更推荐将 Graph 节点与评分器替换为可控的测试替身（Test Doubles）。

原因是：

- LLM 评分具有概率性。
- 网络搜索结果随时间变化。
- 直接依赖真实服务会导致测试不稳定。
- 自动化测试应该能够稳定复现每一种条件分支。

例如，针对 Reflection 逻辑，可以单独测试条件函数。

下面的测试通过 Mock 固定 Grader 的返回值：

```python

from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from graph.graph import (
    grade_generation_grounded_in_documents_and_question,
)

def test_grounded_answer_is_useful():
    state = {
        "question": "What is agent memory?",
        "documents": [
            Document(page_content="Agent memory stores information.")
        ],
        "generation": "Agent memory stores information.",
    }

    with (
        patch("graph.graph.hallucination_grader") as hallucination,
        patch("graph.graph.answer_grader") as answer,
    ):
        hallucination.invoke.return_value = SimpleNamespace(
            binary_score=True
        )
        answer.invoke.return_value = SimpleNamespace(
            binary_score=True
        )

        result = (
            grade_generation_grounded_in_documents_and_question(
                state
            )
        )

        assert result == "useful"
        hallucination.invoke.assert_called_once()
        answer.invoke.assert_called_once()

def test_unsupported_answer_retries():
    state = {
        "question": "What is agent memory?",
        "documents": [
            Document(page_content="Agent memory stores information.")
        ],
        "generation": "An unrelated answer.",
    }

    with (
        patch("graph.graph.hallucination_grader") as hallucination,
        patch("graph.graph.answer_grader") as answer,
    ):
        hallucination.invoke.return_value = SimpleNamespace(
            binary_score=False
        )

        result = (
            grade_generation_grounded_in_documents_and_question(
                state
            )
        )

        assert result == "not supported"
        answer.invoke.assert_not_called()
```

保存到：

`tests/test_reflection.py`

然后执行：

```powershell
uv run pytest tests/test_reflection.py -v
```

以上测试验证的是 **条件函数的路由决策**，不是整个 Graph 的执行路径。完整路径测试还需要编译一个注入固定节点的测试 Graph，并记录节点访问顺序。

### Step 20. 处理三个实际工程问题

建议在交付前完成这三项小改进。

**1\. 限制重新生成次数**

为 `GraphState` 增加：

```python
retry_count: int
```

每次重新生成时增加计数，并在达到上限时退出或返回明确失败状态。

建议 Demo 设置最多 2 次重试。这样可以避免循环调用造成成本增加。

**2\. 为外部搜索增加异常处理**

当 Tavily 超时、配额耗尽或返回空结果时，不应该无限重试。

至少需要明确记录错误，并返回可诊断的状态。

**3\. 避免重复索引**

将 Ingestion 与 Retriever 分离：

- Ingestion：手动执行一次，负责创建 Chroma 数据。
- Retriever：每次运行加载已有 Collection。

这样启动 Graph 时不会重复执行网页下载和 Embedding。

---

## 六、如何利用 12 个 Commit 跟练

仓库 README 已经提供每节课对应的 Commit。建议按照下表检查每节课的实际修改，而不是只看视频。

| 课时 | 核心文件或组件 | GitHub |
|--------|--------|--------|
| 1–2 | 环境和项目结构 | [Lesson 2](https://github.com/emarco177/langgraph-course/commit/3490983) |
| 3 | `ingestion.py` | [Lesson 3](https://github.com/emarco177/langgraph-course/commit/12bd85e) |
| 4 | `state.py` | [Lesson 4](https://github.com/emarco177/langgraph-course/commit/55f26d8) |
| 5 | `retrieve.py` | [Lesson 5](https://github.com/emarco177/langgraph-course/commit/1cb0579) |
| 6 | Document Grader | [Lesson 6](https://github.com/emarco177/langgraph-course/commit/ac83fb0) |
| 7 | Tavily Search | [Lesson 7](https://github.com/emarco177/langgraph-course/commit/d26339b) |
| 8 | Generation Chain | [Lesson 8](https://github.com/emarco177/langgraph-course/commit/5b47047) |
| 9 | Conditional Graph | [Lesson 9](https://github.com/emarco177/langgraph-course/commit/b8e0436) |
| 10 | Self-RAG | [Lesson 10](https://github.com/emarco177/langgraph-course/commit/e3de720) |
| 11 | Query Router | [Lesson 11](https://github.com/emarco177/langgraph-course/commit/da87fe6) |
| 12 | Formatting | [Lesson 12](https://github.com/emarco177/langgraph-course/commit/1b5f496) |

在本地可以通过：

```powershell
git show --stat 12bd85e
git show 12bd85e -- ingestion.py
```

查看该课提交的代码变化。

这尤其适合你当前的学习方式：先独立实现，再对照作者代码检查差异。

## 七、最终 Demo 交付标准

**Definition of Done**

---

验收完成度 /

最终建议保留这些交付文件：

```text
agentic-rag-demo/
├── README.md
├── .env.example
├── ingestion.py
├── graph/
├── tests/
│   ├── test_retrieval.py
│   ├── test_reflection.py
│   └── test_routing.py
└── docs/
    ├── graph.png
    └── test-results.md
```

`test-results.md` 记录三个场景的输入、预期路径、实际路径和结果，以及对应的 LangSmith Trace 链接。

这样，6 小时跟练结束后，你获得的不只是课程示例代码，而是一个具备基本质量验证能力的 Agentic RAG Demo。

**建议现在直接从 Step 1–6 开始**，首先以 Chroma 检索返回相关 Agent Memory 文档作为第一个里程碑。在这一阶段，不必提前实现评分器和完整 Graph；把数据加载、Embedding、持久化与检索跑通，后面的工作流构建会更容易定位问题。

---
Powered by [AI Exporter](https://saveai.net)