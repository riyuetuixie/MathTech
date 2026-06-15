 # Codex 讲解 AI Agent 开发知识 — 基于 MathTutor 项目

 > 这篇文章以 MathTutor（初中数学辅导系统）为贯穿案例，从零讲解 AI Agent 开发的核心概念。读完你会理解 Agent、RAG、LangGraph、知识图谱、记忆系统这些词到底是什么意思，以及怎么在实际项目里用它们。

 ---

 ## 目录

 1. [从一个简单 LLM 调用说起](#1-从一个简单-llm-调用说起)
 2. [Agent 的四要素：推理、记忆、工具、规划](#2-agent-的四要素推理记忆工具规划)
 3. [LangGraph：把 Agent 编排成状态机](#3-langgraph把-agent-编排成状态机)
 4. [RAG 深入：检索增强生成的完整链路](#4-rag-深入检索增强生成的完整链路)
 5. [知识图谱：让 Agent 理解结构化世界](#5-知识图谱让-agent-理解结构化世界)
 6. [Agent 记忆系统设计](#6-agent-记忆系统设计)
 7. [Prompt Engineering 实战技法](#7-prompt-engineering-实战技法)
 8. [如何在项目里组织 Agent 代码](#8-如何在项目里组织-agent-代码)
 9. [MathTutor 项目全景拆解](#9-mathtutor-项目全景拆解)
 10. [从 Demo 到生产系统的差距](#10-从-demo-到生产系统的差距)

 ---

 ## 1. 从一个简单 LLM 调用说起

 先看一段最简单的 LLM 调用：

 ```python
 from langchain_deepseek import ChatDeepSeek
 from langchain_core.messages import HumanMessage

 llm = ChatDeepSeek(api_key="sk-xxx", temperature=0.7)
 response = llm.invoke([HumanMessage(content="解方程：x² - 5x + 6 = 0")])
 print(response.content)  # 直接得到答案
 ```

 这是一次"一问一答"。LLM 收到了一个问题，返回了一个答案，对话结束。这就是 90% 的人对 LLM 的使用方式。

 但真实世界的需求从来不这么简单。想象你要做一个数学辅导系统：

 - 学生发来一道题，你不能直接给答案（要引导）
 - 学生给出错误答案，你需要诊断问题出在哪里
 - 诊断完后，要推荐针对性练习题
 - 学生的薄弱点要记录，下次辅导时参考

 把这个需求翻译成技术语言：

 | 需求 | 技术挑战 |
|------|---------|
| 不能直接给答案 | 需要控制 LLM 的输出策略 |
| 诊断错误原因 | 需要参考知识体系做推理 |
| 推荐针对性题目 | 需要从题库检索相关内容 |
| 记住薄弱点 | 需要持久化状态 |
| 多步骤决策 | 需要编排多个推理步骤 |

 这就是为什么我们需要 Agent——它不是一次 LLM 调用，而是一个**能多步推理、自主决策、调用工具、记忆状态**的系统。

 ---

 ## 2. Agent 的四要素：推理、记忆、工具、规划

 用一个公式表达：

 ```
 Agent = LLM（推理引擎）+ Memory（记忆）+ Tools（工具）+ Planning（规划/编排）
 ```

 缺了任何一个，都不算真正的 Agent。

 ### 2.1 推理引擎（LLM）

 LLM 是大脑。但一个 Agent 里通常不止一个 LLM 实例——不同任务需要不同的"人格"和"温度"。

 在 MathTutor 中，四个 Agent 各自创建独立的 LLM 实例：

 ```python
 # parse_agent.py  — 需要精确，温度 0.1
 llm = ChatDeepSeek(temperature=0.1)

 # solve_agent.py  — 需要灵活引导，温度 0.7
 llm = ChatDeepSeek(temperature=0.7)

 # diagnose_agent.py — 需要准确诊断，温度 0.3
 llm = ChatDeepSeek(temperature=0.3)

 # recommend_agent.py — 需要一定创意，温度 0.5
 llm = ChatDeepSeek(temperature=0.5)
 ```

 为什么要分开？因为一个 LLM 实例对应一个温度参数。如果全部用同一个实例，要么太死板（引导无趣），要么太随意（知识点识别错误）。

 **温度选择的经验法则：**
 - 0.0 ~ 0.2：分类、提取、结构化解构 —— 要确定性
 - 0.3 ~ 0.5：分析、诊断、推荐 —— 要平衡
 - 0.7 ~ 1.0：创意写作、启发式对话 —— 要多样性

 ### 2.2 记忆（Memory）

 Agent 的记忆分三层：

 ```
 ┌──────────────────────────────────────────┐
 │  工作记忆（Working Memory）               │
 │  当前任务的状态，如"正在第3步引导"         │
 │  存活周期：单次任务                        │
 ├──────────────────────────────────────────┤
 │  短期记忆（Short-term Memory）            │
 │  当前对话的上下文，如"刚才学生说不会因式分解" │
 │  存活周期：单次会话                        │
 ├──────────────────────────────────────────┤
 │  长期记忆（Long-term Memory）             │
 │  跨会话的持久数据，如"该生因式分解正确率40%" │
 │  存活周期：永久                            │
 └──────────────────────────────────────────┘
 ```

 MathTutor 的实现：

 - **工作记忆** → `TutorState.current_step`、`hints_given`（LangGraph State 管理）
 - **短期记忆** → `session_history`（最近 200 条消息，存在 Redis/内存中）
 - **长期记忆** → `student:{id}:kp_stats:{知识点}`（正确率统计，Redis 持久化）

 后面第 6 节会详细展开记忆设计。

 ### 2.3 工具（Tools）

 工具是 Agent 的"手"——能调用外部世界的能力。

 MathTutor 中 Agent 使用的工具：

 | 工具 | 对应模块 | Agent 用它做什么 |
|------|---------|-----------------|
| 向量检索 | `rag/vector_store.py` | 根据薄弱知识点从题库找相似题 |
| 知识图谱查询 | `knowledge/graph.py` | 查知识点的前置依赖和关联知识点 |
| 记忆读写 | `memory/redis_store.py` | 记录错题、更新正确率、查历史 |

 这些工具不是 Agent "自动发现"的——需要你在代码里显式调用，然后把结果喂给 LLM：

 ```python
 # recommend_agent.py 中的工具调用模式
 def recommend_questions(weak_points, difficulty, vector_store, llm):
     # 1. 先调用工具（向量检索）
     rag_results = vector_store.search(query=wp, knowledge_points=[wp])

     # 2. 把工具结果和任务一起喂给 LLM
     system_prompt = f"学生薄弱点：{weak_points}\n已从题库检索到：{rag_results}\n请推荐题目..."
     response = llm.invoke([SystemMessage(content=system_prompt), ...])

     # 3. 合并工具结果和 LLM 生成结果
     return {"rag_recommendations": rag_results, "generated": parse(response)}
 ```

 这是一种**手动编排**的工具调用模式。更高级的做法是让 Agent 自己决定什么时候调用哪个工具（Function Calling / Tool Use），LangChain 有内置支持，但 MathTutor 选择了显式控制——因为辅导流程的步骤是固定的，不需要 Agent 自己探索。

 ### 2.4 规划/编排（Planning）

 规划决定了"先做什么，后做什么，什么情况下走哪条路"。

 最简单的编排是硬编码 if-else：

 ```python
 def tutor(question, answer):
     parsed = parse_agent(question)
     hints = solve_agent(parsed)
     if answer:
         result = check(answer)
         if result.correct:
             return recommend_agent()
         else:
             diagnosis = diagnose_agent()
             return recommend_agent(diagnosis)
 ```

 这段代码的问题是：当流程变复杂（比如加了"学生请求跳过某步"、"超时自动提示"），if-else 会失控。这就是为什么需要 LangGraph。

 ---

 ## 3. LangGraph：把 Agent 编排成状态机

 ### 3.1 为什么是状态机

 回顾 MathTutor 的辅导流程：

 ```
 学生发题 → 解析题目 → 第1步引导 → 等学生回答 → 第2步引导 → ...
                                                          ↓
                                          学生说"我做出来了" → 检查答案
                                                              ↓
                                               对 → 推荐拓展题
                                               错 → 诊断 → 推荐巩固题
 ```

 这里有两个关键特征：
 1. **有状态**：需要记住"当前第几步"
 2. **有分支**：答对和答错走不同的路径
 3. **有暂停**：引导一步后要等人类输入

 这些特征天然适合**有限状态机（FSM）**建模。LangGraph 就是用 FSM 来编排 Agent。

 ### 3.2 LangGraph 五要素

 | 要素 | 说明 | 代码 |
|------|------|------|
| **State** | 贯穿所有节点的共享数据 | `class TutorState(TypedDict)` |
| **Node** | 状态机中的一个处理节点 | `graph.add_node("parse", parse_node)` |
| **Edge** | 节点间的固定连线 | `graph.add_edge("parse", "solve")` |
| **Conditional Edge** | 条件分支 | `graph.add_conditional_edges("check", router, {...})` |
| **END** | 特殊节点，表示暂停或终止 | `graph.add_edge("solve", END)` |

 ### 3.3 完整图结构（MathTutor 实际代码）

 ```python
 from langgraph.graph import StateGraph, END
 from typing import TypedDict, List

 class TutorState(TypedDict):
     student_id: str
     question: str
     parsed_info: dict        # parse 节点的产出
     current_step: int
     hints_given: List[str]
     student_answer: str
     answer_check: dict       # check 节点的产出
     diagnosis: dict
     recommendations: dict
     is_correct: bool         # ← 这个布尔值驱动条件路由
     mode: str
     response: str

 def build_tutor_graph():
     graph = StateGraph(TutorState)

     # 定义节点（每个节点是一个 Python 函数）
     graph.add_node("parse", parse_node)       # 解析题目
     graph.add_node("solve", solve_node)       # 分步引导
     graph.add_node("check", check_node)       # 检查答案
     graph.add_node("diagnose", diagnose_node) # 错误诊断
     graph.add_node("recommend", recommend_node) # 推荐题目

     # 定义边（流转方向）
     graph.set_entry_point("parse")
     graph.add_edge("parse", "solve")
     graph.add_edge("solve", END)              # ← 暂停等学生输入！

     # 条件边：答对→推荐，答错→诊断
     graph.add_conditional_edges("check", route_after_check, {
         "diagnose": "diagnose",
         "recommend": "recommend",
     })

     graph.add_edge("diagnose", "recommend")
     graph.add_edge("recommend", END)

     return graph.compile()
 ```

 画成图：

 ```
      ┌─────────┐
      │  parse  │
      └────┬────┘
           │
      ┌────▼────┐     （学生输入后重新进入）
      │  solve  │◄────────────────────────┐
      └────┬────┘                         │
           │ END（暂停等学生回答）           │
           │                              │
      ┌────▼────┐                         │
      │  check  │                         │
      └────┬────┘                         │
           │                              │
      ┌────▼────┐                          │
      │is_correct?│                        │
      └─┬─────┬─┘                          │
        │YES  │NO                          │
        │     │                            │
   ┌────▼──┐ ┌▼────────┐                  │
   │recommend│ │diagnose│                  │
   └───┬────┘ └───┬─────┘                 │
       │          │                       │
       └────┬─────┘                       │
            │                             │
        ┌───▼──┐                          │
        │  END │                          │
        └──────┘                          │
                                          │
   下次 API 调用（/tutor/hint）─────────────┘
 ```

 注意 `solve → END` 这条边：它不代表流程真正结束了，而是一个**暂停点**。用户通过 API 再次调用时，系统从 `check` 开始继续执行。这是 LangGraph 处理"人机交互等待"的经典模式。

 ### 3.4 条件路由的核心：Router 函数

 ```python
 def route_after_check(state: TutorState) -> str:
     """根据 is_correct 决定下一步"""
     if state.get("is_correct", False):
         return "recommend"   # 答对，直接推荐
     return "diagnose"        # 答错，先诊断
 ```

 这个函数极其简单，但极其重要。它体现了 LangGraph 的核心哲学：**用纯函数表达控制流，让图结构本身成为文档**。以后加新分支，只需在 `add_conditional_edges` 的 mapping 字典里加一项。

 ### 3.5 每个 Node 函数的签名规则

 每个节点函数接收 `state`，返回 `dict`（部分状态更新，LangGraph 会自动合并）：

 ```python
 def parse_node(state: TutorState) -> dict:
     # 从 state 读取需要的字段
     question = state["question"]
     student_id = state["student_id"]

     # 执行逻辑
     parsed = parse_question(question)

     # 返回部分状态更新（不需要返回整个 state）
     return {
         "parsed_info": parsed,
         "current_step": 1,
         "response": f"这道题涉及知识点：{parsed['knowledge_points']}",
     }
 ```

 返回值会被**浅合并**到当前 state 中。如果要实现累加（比如往 list 里 append），需要用 `Annotated` + `operator.add`：

 ```python
 class TutorState(TypedDict):
     hints_given: Annotated[List[str], operator.add]  # 返回的列表会自动追加
 ```

 ### 3.6 对比其他编排方案

 | 方案 | 控制流 | 状态管理 | 人机交互 | 适用场景 |
|------|--------|---------|---------|---------|
| **LangChain Chain** | 线性链 | 无（数据流过即消失） | 困难 | 固定流水线 |
| **LangGraph** | 状态机图 | 全局 State | 原生支持暂停 | 复杂多步流程 |
| **AutoGen** | 对话协商 | 对话历史 | 原生支持 | 多角色讨论 |
| **CrewAI** | 任务委派 | 任务状态 | 支持 | 分工合作 |
| **手写 if-else** | 任意 | 全局变量 | 需自己写 | 逻辑简单时 |

 **选择建议：**
 - 流程固定无分支 → Chain 就行
 - 有分支、循环、需暂停 → LangGraph
 - 多角色讨论（如代码审查） → AutoGen
 - 团队分工（如写 PRD + 写代码） → CrewAI

 ---

 ## 4. RAG 深入：检索增强生成的完整链路

 ### 4.1 RAG 解决什么问题

 LLM 有两大局限：
 1. **知识截止日期**：训练数据是某个时间点之前的，之后的信息它不知道
 2. **不知道私有数据**：你公司内部的文档、题库、客户数据，LLM 没见过

 RAG 的思路简单但有效：

 > 在让 LLM 回答问题之前，先从外部知识库中找到相关的资料，把这些资料和问题一起发给 LLM。

 ```
 纯 LLM：  [问题] → [LLM] → [回答（可能幻觉）]
 RAG：    [问题] → [检索相关文档] → [问题 + 文档] → [LLM] → [回答（基于事实）]
 ```

 ### 4.2 RAG 的两阶段：离线索引 + 在线检索

 **阶段一：离线索引（建库）**

 ```
 原始题库（JSON）
      ↓
 文本切分（每道题作为一个文档）
      ↓
 向量嵌入（sentence-transformer 转成 768 维向量）
      ↓
 存入 ChromaDB（持久化到磁盘）
 ```

 ```python
 # vector_store.py 的建库逻辑
 def load_from_json(self, json_path):
     with open(json_path) as f:
         questions = json.load(f)  # 读取 1000+ 道题

     for batch in chunks(questions, 100):
         self.collection.add(
             ids=[q["id"] for q in batch],
             documents=[q["question"] for q in batch],  # 题目文本 → 自动向量化
             metadatas=[{
                 "knowledge_points": json.dumps(q["knowledge_points"]),
                 "difficulty": q["difficulty"],
                 "question_type": q["question_type"],
             } for q in batch]
         )
 ```

 ChromaDB 内置了 DefaultEmbeddingFunction，调用 `add()` 时自动把文档文本转成向量。

 **阶段二：在线检索（查询）**

 ```
 用户查询："一元二次方程因式分解"
      ↓
 向量化查询文本 → [0.12, -0.34, 0.56, ...]
      ↓
 在 ChromaDB 中搜索 Top-K 相似向量
      ↓
 返回最相似的 5 道题
 ```

 ```python
 def search(self, query, knowledge_points=None, difficulty=None, n_results=5):
     # 构建元数据过滤条件
     where_filter = {}
     if knowledge_points:
         where_filter = {"knowledge_points": {"$contains": "因式分解"}}
     if difficulty:
         where_filter["difficulty"] = 3

     # 向量检索 + 元数据过滤
     results = self.collection.query(
         query_texts=[query],
         n_results=n_results,
         where=where_filter,
     )
     return format_results(results)
 ```

 ### 4.3 向量嵌入是怎么工作的

 核心思想：**语义相似的文本，向量也相近**。

 ```
 "一元二次方程求解"  → [0.12, -0.34, 0.56, -0.21,  0.88, ..., 0.41]  (768维)
 "二次方程的根"      → [0.11, -0.33, 0.55, -0.22,  0.87, ..., 0.40]  ← 余弦相似度 0.97
 "三角形全等判定"    → [0.87,  0.21, 0.05,  0.63, -0.12, ..., 0.72]  ← 余弦相似度 0.12
 ```

 相似度公式：
 ```
 cos_sim(A, B) = (A·B) / (||A|| × ||B||)
 ```
 值域 [-1, 1]，越接近 1 表示语义越接近。

 ### 4.4 双路推荐：RAG + LLM 生成

 MathTutor 在推题时同时用了两条路：

 ```python
 def recommend_questions(weak_points, difficulty, vector_store, llm):
     # 路径1：RAG — 从已有题库检索
     rag_results = []
     for wp in weak_points:
         results = vector_store.search(query=wp, knowledge_points=[wp], n_results=2)
         rag_results.extend(results)

     # 路径2：LLM — 现场生成针对性题目
     prompt = f"学生薄弱点：{weak_points}，难度：{difficulty}，请生成2道针对性练习题"
     llm_response = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
     generated = parse_json(llm_response.content)

     return {
         "rag_recommendations": deduplicate(rag_results)[:3],
         "generated_recommendations": generated,
     }
 ```

 | 路径 | 优点 | 缺点 |
|------|------|------|
| RAG 检索 | 题目质量有保证（人工审核过） | 可能不够精准匹配薄弱点 |
| LLM 生成 | 完全定制，精准针对 | 可能不够严谨（幻觉） |
| **两者结合** | 互补 | 实现略复杂 |

 ### 4.5 常见向量库对比

 | 向量库 | 定位 | 持久化 | 规模 | 适用 |
|--------|------|--------|------|------|
| **ChromaDB** | 轻量级原型 | 支持 | 中小（万级） | 快速验证、Demo |
| **FAISS** | 高性能引擎 | 不支持（纯内存） | 大（千万级） | 追求速度 |
| **Milvus** | 分布式生产 | 支持 | 超大（十亿级） | 生产大规模 |
| **Pinecone** | 云托管 SaaS | 支持 | 任意 | 不想运维 |
| **Qdrant** | 高性能，Rust 实现 | 支持 | 中大 | 性能和易用的平衡 |

 ### 4.6 RAG 的进阶话题

 基础 RAG 经常"检索不准"。常见改进手段：

 1. **混合检索（Hybrid Search）**：向量检索 + BM25 关键词检索，加权合并结果
 2. **重排序（Re-ranking）**：先用向量检索召回 20 条，再用 Cross-Encoder 精排到 5 条
 3. **语义分块（Semantic Chunking）**：按段落语义切分，而不是固定 500 字一刀切
 4. **查询改写（Query Rewriting）**：用 LLM 把用户口语改写为更适合检索的查询
 5. **元数据预过滤**：像本项目的知识点/难度过滤，先缩小范围再检索

 ---

 ## 5. 知识图谱：让 Agent 理解结构化世界

 ### 5.1 LLM 的盲区：它不知道"A 依赖 B"

 问 LLM："学生做不出因式分解，该复习什么？"

 LLM 可能回答："复习因式分解的相关概念"——这没错，但不够好。

 知识图谱知道：
 ```
 因式分解 ← 依赖 ← 整式加减 ← 依赖 ← 整式 ← 依赖 ← 有理数运算
 ```

 如果学生有理数运算就没学扎实，做不出因式分解的根因可能在那。知识图谱让 Agent 能**追溯依赖链**。

 ### 5.2 知识图谱的数据结构

 本质就是一个**有向图**：

 ```python
 class KnowledgeGraph:
     def __init__(self):
         self.nodes = {}       # {知识点名: {category, grade, difficulty, description}}
         self.edges = {}       # {知识点: [前置知识点1, 前置知识点2]}  ← 正向依赖
         self.reverse_edges = {} # {知识点: [后续知识点1, 后续知识点2]} ← 反向引用
 ```

 比如：
 ```python
 self.edges["因式分解"] = ["整式加减"]   # 学因式分解，必须先会整式加减
 self.edges["一元二次方程"] = ["因式分解", "一元一次方程"]  # 有两个前置

 self.reverse_edges["整式加减"] = ["因式分解", "分式"]  # 整式加减是哪些知识点的前置
 ```

 ### 5.3 核心查询方法

 ```python
 # 直接依赖：学 A 必须先会什么？
 graph.get_prerequisites("因式分解")
 # → ["整式加减"]

 # 递归依赖：追溯到最基础的根
 graph.get_all_prerequisites("因式分解")
 # → {"整式加减", "整式", "有理数运算", "有理数"}

 # 反向依赖：会了 A 之后可以学什么？
 graph.get_dependents("整式加减")
 # → ["因式分解", "分式"]

 # 相关知识点：前置 + 后续 + 同级（推题时扩展检索范围）
 graph.get_related_points("因式分解")
 # → ["整式加减", "分式", "一元二次方程", ...]
 ```

 ### 5.4 在 Agent 中使用知识图谱

 MathTutor 采用的是**图谱辅助 LLM 推理**模式：

 ```
 知识图谱提供结构化依赖 → 注入 Prompt → LLM 基于依赖关系做诊断
 ```

 具体代码：

 ```python
 def _get_knowledge_deps(knowledge_points):
     """把依赖关系转为文本，注入到诊断 Prompt 中"""
     lines = []
     for kp in knowledge_points:
         prereqs = knowledge_graph.get_prerequisites(kp)
         if prereqs:
             lines.append(f"- {kp} 依赖：{', '.join(prereqs)}")
     return "\n".join(lines)

 # 然后格式化到 Prompt：
 system_prompt = DIAGNOSE_SYSTEM_PROMPT.format(knowledge_deps=knowledge_deps)
 ```

 这样 LLM 在诊断时能看到："因式分解 依赖：整式加减"，从而可能判断出学生的根因是整式加减没掌握。

 ### 5.5 图谱与 Prompt 的协作流程

 ```
 学生答错"因式分解"题
     ↓
 Diagnose Agent 先从知识图谱查依赖：
     因式分解 ← 整式加减 ← 整式 ← 有理数运算
     ↓
 把依赖链注入 Prompt：
     "该题涉及因式分解，其前置依赖包括：整式加减、整式、有理数运算"
     ↓
 LLM 基于完整依赖链进行诊断：
     "分析学生错误，发现其有理数运算基础不牢，建议先复习整式加减"
 ```

 这个流程的核心思想：**不要让 LLM 猜结构化知识，而是把结构化知识喂给 LLM**。

 ### 5.6 知识图谱的高级方案

 MathTutor 用的是硬编码的内存图（30+ 节点），适合教学场景。更复杂的场景有：

 | 方案 | 特点 | 适用场景 |
|------|------|---------|
| **GraphRAG** | LLM 自动从文档抽取实体和关系，构建图谱 | 大量非结构化文档 |
| **Neo4j + LLM** | 图数据库 + Cypher 查询 + LLM 生成查询 | 大规模动态图谱 |
| **LightRAG** | 轻量 GraphRAG，支持增量更新 | 中等规模，需更新 |

 ---

 ## 6. Agent 记忆系统设计

 ### 6.1 记忆设计的核心矛盾

 两个互相冲突的需求：

 1. **要记住尽量多**：学生三个月前的错题模式也有价值
 2. **上下文窗口有限**：DeepSeek 的上下文是 64K token，GPT-4o 是 128K，但不是无限的

 解决思路：**分级记忆 + 按需加载 + 衰减机制**。

 ### 6.2 三级记忆架构（MathTutor 实现）

 ```
 ┌──────────────────────────────────────────────────────┐
 │ 第一级：工作记忆 — LangGraph State                    │
 │ 内容：current_step, hints_given, parsed_info         │
 │ 生命周期：一次图执行                                   │
 │ 容量：约 10 个字段                                    │
 │ 用途：控制当前流程走向                                 │
 ├──────────────────────────────────────────────────────┤
 │ 第二级：短期记忆 — session_history                    │
 │ 内容：本会话中所有师生对话                              │
 │ 生命周期：一次辅导会话                                 │
 │ 容量：最近 200 条消息                                 │
 │ 用途：Solve Agent 理解对话上下文                       │
 ├──────────────────────────────────────────────────────┤
 │ 第三级：长期记忆 — Redis                               │
 │ 内容：学生档案、错题列表、知识点正确率                  │
 │ 生命周期：永久                                        │
 │ 容量：不限（但错题只保留最近 100 条）                   │
 │ 用途：生成学习报告、识别薄弱点                          │
 └──────────────────────────────────────────────────────┘
 ```

 ### 6.3 Redis 存储设计

 ```python
 # Key 设计
 student:{id}:profile       → JSON {"total_questions": 42, "correct_count": 30, ...}
 student:{id}:errors        → List（LPUSH，最近 100 条错题）
 student:{id}:kp_stats:{kp} → JSON {"total": 10, "correct": 4}  # 每个知识点一个 key
 student:{id}:sessions      → List（LPUSH，最近 200 条消息）
 ```

 为什么用 Redis 而不是 MySQL？
 - 数据结构匹配：List 天然适合消息队列，String 天然适合 JSON
 - 性能：内存级读写，辅导场景需实时响应
 - TTL 支持：可以为临时会话设过期时间
 - LTRIM：天然支持"只保留最近 N 条"

 ### 6.4 优雅降级：没有 Redis 也能跑

 ```python
 class MemoryStore:
     def _init_client(self):
         try:
             import redis
             self._client = redis.Redis(...)
             self._client.ping()
             self._use_redis = True
         except Exception:
             self._client = InMemoryStore()  # 降级到内存 dict
             self._use_redis = False
 ```

 `InMemoryStore` 实现了和 Redis 一样的接口（get/set/lpush/lrange/ltrim），只是数据在内存中，重启丢失。这让系统在开发环境、测试环境、Redis 挂掉时都能正常运行。

 ### 6.5 薄弱知识点识别

 ```python
 def get_weak_points(self, student_id, threshold=0.5):
     stats = self.get_knowledge_stats(student_id)
     weak = []
     for kp, data in stats.items():
         if data["total"] >= 2:  # 至少做过 2 题才有统计意义
             accuracy = data["correct"] / data["total"]
             if accuracy < threshold:
                 weak.append(kp)
     return weak
 ```

 两个设计要点：
 - `threshold=0.5`：正确率低于 50% 算薄弱
 - `data["total"] >= 2`：防止小样本偏差（只做 1 道题、碰巧错了，不代表薄弱）

 ### 6.6 记忆更新时机

 在 LangGraph 图执行的节点中更新：

 ```python
 def check_node(state):
     # ... 检查答案 ...

     # 更新做题数
     memory_store.update_profile(student_id, {"total_questions": profile["total_questions"] + 1})

     # 更新知识点统计
     for kp in knowledge_points:
         memory_store.update_knowledge_stats(student_id, kp, is_correct)

     # 如果错了，记录错题
     if not is_correct:
         memory_store.add_error(student_id, {...})
 ```

 ---

 ## 7. Prompt Engineering 实战技法

 ### 7.1 三种 Prompt 模式

 **模式一：System Prompt 模板化**

 ```python
 SOLVE_SYSTEM_PROMPT = """你是一位经验丰富的初中数学老师...

 当前题目：{question}
 涉及知识点：{knowledge_points}
 当前引导步骤：{current_step}/5
 已给出的提示：{hints_given}

 请给出下一步的引导..."""

 # 使用时注入变量
 prompt = SOLVE_SYSTEM_PROMPT.format(
     question=state["question"],
     knowledge_points=", ".join(parsed["knowledge_points"]),
     current_step=state["current_step"],
     hints_given=format_hints(state["hints_given"]),
 )
 ```

 System Prompt 定义"角色 + 规则"，变量注入提供"当前上下文"。两者分离，便于维护。

 **模式二：要求 JSON 输出**

 ```python
 PARSE_PROMPT = """请以 JSON 格式输出：
 {{
     "knowledge_points": ["知识点1", "知识点2"],
     "question_type": "计算题",
     "difficulty": 3
 }}
 只输出 JSON，不要输出其他内容。"""
 ```

 注意双花括号 `{{}}`：Python 的 `format()` 方法中，`{` 需要转义为 `{{`，否则会报 KeyError。

 **模式三：知识注入**

 ```python
 # 从知识图谱获取依赖关系
 deps = get_knowledge_deps(knowledge_points)
 # deps = "因式分解 依赖：整式加减\n一元二次方程 依赖：因式分解、一元一次方程"

 # 注入到 Prompt
 prompt = DIAGNOSE_PROMPT.format(knowledge_deps=deps)
 ```

 不是让 LLM 猜，而是**把结构化知识直接喂给它**。

 ### 7.2 JSON 解析的鲁棒处理

 LLM 有时候不听话，返回的内容可能被包裹在 Markdown 代码块中：

 ```
 ```json
 {"knowledge_points": ["因式分解"], "difficulty": 3}
 ```
 ```

 或者：
 ```
 好的，这是解析结果：
 {"knowledge_points": ["因式分解"], "difficulty": 3}
 ```

 所以需要防御性解析：

 ```python
 content = response.content
 if "```json" in content:
     content = content.split("```json")[1].split("```")[0]
 elif "```" in content:
     content = content.split("```")[1].split("```")[0]

 try:
     result = json.loads(content.strip())
 except (json.JSONDecodeError, KeyError):
     # fallback：返回安全的默认值
     result = {"knowledge_points": [], "question_type": "未知", "difficulty": 3}
 ```

 ### 7.3 温度选择的经验

 | 温度 | 输出特征 | 适合任务 |
|------|---------|---------|
| 0.0 ~ 0.2 | 确定性高，几乎每次都一样 | 分类、提取、格式转换 |
| 0.3 ~ 0.5 | 有一定灵活性但仍可控 | 分析、诊断、推荐 |
| 0.7 ~ 1.0 | 高度随机，每次可能不同 | 创意写作、头脑风暴 |

 MathTutor 的实践：
 - Parse（识别知识点）：0.1 → 要精确
 - Solve（引导学生）：0.7 → 启发式对话需要多样性
 - Diagnose（诊断错误）：0.3 → 要准确但需要推理
 - Recommend（生成题目）：0.5 → 要新颖但不能跑偏

 ---

 ## 8. 如何在项目里组织 Agent 代码

 ### 8.1 目录结构

 MathTutor 的组织方式值得参考：

 ```
 backend/app/
 ├── agents/              # Agent 定义和编排
 │   ├── graph.py         # LangGraph 状态机编排
 │   ├── parse_agent.py   # 题目解析 Agent
 │   ├── solve_agent.py   # 解题引导 Agent
 │   ├── diagnose_agent.py # 错误诊断 Agent
 │   └── recommend_agent.py # 推题 Agent
 ├── knowledge/
 │   └── graph.py         # 知识图谱（纯数据+查询，不依赖 LLM）
 ├── memory/
 │   └── redis_store.py   # 记忆存储（Redis + 降级）
 ├── rag/
 │   └── vector_store.py  # 向量检索（ChromaDB）
 ├── api/
 │   └── routes.py        # FastAPI 路由（薄层，只做参数校验和调用 Agent）
 ├── core/
 │   └── config.py        # 全局配置
 └── main.py              # FastAPI 入口
 ```

 分层原则：
 - `agents/` — 业务逻辑，依赖 LLM
 - `knowledge/`、`memory/`、`rag/` — 基础设施，不依赖 LLM
 - `api/` — 接口层，薄薄一层，只做参数校验和调度

 ### 8.2 每个 Agent 文件的标准结构

 ```python
 # 1. imports
 from langchain_core.messages import SystemMessage, HumanMessage
 from langchain_deepseek import ChatDeepSeek

 # 2. System Prompt（字符串常量）
 SYSTEM_PROMPT = """..."""

 # 3. 工厂函数：创建 LLM 实例
 def create_xxx_agent():
     return ChatDeepSeek(temperature=0.3, ...)

 # 4. 核心函数：接收参数，调用 LLM，返回结构化结果
 def do_something(input, llm=None) -> dict:
     if llm is None:
         llm = create_xxx_agent()
     # ... prompt 构建 + LLM 调用 + JSON 解析 ...
     return result
 ```

 这个结构的好处：
 - `create_xxx_agent()` 把创建和业务逻辑分开，方便测试时注入 mock LLM
 - `llm=None` 参数支持可选注入
 - 每个 Agent 一个文件，单一职责

 ### 8.3 API 路由层：薄调度

 ```python
 @router.post("/tutor/answer")
 async def submit_answer(request: AnswerRequest):
     # 1. 创建 Agent
     llm = create_solve_agent()

     # 2. 调用核心逻辑
     result = check_answer(question=request.question, answer=request.student_answer, llm=llm)

     # 3. 根据结果调用后续 Agent
     if result["is_correct"]:
         rec = recommend_questions(...)
     else:
         diag = diagnose_error(...)
         rec = recommend_questions(...)

     # 4. 返回
     return AnswerResponse(is_correct=result["is_correct"], ...)
 ```

 API 层只做三件事：**接收参数 → 调度 Agent → 返回结果**。不写业务逻辑。

 ---

 ## 9. MathTutor 项目全景拆解

 ### 9.1 系统架构图

 ```
                    前端 (HTML + JS)
                         │
                    FastAPI (REST)
                         │
              ┌──────────┼──────────┐
              │                     │
         /api/tutor/ask      /api/student/report
              │                     │
         LangGraph 图             Memory Store
              │                     │
    ┌────┬────┼────┬────┐         Redis
    │    │    │    │    │      (或内存降级)
  Parse Solve Check Diag Rec
    │    │    │    │    │
    │    │    │    │    ├──→ RAG (ChromaDB) ──→ 题库
    │    │    │    ├───────→ 知识图谱
    │    │    ├────────────→ 知识图谱
    │    ├─────────────────→ 知识图谱
    ├──────────────────────→ 知识图谱
    │
    └──→ DeepSeek API (LLM)
 ```

 ### 9.2 数据流（一次完整辅导）

 ```
 1. 学生 POST /api/tutor/ask {"question": "解方程 x²-5x+6=0"}
      ↓
 2. LangGraph 图执行 parse → solve
      - parse: LLM 识别知识点=["一元二次方程","因式分解"]，题型="计算题"，难度=3
      - solve: LLM 给出第一步引导："你能先把方程写成(x-a)(x-b)=0的形式吗？"
      - 返回 response + parsed_info + session_id
      ↓
 3. 学生 POST /api/tutor/hint {"student_input": "应该是(x-2)(x-3)=0？"}
      ↓
 4. API 重新调用 solve_agent.guide_student()
      - 带着对话历史，给出第二步引导
      - 返回新的 hint
      ↓
 ...（重复 3-4 若干次）...
      ↓
 5. 学生 POST /api/tutor/answer {"student_answer": "x=2或x=3"}
      ↓
 6. API 调用 check_answer()
      - LLM 判断：正确 √
      - 更新 Redis：total_questions += 1, correct_count += 1
      - 更新 kp_stats：一元二次方程 correct++，因式分解 correct++
      ↓
 7. API 调用 recommend_questions()
      - RAG 检索相关题目 + LLM 生成新题
      - 返回推荐列表
 ```

 ### 9.3 各模块职责总结

 | 模块 | 文件 | 一句话职责 |
|------|------|-----------|
| **配置** | `core/config.py` | 从 .env 读所有配置，提供全局 settings 对象 |
| **LLM 抽象** | LangChain DeepSeek | 统一的 LLM 调用接口，切换模型只改配置 |
| **状态机** | `agents/graph.py` | 定义 TutorState + 5个节点 + 条件路由 |
| **Parse** | `agents/parse_agent.py` | 输入题目文本 → 输出结构化知识点/题型/难度 |
| **Solve** | `agents/solve_agent.py` | 苏格拉底式分步引导 + 答案检查 |
| **Diagnose** | `agents/diagnose_agent.py` | 分析错误答案 → 输出错误类型+薄弱点+建议 |
| **Recommend** | `agents/recommend_agent.py` | RAG检索 + LLM生成 → 输出推荐题目 |
| **知识图谱** | `knowledge/graph.py` | 30+节点 + 依赖关系 + 查询接口 |
| **向量库** | `rag/vector_store.py` | ChromaDB 包装，题目向量化存储和检索 |
| **记忆** | `memory/redis_store.py` | Redis 优先，降级内存，学生档案+错题+统计 |
| **API** | `api/routes.py` | 5个 REST 端点，薄调度层 |
| **入口** | `main.py` | FastAPI 生命周期管理，启动时初始化各模块 |

 ---

 ## 10. 从 Demo 到生产系统的差距

 MathTutor 是一个完整的 Agent 系统 Demo，但如果要推向生产，还需要考虑：

 ### 10.1 流式输出（Streaming）

 当前每个 Agent 返回完整文本后才展示。真实产品应该支持 SSE（Server-Sent Events）逐 token 输出，提升体验。

 LangChain 原生支持 streaming：
 ```python
 for chunk in llm.stream([HumanMessage(content="...")]):
     yield chunk.content  # 逐 token 发给前端
 ```

 ### 10.2 可观测性

 生产系统需要知道每个 Agent 调用的：
 - 延迟（p50/p99）
 - Token 消耗（成本控制）
 - 错误率
 - Prompt 和 Response 的完整记录（方便调试 bad case）

 可以用 LangSmith（LangChain 官方）或自己接 OpenTelemetry。

 ### 10.3 安全与内容审核

 学生可能输入非数学内容，需要一层内容过滤。可以加一个"安全 Agent"作为第一道关卡，或者用 DeepSeek 的内容审核 API。

 ### 10.4 题库管理

 当前题库是静态 JSON。生产系统需要：
 - 题库管理后台（增删改查）
 - 题目自动入库（新题自动向量化写入 ChromaDB）
 - 题目质量评估（正确率、难度校准）

 ### 10.5 并发与扩展

 当前内存存储（InMemoryStore）在单进程中工作。多进程部署需要全部走 Redis。LangGraph 的 `checkpointer` 可以接入 Redis/PostgreSQL 做状态持久化，支持跨进程共享。

 ### 10.6 A/B 测试

 不同温度的引导效果、不同 Prompt 的教学效果，需要 A/B 测试来验证。可以在 `create_xxx_agent()` 工厂函数中加入实验分流逻辑。

 ---

 ## 附录：关键词速查

 | 术语 | 一句话解释 |
|------|-----------|
| **LLM** | 大语言模型，如 GPT-4o、DeepSeek |
| **Agent** | LLM + 记忆 + 工具 + 规划的智能体系统 |
| **LangChain** | LLM 调用抽象框架，提供统一的模型接口 |
| **LangGraph** | 基于状态机的多 Agent 编排框架 |
| **RAG** | 检索增强生成：先从知识库检索相关内容，再让 LLM 基于检索结果回答 |
| **ChromaDB** | 轻量级向量数据库，用于存储和检索文本的向量嵌入 |
| **Embedding** | 把文本转成高维向量的过程，语义相近的文本向量距离近 |
| **知识图谱** | 用图结构组织知识，节点是概念，边是关系 |
| **System Prompt** | 发给 LLM 的系统指令，定义角色和规则 |
| **Temperature** | 控制 LLM 输出随机性的参数，0=确定，1=高度随机 |
| **Token** | LLM 处理文本的最小单位，中英文不同 |
| **StateGraph** | LangGraph 中的核心类，用节点+边+条件路由定义状态机 |
| **Conditional Edge** | 根据 state 的某个字段决定下一步走向的边 |
| **优雅降级** | 依赖不可用时自动切换到备用方案，不影响核心功能 |

 ---

 > 这篇文章以 MathTutor 项目为案例，讲解了 AI Agent 开发的核心概念。项目的完整代码在 `backend/app/` 下，配合阅读效果更好。
 >
 > 如果你在开发自己的 Agent 系统，记住四个字：**分层、解耦**。把 LLM 调用、工具、记忆、编排分开，每个模块独立可测试，系统才能从 Demo 成长为产品。
