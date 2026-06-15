 # AI Agent 开发知识点 — 结合 MathTutor 项目

 ---

 ## 一、什么是 AI Agent

 ### 1.1 概念

 AI Agent = **LLM + 记忆 + 工具 + 规划**

 传统 LLM 调用是"一问一答"，Agent 让 LLM 变成能**自主决策、调用工具、多步推理**的智能体。

 | 能力 | 普通 LLM | Agent |
 |------|---------|-------|
 | 对话 | 单轮问答 | 多轮交互 |
 | 记忆 | 无状态 | 有状态，记住上下文 |
 | 工具 | 不能调用外部资源 | 可调用 API、数据库、搜索引擎等 |
 | 规划 | 一步到位 | 分步规划，动态调整 |

 ### 1.2 本项目中的体现

 MathTutor 不是一次 LLM 调用搞定，而是 4 个 Agent 各司其职，按状态机流转：

 ```
 学生提问 → Parse Agent（解析题目）
          → Solve Agent（分步引导）
          → Check Agent（检查答案）
          → Diagnose Agent（诊断错误）  ← 答错才走
          → Recommend Agent（推荐练习）
 ```

 每个 Agent 都有**独立的 Prompt + 温度参数 + 职责边界**，这就是多 Agent 架构的核心思想：**单一职责，协作编排**。

 ---

 ## 二、LangGraph — 多 Agent 编排框架

 ### 2.1 为什么需要编排框架

 多个 Agent 之间的调用不是简单的链式（A→B→C），而是有**条件分支**：
 - 答对 → 直接推荐
 - 答错 → 先诊断再推荐

 用 if-else 硬编码会越来越乱，LangGraph 用**状态机**优雅地解决这个问题。

 ### 2.2 核心概念

 | 概念 | 说明 | 本项目对应 |
 |------|------|-----------|
 | **State** | 全局状态，在节点间传递 | `TutorState`（学生ID、题目、解析结果、当前步骤等） |
 | **Node** | 状态机中的节点，每个节点是一个处理函数 | `parse_node`、`solve_node`、`check_node`、`diagnose_node`、`recommend_node` |
 | **Edge** | 节点之间的连线，定义流转方向 | `parse → solve`、`diagnose → recommend` |
 | **Conditional Edge** | 条件边，根据状态决定走哪条路 | `check` 后：答对走 `recommend`，答错走 `diagnose` |
 | **END** | 终止节点 | `solve` 后暂停等学生输入、`recommend` 后结束 |

 ### 2.3 本项目的图结构

 ```python
 # backend/app/agents/graph.py

 class TutorState(TypedDict):
     student_id: str
     question: str              # 原始题目
     parsed_info: dict          # 解析结果
     current_step: int          # 当前引导步骤
     hints_given: List[str]     # 已给出的提示
     student_answer: str        # 学生答案
     answer_check: dict         # 答案检查结果
     diagnosis: dict            # 诊断结果
     recommendations: dict      # 推荐题目
     is_correct: bool           # 是否正确
     session_history: List[dict]# 会话历史
     mode: str                  # 当前模式
     response: str              # 当前响应文本
 ```

 ```python
 def build_tutor_graph() -> StateGraph:
     graph = StateGraph(TutorState)

     # 添加节点
     graph.add_node("parse", parse_node)
     graph.add_node("solve", solve_node)
     graph.add_node("check", check_node)
     graph.add_node("diagnose", diagnose_node)
     graph.add_node("recommend", recommend_node)

     # 设置入口
     graph.set_entry_point("parse")

     # 固定边
     graph.add_edge("parse", "solve")
     graph.add_edge("solve", END)        # solve 后暂停，等学生输入

     # 条件边：答对→推荐，答错→诊断
     graph.add_conditional_edges("check", route_after_check, {
         "diagnose": "diagnose",
         "recommend": "recommend",
     })

     graph.add_edge("diagnose", "recommend")
     graph.add_edge("recommend", END)

     return graph.compile()
 ```

 ### 2.4 关键设计模式

 **模式一：暂停等待外部输入**

 `solve` 节点执行完后走到 `END`，不是真的结束，而是**暂停等学生输入**。下次调用时带着新的 `student_answer` 重新进入图，从 `check` 节点继续。

 **模式二：条件路由**

 ```python
 def route_after_check(state: TutorState) -> str:
     if state.get("is_correct", False):
         return "recommend"
     return "diagnose"
 ```

 根据 `is_correct` 字段决定走哪条路，这就是**条件边**的威力——不用写 if-else 嵌套，图结构本身就是控制流。

 ### 2.5 对比其他编排方案

 | 方案 | 特点 | 适用场景 |
 |------|------|---------|
 | **LangChain Chain** | 线性链式调用，简单但不够灵活 | 固定流程，无分支 |
 | **LangGraph** | 状态机，支持条件路由、循环、暂停 | 复杂多步流程，有分支 |
 | **AutoGen** | 多 Agent 对话式协作 | 多角色讨论、辩论 |
 | **CrewAI** | 角色化 Agent，任务驱动 | 团队协作式任务 |

 本项目选 LangGraph 的原因：辅导流程是**有状态、有分支**的，需要根据学生回答动态路由，LangGraph 最合适。

 ---

 ## 三、RAG（检索增强生成）

 ### 3.1 为什么需要 RAG

 LLM 的知识有**截止日期**，且不知道你的私有数据。RAG 的思路是：

 > 先从外部知识库**检索**相关内容，再把检索结果作为上下文**喂给 LLM**，让 LLM 基于真实数据生成回答。

 ```
 用户提问 → 向量检索相关文档 → 拼接 [问题 + 检索结果] → LLM 生成回答
 ```

 ### 3.2 RAG 的核心流程

 ```
 ┌─────────────┐     ┌──────────────┐     ┌─────────────┐
 │  文档切分    │ ──→ │  向量嵌入     │ ──→ │  存入向量库   │
 │  Chunking   │     │  Embedding   │     │  Vector DB  │
 └─────────────┘     └──────────────┘     └─────────────┘

 ┌─────────────┐     ┌──────────────┐     ┌─────────────┐
 │  用户查询    │ ──→ │  查询向量化   │ ──→ │  相似度检索   │
 │  Query      │     │  Embedding   │     │  Top-K      │
 └─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
                     ┌──────────────┐     ┌─────────────┐
                     │  LLM 生成    │ ←── │  拼接上下文   │
                     │  Generation  │     │  Context    │
                     └──────────────┘     └─────────────┘
 ```

 ### 3.3 本项目中的 RAG 实现

 **场景**：推题 Agent 需要从题库中找到与学生薄弱知识点相关的题目。

 **向量库**：ChromaDB（轻量级，适合中小规模，支持持久化）

 ```python
 # backend/app/rag/vector_store.py

 class QuestionVectorStore:
     def search(self, query, knowledge_points=None, difficulty=None, n_results=5):
         # 1. 构建过滤条件（知识点 + 难度）
         where_filter = {}
         if knowledge_points:
             for kp in knowledge_points:
                 conditions.append({"knowledge_points": {"$contains": kp}})
         if difficulty:
             conditions.append({"difficulty": difficulty})

         # 2. 向量相似度检索
         results = self.collection.query(
             query_texts=[query],
             n_results=n_results,
             where=where_filter,  # 元数据过滤
         )

         # 3. 返回格式化结果
         return formatted
 ```

 **双路推荐策略**（本项目亮点）：

 ```python
 # backend/app/agents/recommend_agent.py

 def recommend_questions(weak_points, difficulty, vector_store, llm):
     # 路径1：RAG 检索 — 从题库中找真实存在的题目
     rag_results = vector_store.search(query=weak_point, knowledge_points=[wp])

     # 路径2：LLM 生成 — 根据薄弱点定制原创题目
     response = llm.invoke([SystemMessage(...), HumanMessage(...)])
     generated = parse_json(response)

     # 合并去重返回
     return {
         "rag_recommendations": unique_rag[:3],
         "generated_recommendations": generated,
     }
 ```

 为什么用双路？RAG 检索的题目是**题库中已有的**，质量有保证但可能不够针对性；LLM 生成的题目**完全定制**，但可能不够严谨。两者互补。

 ### 3.4 向量嵌入（Embedding）原理

 文本 → 高维向量（如 768 维），语义相近的文本在向量空间中距离近。

 ```
 "一元二次方程"  →  [0.12, -0.34, 0.56, ...]
 "二次方程求解"  →  [0.11, -0.33, 0.55, ...]  ← 距离很近
 "三角形全等"    →  [0.87, 0.21, -0.45, ...]   ← 距离很远
 ```

 相似度计算常用**余弦相似度**：

 ```
 cos(A, B) = (A · B) / (|A| × |B|)
 ```

 值域 [-1, 1]，越接近 1 越相似。

 ### 3.5 常见向量库对比

 | 向量库 | 特点 | 适用场景 |
 |--------|------|---------|
 | **ChromaDB** | 轻量，内置嵌入函数，支持持久化 | 原型开发、中小规模 |
 | **FAISS** | Meta 开源，纯内存，速度极快 | 大规模高性能检索 |
 | **Milvus** | 分布式，支持十亿级向量 | 生产环境大规模部署 |
 | **Pinecone** | 全托管云服务，免运维 | 不想自己运维的场景 |
 | **Weaviate** | 支持混合搜索（向量+关键词） | 需要多模态检索 |

 ---

 ## 四、知识图谱

 ### 4.1 为什么 Agent 需要知识图谱

 LLM 对知识点之间的**结构化关系**理解不够精确。比如"因式分解做错"，LLM 可能只说"复习因式分解"，但知识图谱知道：

 ```
 因式分解 ← 依赖 ← 整式加减 ← 依赖 ← 整式 ← 依赖 ← 有理数运算
 ```

 根因可能是**整式加减**没掌握，而不只是因式分解本身。

 ### 4.2 本项目的知识图谱实现

 用 Python 字典 + 邻接表实现内存图（30+ 节点）：

 ```python
 # backend/app/knowledge/graph.py

 class KnowledgeGraph:
     def __init__(self):
         self.nodes = {}              # 知识点节点 {名称: {category, grade, difficulty, description}}
         self.edges = defaultdict(list)       # 正向依赖：知识点 → 前置知识点
         self.reverse_edges = defaultdict(list) # 反向依赖：知识点 → 后续知识点
 ```

 **核心能力**：

 | 方法 | 作用 | 使用场景 |
 |------|------|---------|
 | `get_prerequisites(kp)` | 获取直接前置知识点 | 诊断时查看依赖 |
 | `get_all_prerequisites(kp)` | 递归获取所有前置知识点 | 追溯根因 |
 | `get_dependents(kp)` | 获取后续知识点 | 推题时扩展范围 |
 | `get_related_points(kp)` | 获取相关知识点（前置+后续+同级） | 推题 Agent 扩展检索 |
 | `search_points(keyword)` | 模糊搜索知识点 | Parse Agent 校正 LLM 输出 |

 **诊断 Agent 中的使用**：

 ```python
 # backend/app/agents/diagnose_agent.py

 def _get_knowledge_deps(knowledge_points):
     """把知识点依赖关系注入 Prompt，让 LLM 参考依赖链诊断"""
     for kp in knowledge_points:
         prereqs = knowledge_graph.get_prerequisites(kp)
         lines.append(f"- {kp} 依赖：{', '.join(prereqs)}")
     return "\n".join(lines)
 ```

 ### 4.3 知识图谱 + LLM 的协作模式

 本项目采用的是**"图谱辅助 LLM"**模式：

 ```
 知识图谱提供结构化信息 → 注入 Prompt → LLM 基于结构化信息推理
 ```

 不是让 LLM 自己猜依赖关系，而是**把图谱的事实喂给它**，减少幻觉。

 ### 4.4 更高级的方案

 | 方案 | 说明 |
 |------|------|
 | **GraphRAG（微软）** | 用 LLM 从文档自动构建知识图谱，再基于图谱做检索和摘要 |
 | **LightRAG** | 轻量版 GraphRAG，增量更新图谱 |
 | **Neo4j + LLM** | 用图数据库存储，Cypher 查询，LLM 生成查询语句 |
 | **KG-Agent** | Agent 自主决定何时查询图谱、查什么 |

 ---

 ## 五、Agent 记忆（Memory）

 ### 5.1 为什么 Agent 需要记忆

 没有记忆的 Agent 就像失忆症患者——每次对话都是全新的，无法：
 - 记住学生之前做过什么题
 - 追踪知识点正确率变化
 - 生成跨会话的学习报告

 ### 5.2 记忆的层次

 | 层次 | 说明 | 本项目实现 |
 |------|------|-----------|
 | **短期记忆** | 当前对话上下文 | `session_history` 列表，最近 200 条 |
 | **长期记忆** | 跨会话的持久化数据 | Redis 存储：学生档案、错题、知识点统计 |
 | **工作记忆** | 当前任务的状态 | `TutorState` 中的 `current_step`、`hints_given` 等 |

 ### 5.3 本项目的记忆实现

 **优雅降级设计**：

 ```python
 # backend/app/memory/redis_store.py

 class MemoryStore:
     def _init_client(self):
         try:
             import redis
             client = redis.Redis(...)
             client.ping()
             self._client = client
             self._use_redis = True
         except Exception:
             self._client = InMemoryStore()  # 降级为内存
             self._use_redis = False
 ```

 Redis 不可用时自动降级为 `InMemoryStore`，核心功能不受影响，只是数据不持久化。

 **存储结构**：

 ```
 student:{id}:profile       → 学生档案（做题数、正确数）
 student:{id}:errors        → 错题列表（最近 100 条）
 student:{id}:kp_stats:{知识点} → 知识点正确率统计
 student:{id}:sessions      → 会话历史（最近 200 条）
 ```

 **薄弱知识点识别**：

 ```python
 def get_weak_points(self, student_id, threshold=0.5):
     """正确率低于 50% 的知识点即为薄弱点"""
     stats = self.get_knowledge_stats(student_id)
     for kp, data in stats.items():
         if data["total"] >= 2:  # 至少做过 2 道题才有统计意义
             accuracy = data["correct"] / data["total"]
             if accuracy < threshold:
                 weak.append(kp)
     return weak
 ```

 ### 5.4 常见 Agent 记忆方案

 | 方案 | 特点 | 适用场景 |
 |------|------|---------|
 | **Redis** | 高性能，支持 TTL 过期，丰富数据结构 | 生产环境，需要持久化 |
 | **向量记忆** | 把记忆向量化，检索相关记忆 | 长期对话，语义检索 |
 | **Zep** | 专门为 LLM 设计的记忆层，自动摘要 | 复杂对话场景 |
 | **Mem0** | 自适应记忆管理，自动提取关键信息 | 个性化 Agent |

 ---

 ## 六、Prompt Engineering（提示词工程）

 ### 6.1 本项目的 Prompt 设计模式

 **模式一：System Prompt + 变量注入**

 ```python
 SOLVE_SYSTEM_PROMPT = """你是一位经验丰富的初中数学老师...

 当前题目信息：
 - 题目：{question}
 - 涉及知识点：{knowledge_points}
 - 当前引导步骤：{current_step}/5
 - 已给出的提示：{hints_given}

 知识点参考信息：
 {knowledge_info}

 请给出下一步的引导..."""
 ```

 把动态信息通过变量注入，System Prompt 定义角色和行为规范。

 **模式二：结构化输出（JSON Mode）**

 ```python
 PARSE_SYSTEM_PROMPT = """...请以JSON格式输出：
 {{
     "knowledge_points": ["知识点1", "知识点2"],
     "question_type": "题型",
     "difficulty": 难度等级,
     "summary": "题目简要描述"
 }}

 只输出JSON，不要输出其他内容。"""
 ```

 要求 LLM 输出 JSON，方便程序解析。注意用双花括号 `{{}}` 转义。

 **模式三：知识注入**

 ```python
 # 把知识图谱的依赖关系注入 Prompt
 knowledge_deps = _get_knowledge_deps(knowledge_points)
 system_prompt = DIAGNOSE_SYSTEM_PROMPT.format(knowledge_deps=knowledge_deps)
 ```

 不是让 LLM 自己猜，而是**把外部知识喂给它**，减少幻觉。

 ### 6.2 温度参数（Temperature）的选择

 | Agent | 温度 | 原因 |
 |-------|------|------|
 | Parse | 0.1 | 需要精确识别知识点，不需要创意 |
 | Solve | 0.7 | 苏格拉底式引导需要灵活、有启发性的提问 |
 | Diagnose | 0.3 | 诊断需要准确，但需要一定推理能力 |
 | Recommend | 0.5 | 生成题目需要一定创意，但不能太随意 |

 **经验法则**：
 - 需要确定性输出（分类、提取）→ 低温度（0.0-0.2）
 - 需要平衡准确和灵活 → 中温度（0.3-0.5）
 - 需要创意和多样性 → 高温度（0.7-1.0）

 ### 6.3 JSON 输出的解析技巧

 LLM 可能返回 ```json ... ``` 包裹的内容，需要处理：

 ```python
 content = response.content
 if "```json" in content:
     content = content.split("```json")[1].split("```")[0]
 elif "```" in content:
     content = content.split("```")[1].split("```")[0]
 result = json.loads(content.strip())
 ```

 同时要有 fallback：

 ```python
 except (json.JSONDecodeError, KeyError):
     return {"knowledge_points": [], "question_type": "未知", ...}
 ```

 ---

 ## 七、LLM 集成

 ### 7.1 LangChain LLM 抽象

 LangChain 提供统一的 LLM 调用接口，切换模型只需改配置：

 ```python
 from langchain_deepseek import ChatDeepSeek

 llm = ChatDeepSeek(
     api_key=settings.DEEPSEEK_API_KEY,
     base_url=settings.DEEPSEEK_BASE_URL,
     model=settings.DEEPSEEK_MODEL,
     temperature=0.7,
 )

 # 调用
 response = llm.invoke([SystemMessage(...), HumanMessage(...)])
 print(response.content)
 ```

 ### 7.2 消息类型

 | 类型 | 说明 | 本项目用途 |
 |------|------|-----------|
 | `SystemMessage` | 系统指令，定义角色和行为 | 每个 Agent 的 System Prompt |
 | `HumanMessage` | 用户输入 | 学生的题目、答案 |
 | `AIMessage` | AI 回复 | 对话历史中的老师回复 |

 ### 7.3 常见 LLM 选择

 | 模型 | 特点 | 适用场景 |
 |------|------|---------|
 | **DeepSeek** | 国产，性价比高，中文能力强 | 国内项目，成本敏感 |
 | **GPT-4o** | 综合能力最强 | 复杂推理，不差钱 |
 | **Claude** | 长上下文，安全性好 | 长文档处理 |
 | **Qwen** | 阿里开源，中文优化 | 私有化部署 |
 | **GLM** | 智谱，中文理解好 | 国内项目 |

 ---

 ## 八、服务注册与微服务

 ### 8.1 本项目的 Nacos 集成

 ```python
 # backend/app/core/nacos_registry.py

 class NacosRegistry:
     def register(self):
         """启动时注册服务实例"""
         client.add_instance(...)

     def deregister(self):
         """退出时注销服务实例"""
         client.remove_instance(...)
 ```

 ### 8.2 优雅降级

 ```python
 try:
     from nacos import NacosClient
 except ImportError:
     logger.warning("nacos-sdk-python 未安装，跳过服务注册")
 ```

 SDK 没装也不影响主功能，这是**可选依赖**的标准处理方式。

 ---

 ## 九、面试高频问题

 ### Q1: 为什么用多 Agent 而不是一个大 Prompt？

 1. **单一职责**：每个 Agent 的 Prompt 更聚焦，输出更稳定
 2. **温度差异化**：不同任务需要不同温度，一个 LLM 实例只能设一个温度
 3. **可测试性**：每个 Agent 可以单独测试，不用跑全流程
 4. **可扩展性**：新增功能只需加 Agent 和边，不用改已有逻辑

 ### Q2: LangGraph 和 LangChain Chain 有什么区别？

 Chain 是**线性流水线**（A→B→C），LangGraph 是**状态机**（支持条件分支、循环、暂停）。当流程有"如果...就..."的逻辑时，LangGraph 更合适。

 ### Q3: RAG 的检索结果不准怎么办？

 1. **改进 Chunking**：按语义切分，不要按固定长度
 2. **改进 Embedding**：用领域微调的嵌入模型
 3. **混合检索**：向量检索 + 关键词检索（BM25），取并集或加权
 4. **重排序**：先用向量检索召回 Top-K，再用 Cross-Encoder 精排
 5. **元数据过滤**：像本项目一样，用知识点、难度等元数据预过滤

 ### Q4: 知识图谱和向量库各自的优势？

 | 维度 | 知识图谱 | 向量库 |
 |------|---------|--------|
 | 擅长 | 精确关系查询（A依赖B） | 语义相似度检索 |
 | 弱点 | 需要人工构建，覆盖面有限 | 不理解结构化关系 |
 | 结合方式 | 图谱提供结构化事实 → 注入 Prompt | 向量库提供相似内容 → RAG 检索 |

 ### Q5: Agent 的记忆怎么设计？

 - **短期记忆**：对话历史，用列表/队列存储，有长度限制
 - **长期记忆**：持久化到 Redis/数据库，按需加载
 - **工作记忆**：当前任务状态，用 StateGraph 的 State 管理
 - **关键原则**：记忆要有**衰减机制**（TTL/最近N条），否则上下文窗口会爆

 ---

 ## 十、技术栈速查表

 | 技术 | 本项目用途 | 替代方案 |
 |------|-----------|---------|
 | LangGraph | 多 Agent 状态机编排 | AutoGen, CrewAI, 自研 |
 | LangChain | LLM 调用抽象层 | LlamaIndex, 原生 SDK |
 | DeepSeek | LLM 推理 | GPT-4o, Claude, Qwen |
 | ChromaDB | 题库向量存储 | FAISS, Milvus, Pinecone |
 | Redis | 学情记忆持久化 | MongoDB, PostgreSQL |
 | FastAPI | 后端 API 框架 | Flask, Django |
 | Nacos | 服务注册发现 | Consul, Eureka |
