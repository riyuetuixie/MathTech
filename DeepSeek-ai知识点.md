# DeepSeek AI Agent 开发知识体系

> 以 MathTutor 初中数学辅导系统为案例，系统讲解 AI Agent 开发中涉及的各项技术。

---

## 第1章：理解 AI Agent

### 1.1 Agent 是什么

把 LLM 想象成一个**大脑**，而 Agent 是给它装上**手和脚**——让 LLM 不仅能思考，还能行动。

```
普通 LLM：你问 → 它答（无状态、无工具）
Agent：  你问 → 它规划 → 调用工具 → 观察结果 → 再规划 → 最终回答
```

Agent 的关键能力：

| 能力 | 含义 |
|------|------|
| **感知** | 接收用户输入，理解上下文 |
| **规划** | 把大任务拆成小步骤 |
| **行动** | 调用外部工具（数据库、API、搜索引擎） |
| **记忆** | 跨回合记住信息 |
| **反思** | 根据行动结果调整后续策略 |

### 1.2 单 Agent vs 多 Agent

**单 Agent**：一个 LLM 包揽所有事，Prompt 很长很复杂。

**多 Agent**：每个 Agent 负责一件事，通过编排框架协作。本项目就是多 Agent 架构：

| Agent | 职责 | 一句话 |
|-------|------|--------|
| Parse | 分析题目 | "这道题考什么？" |
| Solve | 引导解题 | "你想从哪里入手？" |
| Diagnostic | 诊断错误 | "你错在哪里？" |
| Recommend | 推练习题 | "再练一道类似的" |

### 1.3 为什么分 Agent

1. **Prompt 更短更聚焦**：一个 Agent 只做一件事，指令不会互相打架
2. **温度灵活**：识题要精确（温度 0.1），引导要灵活（温度 0.7），一个大 Prompt 没法同时满足
3. **好调试**：哪个环节出问题，看对应 Agent 的日志就行

---

## 第2章：LangGraph — 把 Agent 串成流水线

### 2.1 先理解"图"和"状态机"

LangGraph 本质上是一个**有向图**：

```
每个节点 = 一个处理步骤（一个 Agent）
每条边   = "下一步去哪里"
```

加上**条件边**——根据当前状态决定走哪条路，这就是状态机。

### 2.2 项目的图长什么样

```
                    ┌──────────────┐
                    │   START      │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │   parse      │  识别知识点、题型、难度
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │   solve      │  分步引导，苏格拉底式提问
                    └──────┬───────┘
                           │
                     ╔═════╧══════╗
                     ║   END     ║  暂停，等待学生回答
                     ╚═══════════╝

         外部提交答案后重新进入图：

                    ┌──────────────┐
                    │   check      │  判断答案对错
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐  route_after_check(state)
                    │   条件路由    │
                    └──┬───────┬───┘
                       │       │
              正确 ←──┘       └──→ 错误
               │                    │
        ┌──────▼───────┐    ┌──────▼───────┐
        │  recommend    │    │  diagnose    │
        │  推荐练习      │    │  诊断错误     │
        └──────┬───────┘    └──────┬───────┘
               │                    │
               └─────────┬──────────┘
                         │
                  ┌──────▼───────┐
                  │     END      │
                  └──────────────┘
```

### 2.3 代码怎么写的

**第一步：定义状态**

文件中定义了一个 TypedDict，所有节点共享这个字典，读写它就是在传数据：

```
状态字段包括：
- student_id：谁在做题
- question：原始题目
- parsed_info：parse 的结果（知识点的 JSON）
- current_step：引导到第几步了（1-5）
- hints_given：已经给学生哪些提示
- student_answer：学生刚提交的答案
- answer_check：判题结果
- diagnosis：诊断结果
- recommendations：推荐题目列表
- is_correct：答对了吗
- session_history：全程对话记录
- mode：当前处于什么阶段（parse/solve/check/diagnose/recommend）
- response：返回给前端的文本
```

**第二步：定义节点函数**

每个节点是一个 Python 函数，接收 state 字典，返回要更新的字段：

```
parse_node(state)    → 返回 {parsed_info: ..., response: "...", mode: "solve"}
solve_node(state)    → 返回 {current_step: 2, hints_given: [...], response: "..."}
check_node(state)    → 返回 {is_correct: true/false, answer_check: {...}, mode: "recommend"/"diagnose"}
diagnose_node(state) → 返回 {diagnosis: {...}, mode: "recommend"}
recommend_node(state)→ 返回 {recommendations: {...}, mode: "complete"}
```

**第三步：组装图**

```
1. graph = StateGraph(TutorState)     ← 用状态类型创建图
2. graph.add_node("parse", parse_node) ← 加节点
3. graph.set_entry_point("parse")      ← 设入口
4. graph.add_edge("parse", "solve")    ← 串联节点
5. graph.add_conditional_edges("check", route_fn, {"recommend": ..., "diagnose": ...})
                                       ← 条件分支
6. graph.compile()                     ← 编译，生成可执行的图
```

### 2.4 条件路由怎么工作

```python
def route_after_check(state):
    if state["is_correct"]:
        return "recommend"   # 答对了，去推荐
    return "diagnose"        # 答错了，去诊断
```

这个函数就是一个**路由器**，根据状态中的 `is_correct` 决定下一个节点。LangGraph 根据返回值自动跳转。

### 2.5 为什么 solve 节点后面是 END

`solve → END` 不是真的"结束"，而是**暂停**。因为学生还没回答，系统必须等。

外部 API 收到新的 `student_answer` 后，重新调用 `graph.invoke(state)`，图从 `check` 节点继续走。这是一种**人机协同的暂停-恢复模式**。

### 2.6 和纯 Chain 的对比

| | LangChain Chain | LangGraph |
|---|---|---|
| 结构 | 线性：A→B→C | 有向图，支持分支、循环 |
| 条件判断 | 需要在代码里 if-else | 图本身就是控制流 |
| 暂停恢复 | 不支持 | 天然支持 |
| 适用场景 | 固定流程 | 有不确定性、需要人机交互的流程 |

---

## 第3章：RAG — 给 LLM 外挂知识库

### 3.1 核心问题

LLM 训练数据有时效性，且不知道你的私有数据（比如你的题库）。

RAG 思路：**查到了再回答**，而不是仅凭记忆回答。

### 3.2 RAG 两阶段

```
离线阶段（建库）：
  题库 JSON → 逐题切分 → 调用 Embedding 模型 → 向量存入 ChromaDB

在线阶段（检索）：
  用户查询 → 向量化 → ChromaDB 找最相似 Top-K → 拼接 [查询 + 检索结果] → LLM 生成
```

### 3.3 向量是个什么东西

把文本映射成一串数字（比如 768 个浮点数），语义相近的文字在数字上也相近。

```
"一元二次方程怎么解" → [0.23, -0.41, 0.67, 0.12, ...]
"二次方程求解方法"   → [0.21, -0.39, 0.65, 0.11, ...]  ← 很接近
"三角形全等的判定"   → [0.89, 0.34, -0.22, -0.56, ...]  ← 差距大
```

这个映射过程就叫 Embedding。

### 3.4 项目的 RAG 具体实现

**存储**：每道题入库时存三样东西

```
┌────────────────────────────────────────────┐
│ 向量        │ 原文本          │ 元数据       │
├────────────────────────────────────────────┤
│ [0.23, ...] │ "已知二次函数    │ knowledge_points: │
│            │  y=x²+2x-3..." │ ["二次函数"]     │
│            │                │ difficulty: 4    │
│            │                │ question_type: "计算题" │
└────────────────────────────────────────────┘
```

**检索**：两步过滤

1. **元数据过滤**：只查指定知识点、指定难度的题（精确匹配）
2. **向量相似度**：在过滤后的结果里找语义最相近的

如果元数据过滤失败（比如 ChromaDB 版本不兼容），自动退化为纯向量检索。

### 3.5 双路推题策略

推题 Agent 用了两条路径：

```
路径 A：RAG 检索 → 从题库找真实存在的题，质量可靠
路径 B：LLM 生成 → 针对薄弱点定制新题，更个性化
        ↓
      合并去重 → 返回给前端
```

为什么要双路？

- 纯 RAG：受限于题库覆盖度，可能找不到精确命中的
- 纯生成：LLM 可能编造不严谨的题

双路互补，既有保底又有定制。

### 3.6 向量库怎么选

| 库 | 一句话 |
|----|--------|
| **ChromaDB**（本项目） | 轻量，Python 原生，适合开发和小规模使用 |
| FAISS | Meta 出品，极快但纯内存 |
| Milvus | 分布式，生产级，十亿级向量 |
| Pinecone | 云托管，不用自己运维 |
| Qdrant | Rust 写的，速度很快 |

---

## 第4章：Embedding — 把文字变成数学

### 4.1 理解 Embedding

把任意文本映射到固定维度的向量空间，使得**语义相近 = 向量相近**。

### 4.2 相似度怎么算

最常用**余弦相似度**：

```
相似度 = cos(θ) = (A·B) / (|A|×|B|)

结果在 [-1, 1] 之间：
  1.0  → 完全相同
  0.0  → 不相关
 -1.0  → 相反
```

### 4.3 项目的 Embedding 选择

ChromedDB 内置的 DefaultEmbeddingFunction：

- 不用额外部署 Embedding 服务
- 足够用于初中数学题目的语义匹配
- 生产环境可换更强的模型（如 text-embedding-3、bge-large-zh）

---

## 第5章：知识图谱 — 结构化知识

### 5.1 图谱和 LLM 的区别

LLM 知道"因式分解"和"整式运算"有关系，但说不出**精确的依赖链**。知识图谱能精确表达：

```
因式分解 → 依赖 → 整式加减 → 依赖 → 整式 → 依赖 → 有理数运算
```

### 5.2 项目的图谱结构

纯 Python 实现，不依赖图数据库：

```python
KnowledgeGraph:
    nodes = {
        "因式分解": {"category": "代数", "grade": 8, "difficulty": 3, "description": "..."},
        "整式加减": {"category": "代数", "grade": 7, "difficulty": 2, "description": "..."},
        ...
    }
    edges = {
        "因式分解": ["整式加减"],  # 学因式分解前必须先会整式加减
        ...
    }
```

### 5.3 三个核心能力

| 方法 | 做什么 | 典型场景 |
|------|--------|---------|
| 查前置 | "学这个之前要先会什么？" | 诊断时找根因 |
| 查后继 | "学会这个之后能学什么？" | 推荐扩展题 |
| 查同级 | "还有哪些知识点跟它差不多？" | 扩充推题范围 |

### 5.4 图谱怎么和 LLM 配合

不是让 LLM 自己查图谱，而是**把图谱信息注入 Prompt**：

```
诊断 Prompt 里加上：
  "因式分解 依赖：整式加减"
  "二次函数 依赖：一次函数、一元二次方程"

→ LLM 基于这些事实诊断学生问题，而不是靠幻觉猜
```

### 5.5 图谱 + 向量库的区别

| | 知识图谱 | 向量库 |
|---|---|---|
| 找什么 | 精确关系：A 依赖 B | 语义相似：A 和 B 意思接近 |
| 确定性 | 100%（手动维护） | 模糊（概率性的） |
| 维护成本 | 高（要人工建） | 低（自动向量化） |
| 本项目用法 | 辅助诊断和推题 | 存题检索题 |

---

## 第6章：Memory — Agent 的记忆系统

### 6.1 三层记忆模型

```
短期记忆 ─→ 当前对话上下文（session_history）
   │
   ▼
长期记忆 ─→ 持久化的学生数据（Redis：错题、正确率）
   │
   ▼
工作记忆 ─→ 当前任务状态（TutorState：第几步、给了什么提示）
```

### 6.2 短期记忆：对话窗口

用列表存最近 200 条对话记录，每次新消息：

1. 追加到列表头部（lpush）
2. 裁剪到 200 条（ltrim）

防止上下文窗口爆炸。

### 6.3 长期记忆：Redis 结构化存储

数据结构设计：

```
student:001:profile          → JSON {total_questions: 15, correct_count: 10}
student:001:errors           → List  [错题1, 错题2, ...]  （最近100条）
student:001:kp_stats:二次函数 → JSON {total: 5, correct: 2}
student:001:sessions         → List  [消息1, 消息2, ...]  （最近200条）
```

**薄弱点计算**：

```python
for 每个知识点:
    if 做题数 >= 2:              # 样本太少没统计意义
        if 正确率 < 50%:
            标记为薄弱知识点
```

### 6.4 优雅降级：Redis 挂了怎么办

```python
try:
    redis_client = Redis(host=..., port=..., timeout=3)
    redis_client.ping()          # 连上了
    self.client = redis_client
except:
    self.client = InMemoryStore() # 降级！存在内存里
```

降级后的 `InMemoryStore` 实现了和 Redis 一样的接口（get/set/lpush/lrange），上层代码无感知。代价是重启后数据丢失。

### 6.5 记忆设计的核心原则

1. **容量上限**：永远设上限（最近 N 条），不定增长会撑爆
2. **优先级**：重要数据持久化（错题），临时数据放内存（会话上下文）
3. **降级**：存储服务不可用时不崩溃，降级运行

---

## 第7章：Prompt Engineering — 怎么和 LLM 说话

### 7.1 System Prompt 模式

给 LLM 一个**角色设定**：

```
"你是一位经验丰富的初中数学老师，采用苏格拉底式教学法..."

核心原则：
1. 绝不直接给出答案
2. 每次只给一步提示
3. 根据学生回答调整策略
4. 鼓励为主
```

这就是角色扮演 Prompt，效果远好于直接问"帮我解这道题"。

### 7.2 结构化输出（JSON 约束）

需要程序解析 LLM 输出时，必须让 LLM 输出 JSON：

```
"请以JSON格式输出：
{
    "knowledge_points": [...],
    "question_type": "计算题",
    "difficulty": 3
}
只输出JSON，不要输出其他内容。"
```

关键点：
- 明确说"只输出 JSON"
- 在 Python 字符串里用 `{{}}` 转义花括号
- 代码里处理 `\`\`\`json` 包裹的情况
- 必须 try-except，JSON 解析失败时给兜底值

### 7.3 变量注入

把动态数据填入 Prompt 模板：

```
"当前题目：{question}
涉及知识点：{knowledge_points}
当前步骤：{current_step}/5
已给提示：{hints_given}

知识点关系参考：
{knowledge_deps}"

→ format() 后发给 LLM
```

### 7.4 温度参数 — 控制"创造力"

| 任务 | 温度 | 原因 |
|------|------|------|
| 知识点识别 | 0.1 | 要准确，不要随机 |
| 解题引导 | 0.7 | 提问要有启发性，太死板不好 |
| 错误诊断 | 0.3 | 要准但不能太死板 |
| 生成题目 | 0.5 | 需要创意但不能瞎编 |

温度的选择直接影响 Agent 质量。同一个 Prompt 换不同温度，输出可能完全不同。

### 7.5 知识注入

不只是告诉 LLM"你想做什么"，还要告诉它"有哪些知识可以参考"：

```
诊断 Agent 输入：
  题目：因式分解 a²-b²
  学生答案：a²+b²
  正确答案：(a+b)(a-b)

  知识点关系：
    - 因式分解 依赖：整式加减
    - 整式加减 依赖：整式

→ LLM 推断：可能不是因式分解不会，而是整式运算基础不牢
```

### 7.6 JSON 解析的防御性代码

LLM 的 JSON 输出可能出现各种问题：

```python
def safe_parse_json(content):
    try:
        # 处理 markdown 包裹
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json.loads(content.strip())

        # 验证字段，修正不合理的值
        for kp in result.get("knowledge_points", []):
            if not 图谱中存在(kp):
                尝试模糊匹配(kp)  # 找最接近的知识点
        return result

    except json.JSONDecodeError:
        return 默认兜底值  # 不要崩
```

---

## 第8章：DeepSeek API 集成

### 8.1 接入方式

项目用 LangChain 封装的 DeepSeek：

```python
from langchain_deepseek import ChatDeepSeek

llm = ChatDeepSeek(
    api_key="sk-xxx",
    base_url="https://api.deepseek.com",
    model="deepseek-chat",
    temperature=0.7,
)

# 调用
from langchain_core.messages import SystemMessage, HumanMessage

response = llm.invoke([
    SystemMessage(content="你是数学老师"),
    HumanMessage(content="解方程 2x+3=7")
])

print(response.content)  # LLM 的回复文本
```

### 8.2 为什么选 DeepSeek

- 中文理解能力强（国内训练数据充足）
- 性价比高（比 GPT-4 便宜很多）
- 响应速度快
- API 兼容 OpenAI 格式

### 8.3 消息类型

| 类型 | 含义 | 本项目怎么用 |
|------|------|-------------|
| SystemMessage | 定义角色、行为规则 | 每个 Agent 的 System Prompt |
| HumanMessage | 用户的输入 | 学生的题目、回答 |
| AIMessage | AI 的回复 | 对话历史中老师的回复 |

对话历史就是这三种消息的交替序列。

---

## 第9章：解析 LLM 输出 — JSON 的坑

### 9.1 常见问题

1. **包裹在 markdown 里**：`\`\`\`json\n{...}\n\`\`\``
2. **多了逗号**：`{"a": 1,}`
3. **键没用引号**：`{a: 1}`
4. **完全不是 JSON**：返回了一段话

### 9.2 处理策略

```
第一步：尝试直接 json.loads()
  ↓ 失败
第二步：去掉 ```json 包裹再试
  ↓ 失败
第三步：去掉 ``` 包裹再试
  ↓ 失败
第四步：返回兜底值，记录错误日志
```

### 9.3 实例

```python
try:
    content = response.content
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0]
    elif "```" in content:
        content = content.split("```")[1].split("```")[0]

    result = json.loads(content.strip())
    return result
except json.JSONDecodeError:
    return {"knowledge_points": [], "question_type": "未知", "difficulty": 3}
```

兜底值必须有意义，不能让程序崩掉。

---

## 第10章：FastAPI — 把 Agent 变成 API

### 10.1 为什么选 FastAPI

- 异步支持，适合 LLM 调用（LLM 调用是 I/O 密集型）
- 自动生成 OpenAPI 文档（/docs）
- 类型提示，代码可读性好

### 10.2 项目的 API 设计

| 端点 | 做的事 |
|------|--------|
| `POST /api/tutor/ask` | 提交新题目 → 触发 parse → solve |
| `POST /api/tutor/answer` | 提交答案 → 触发 check → diagnose/recommend |
| `POST /api/tutor/hint` | 请求更多提示 |
| `GET /api/student/report/{id}` | 获取学习报告 |
| `GET /api/student/history/{id}` | 获取错题历史 |
| `GET /api/knowledge/categories` | 知识点分类列表 |
| `GET /api/health` | 健康检查 |

### 10.3 健康检查设计

```json
{
  "status": "ok",
  "llm": true,       // DeepSeek 是否通
  "redis": true,     // Redis 是否通
  "vector_store": 42,// 向量库有多少条数据
  "nacos": false     // 服务注册是否成功
}
```

一次请求就能看到所有依赖的健康状态。

---

## 第11章：Nacos 服务注册

### 11.1 做什么的

微服务架构中，服务之间需要互相发现。Nacos 就是一个**服务注册中心**：

```
服务启动 → 向 Nacos 注册"我在这里"
定期心跳 → 告诉 Nacos"我还活着"
服务关闭 → 从 Nacos 注销
其他服务  → 从 Nacos 查到可用的实例
```

### 11.2 本项目的做法

```python
# 启动时
nacos_client.add_instance(service_name, ip, port)

# 注册心跳
nacos_client.send_heartbeat(service_name, ip, port)

# 关闭时（FastAPI shutdown 事件）
nacos_client.remove_instance(service_name, ip, port)
```

### 11.3 可选依赖处理

```python
try:
    from nacos import NacosClient
except ImportError:
    logger.warning("nacos-sdk 未安装，跳过服务注册")
    # 不影响主功能，只是没有注册到 Nacos
```

可选依赖的标准处理方式：能装就装，不装也能跑。

---

## 第12章：苏格拉底式 Agent 设计

### 12.1 核心理念

**不直接给答案，通过提问引导学生自己找到答案。**

这是本项目 solve Agent 的设计核心：

```
学生：2x + 3 = 7，x 是多少？
老师：你从这个等式里能看到什么？有没有可以化简的部分？
```

而不是：

```
学生：2x + 3 = 7，x 是多少？
老师：答案是 x = 2。
```

### 12.2 引导策略设计

solve Agent 的 Prompt 里定义了四种情况的引导策略：

| 学生状态 | 策略 |
|----------|------|
| 刚开始看题 | 确认理解题意，引导识别已知条件和目标 |
| 卡住了 | 提示相关公式或方法，但不给计算过程 |
| 走错方向 | 温和指出，引导重新思考 |
| 接近答案 | 鼓励继续，给最小提示 |

### 12.3 分步限制

最多 5 步引导。每步后 `current_step + 1`，到第 5 步后系统会建议学生直接给出答案进行判断。

---

## 第13章：错误诊断 Agent 设计

### 13.1 四种错误分类

```
1. 概念性错误 → 对定义、公式理解有误（如混淆勾股定理 a²+b²=c² 中 a,b,c 的含义）
2. 计算性错误 → 运算过程出错（如符号搞错、加减算错）
3. 逻辑性错误 → 推理步骤不对（如因果关系倒置）
4. 审题错误   → 没读懂题（如遗漏条件）
```

### 13.2 结合图谱追溯根因

诊断时不只是说"你这道题做错了"，而是：

```
当前题：因式分解 a²-b²
学生答案：a²+b²
知识点依赖：因式分解 ← 整式加减 ← 整式 ← 有理数运算

诊断结果：
  错误类型：概念性错误
  薄弱知识点：整式加减（误把减号当加号）
  根因：可能在整式加减阶段就有混淆
  建议：先复习整式的加减运算，再回来看因式分解
```

### 13.3 输出验证

LLM 输出的薄弱知识点，代码里会验证是否在知识图谱中存在，做模糊匹配修正：

```python
for kp in llm_output["weak_knowledge_points"]:
    if not knowledge_graph.contains(kp):
        matches = knowledge_graph.fuzzy_search(kp)  # 找最相似的
        if matches:
            修正为 matches[0]
```

---

## 第14章：推题 Agent 设计

### 14.1 推题逻辑

```
输入：薄弱知识点列表 + 当前水平难度
  ↓
扩展：通过知识图谱查相关知识点（前置、后继、同级）
  ↓
RAG 检索：从向量库中找难度匹配、知识点相关的题
  ↓
LLM 生成：让 LLM 生成针对性新题（含答案和解析步骤）
  ↓
去重合并 → 返回给前端
```

### 14.2 为什么双路

| | RAG 检索 | LLM 生成 |
|---|---|---|
| 优点 | 来自真实题库，质量有保证 | 完全定制，针对性强 |
| 缺点 | 可能不够匹配薄弱点 | 可能题面不严谨 |
| 互补 | 保底 | 增量 |

---

## 第15章：面试常见问题及回答思路

### Q: 你的项目里 Agent 之间怎么通信的？

**A**: 通过 LangGraph 的状态机。所有 Agent 共享一个 `TutorState`，每个节点执行完后更新状态中的字段，下一个节点读这些字段。不是 HTTP 调用也不是消息队列，而是同一个进程内通过共享字典传数据。

### Q: 为什么不用微服务拆分 Agent？

**A**: 当前规模不需要。Agent 之间共享大量上下文（题目信息、解析结果），微服务会增加序列化和网络开销。如果未来某个 Agent 的计算量特别大，可以单独拆分。

### Q: LangGraph 的暂停-恢复是怎么实现的？

**A**: 图在 `solve` 节点后走到 `END`，这是故意暂停。API 层用 `session_id` 保存 `TutorState`，等学生提交答案后，把新的 `student_answer` 写入状态，重新调用 `graph.invoke(state)`，图从 `check` 节点继续。

### Q: RAG 检索不准怎么办？

**A**: 多管齐下——
1. 元数据预过滤（知识点、难度），缩小检索范围
2. 如果过滤失败，自动退化为纯向量检索
3. 双路推题（RAG + LLM 生成）互相补充
4. 未来可加重排序模型（Cross-Encoder）

### Q: Redis 挂了会影响什么？

**A**: 不影响核心辅导功能。Redis 用于学情记忆（错题、统计数据），挂了会降级为内存存储。学生仍然可以正常做题、获引导、得到诊断，只是跨会话的学习记录不持久化。

### Q: 知识图谱为什么不用 Neo4j？

**A**: 当前 30+ 个节点，邻接表完全够用。引入图数据库会增加运维复杂度。如果知识规模扩大到几千个节点、需要复杂图查询（如子图匹配），再迁移到 Neo4j 也不迟。
