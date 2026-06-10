# MathTutor Agent - 初中数学个性化辅导系统设计文档

## 1. 项目概述

MathTutor Agent 是一个基于 LangGraph 多 Agent 架构的初中数学个性化辅导系统。系统采用苏格拉底式引导教学，不直接给出答案，而是通过分步骤引导学生思考。系统包含题目解析、解题引导、错误诊断、个性化推题四个子 Agent，结合知识图谱、RAG 检索和学情记忆模块，实现完整的智能教学闭环。

## 2. 系统架构

```
学生输入题目/照片
       ↓
  题目解析 Agent ──→ 知识点识别（方程/几何/概率...）
       ↓
  解题过程 Agent ──→ 分步骤引导（不直接给答案）
       ↓
  错误诊断 Agent ──→ 分析学生错在哪个知识环节
       ↓
  推题 Agent ──→ 根据薄弱点推送相似题（RAG检索题库）
       ↓
  学情记忆 ──→ 记录历史错题，生成学习报告
```

## 3. 技术栈

| 模块 | 技术 |
|------|------|
| Agent框架 | LangGraph（多节点状态机） |
| LLM | DeepSeek API（国内可用） |
| 题库检索 | RAG + Chroma 向量库 |
| 记忆层 | Redis 存学生错题历史 |
| 后端接口 | FastAPI |
| 前端 | HTML + CSS + JavaScript |

## 4. 模块详细设计

### 4.1 知识图谱模块 (`knowledge/`)

初中数学知识点以图结构组织，节点为知识点，边为依赖关系。

**知识点分类：**
- 代数：有理数运算、一元一次方程、二元一次方程组、一元二次方程、因式分解、分式、不等式
- 几何：三角形、全等三角形、相似三角形、四边形、圆、勾股定理
- 函数：一次函数、反比例函数、二次函数
- 概率统计：数据的收集与整理、概率初步

**依赖关系示例：**
- 一元二次方程 → 依赖 因式分解
- 二次函数 → 依赖 一元二次方程
- 相似三角形 → 依赖 全等三角形

### 4.2 题目解析 Agent (`agents/parse_agent.py`)

**职责：** 接收学生输入的题目文本，识别题目涉及的知识点、题型和难度。

**输入：** 题目文本
**输出：** 结构化题目信息（知识点列表、题型、难度等级）

**Prompt 设计要点：**
- 识别题目涉及的核心知识点
- 判断题型（计算题、证明题、应用题等）
- 评估难度等级（1-5）

### 4.3 解题过程 Agent (`agents/solve_agent.py`)

**职责：** 苏格拉底式引导，分步骤引导学生解题，不直接给出答案。

**核心原则：**
- 不直接给出答案
- 通过提问引导学生思考
- 每次只给一个步骤的提示
- 根据学生回答调整引导策略

**引导策略：**
1. 先确认学生是否理解题意
2. 引导学生识别已知条件和求解目标
3. 提示相关知识点和公式
4. 逐步引导学生完成计算/推理
5. 鼓励学生验证结果

### 4.4 错误诊断 Agent (`agents/diagnose_agent.py`)

**职责：** 分析学生的错误答案，定位错误发生的知识环节。

**输入：** 题目、学生答案、正确解题步骤
**输出：** 错误类型、错误环节、薄弱知识点、针对性建议

**错误分类：**
- 概念性错误：对知识点理解有误
- 计算性错误：运算过程出错
- 逻辑性错误：推理步骤不正确
- 审题错误：未正确理解题意

### 4.5 推题 Agent (`agents/recommend_agent.py`)

**职责：** 根据学生薄弱知识点，从题库中检索相似题目推荐练习。

**检索策略：**
1. 基于薄弱知识点，从知识图谱获取相关知识点
2. 使用 RAG 从向量库检索相似题目
3. 根据学生历史正确率调整难度
4. 返回 2-3 道推荐题目

### 4.6 学情记忆模块 (`memory/`)

**数据结构（Redis）：**
- `student:{id}:profile` - 学生基本信息
- `student:{id}:errors` - 错题历史列表
- `student:{id}:knowledge_stats` - 各知识点正确率
- `student:{id}:sessions` - 会话历史

**功能：**
- 记录每次交互的题目、学生答案、诊断结果
- 维护知识点正确率统计
- 支持跨会话上下文保持
- 生成学习报告

### 4.7 RAG 检索模块 (`rag/`)

**题库构建：**
- 预置 1000+ 道初中数学题目（JSON 格式）
- 包含题目文本、知识点标签、难度、答案、解析步骤
- 使用 Chroma 向量库存储题目嵌入

**检索流程：**
1. 将查询（知识点/题目描述）向量化
2. 在 Chroma 中进行相似度检索
3. 返回 Top-K 相关题目
4. 根据元数据过滤（知识点、难度）

### 4.8 LangGraph 编排 (`agents/graph.py`)

**状态定义：**
```python
class TutorState(TypedDict):
    student_id: str
    question: str              # 原始题目
    parsed_info: dict          # 解析结果
    current_step: int          # 当前引导步骤
    hints_given: list          # 已给出的提示
    student_answer: str        # 学生答案
    diagnosis: dict            # 诊断结果
    recommendations: list      # 推荐题目
    is_correct: bool           # 是否正确
    session_history: list      # 会话历史
```

**图结构：**
```
START → parse → solve ↔ check_answer → diagnose → recommend → END
                       ↘ solve (继续引导)
```

## 5. API 设计

| 端点 | 方法 | 描述 |
|------|------|------|
| `/api/tutor/ask` | POST | 提交题目，开始辅导 |
| `/api/tutor/answer` | POST | 提交学生答案 |
| `/api/tutor/hint` | POST | 请求下一步提示 |
| `/api/student/report/{id}` | GET | 获取学习报告 |
| `/api/student/history/{id}` | GET | 获取错题历史 |

## 6. 项目目录结构

```
MathTech/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI 入口
│   │   ├── agents/
│   │   │   ├── __init__.py
│   │   │   ├── graph.py         # LangGraph 编排
│   │   │   ├── parse_agent.py   # 题目解析 Agent
│   │   │   ├── solve_agent.py   # 解题引导 Agent
│   │   │   ├── diagnose_agent.py # 错误诊断 Agent
│   │   │   └── recommend_agent.py # 推题 Agent
│   │   ├── knowledge/
│   │   │   ├── __init__.py
│   │   │   └── graph.py         # 知识图谱
│   │   ├── memory/
│   │   │   ├── __init__.py
│   │   │   └── redis_store.py   # Redis 学情记忆
│   │   ├── rag/
│   │   │   ├── __init__.py
│   │   │   └── vector_store.py  # Chroma 向量库
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes.py        # API 路由
│   │   └── core/
│   │       ├── __init__.py
│   │       └── config.py        # 配置
│   └── data/
│       └── question_bank.json   # 题库数据
├── frontend/
│   └── index.html               # 前端页面
├── requirements.txt
└── .env.example
```

## 7. 差异化亮点

1. **苏格拉底式引导**：不直接给答案，通过提问引导学生思考
2. **多 Agent 协作**：解析、解题、诊断、推题四个 Agent 分工协作
3. **知识图谱**：初中数学知识点图结构，Agent 推理时参考依赖关系
4. **可量化指标**：记录学生正确率变化曲线，生成学习报告
5. **跨会话记忆**：基于 Redis 实现学情持久化，支持长期学习跟踪
