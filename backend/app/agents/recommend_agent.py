"""
推题 Agent
根据学生薄弱知识点，从题库中检索相似题目推荐练习
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek
from ..core.config import settings
from ..knowledge.graph import knowledge_graph
from ..rag.vector_store import QuestionVectorStore


RECOMMEND_SYSTEM_PROMPT = """你是一位初中数学教师，需要根据学生的薄弱知识点推荐练习题目。

学生薄弱知识点：{weak_points}
相关知识点：{related_points}
学生当前水平：难度等级 {difficulty}

请根据以上信息，生成2道适合学生当前水平的练习题。要求：
1. 题目针对薄弱知识点
2. 难度适中，略高于学生当前水平
3. 包含完整题目、答案和解析步骤

以JSON格式输出：
{{
    "recommendations": [
        {{
            "question": "题目文本",
            "knowledge_points": ["知识点1"],
            "difficulty": 难度等级,
            "answer": "答案",
            "steps": ["步骤1", "步骤2", ...]
        }}
    ]
}}

只输出JSON，不要输出其他内容。"""


def create_recommend_agent():
    """创建推题 Agent"""
    llm = ChatDeepSeek(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
        model=settings.DEEPSEEK_MODEL,
        temperature=0.5,
    )
    return llm


def recommend_questions(
    weak_points: list,
    difficulty: int = 3,
    vector_store: QuestionVectorStore = None,
    llm=None,
) -> dict:
    """
    推荐练习题目

    策略：
    1. 先从向量库检索相似题目
    2. 再用 LLM 生成针对性练习题
    3. 合并去重后返回

    Args:
        weak_points: 薄弱知识点列表
        difficulty: 难度等级
        vector_store: 向量库实例
        llm: LLM 实例

    Returns:
        推荐结果字典
    """
    if llm is None:
        llm = create_recommend_agent()

    # 获取相关知识点
    related_points = set()
    for wp in weak_points:
        related_points.update(knowledge_graph.get_related_points(wp))
    related_points = list(related_points)

    # 从向量库检索相似题目
    rag_results = []
    if vector_store is not None:
        for wp in weak_points:
            results = vector_store.search(
                query=wp,
                knowledge_points=[wp],
                n_results=2,
            )
            rag_results.extend(results)

    # 去重
    seen_questions = set()
    unique_rag = []
    for r in rag_results:
        q = r.get("question", "")
        if q not in seen_questions:
            seen_questions.add(q)
            unique_rag.append(r)

    # 用 LLM 生成针对性练习题
    system_prompt = RECOMMEND_SYSTEM_PROMPT.format(
        weak_points=", ".join(weak_points) if weak_points else "通用",
        related_points=", ".join(related_points) if related_points else "无",
        difficulty=difficulty,
    )

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content="请为学生推荐练习题目。")
    ])

    generated = []
    try:
        import json as json_lib
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json_lib.loads(content.strip())
        generated = result.get("recommendations", [])
    except Exception:
        generated = []

    return {
        "rag_recommendations": unique_rag[:3],
        "generated_recommendations": generated,
        "total_count": len(unique_rag[:3]) + len(generated),
    }
