"""
题目解析 Agent
接收学生输入的题目文本，识别知识点、题型和难度
"""

import json
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek
from ..core.config import settings
from ..knowledge.graph import knowledge_graph


PARSE_SYSTEM_PROMPT = """你是一个初中数学题目解析专家。你的任务是分析学生输入的数学题目，识别以下信息：

1. 涉及的知识点（从以下列表中选择，可多选）：
{knowledge_points}

2. 题型（从以下选项中选择）：
- 计算题：纯计算求解
- 证明题：需要逻辑推理证明
- 应用题：需要将实际问题转化为数学问题
- 填空题：补充缺失信息
- 选择题：从选项中选择正确答案

3. 难度等级（1-5）：
- 1：基础概念识别
- 2：简单应用
- 3：综合应用
- 4：需要多步推理
- 5：竞赛级别

请以JSON格式输出，格式如下：
{{
    "knowledge_points": ["知识点1", "知识点2"],
    "question_type": "题型",
    "difficulty": 难度等级,
    "summary": "题目简要描述"
}}

只输出JSON，不要输出其他内容。"""


def _get_knowledge_points_str() -> str:
    """获取知识点列表字符串"""
    categories = knowledge_graph.get_all_categories()
    lines = []
    for cat in categories:
        points = knowledge_graph.get_points_by_category(cat)
        lines.append(f"【{cat}】{', '.join(points)}")
    return "\n".join(lines)


def create_parse_agent():
    """创建题目解析 Agent"""
    llm = ChatDeepSeek(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
        model=settings.DEEPSEEK_MODEL,
        temperature=0.1,
    )
    return llm


def parse_question(question: str, llm=None) -> dict:
    """
    解析题目，返回结构化信息

    Args:
        question: 题目文本
        llm: LLM 实例（可选）

    Returns:
        解析结果字典
    """
    if llm is None:
        llm = create_parse_agent()

    kp_str = _get_knowledge_points_str()
    system_prompt = PARSE_SYSTEM_PROMPT.format(knowledge_points=kp_str)

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"请解析以下初中数学题目：\n\n{question}")
    ])

    try:
        # 尝试解析 JSON
        content = response.content
        # 处理可能的 markdown 代码块包裹
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json.loads(content.strip())

        # 验证知识点是否在图谱中
        valid_points = []
        for kp in result.get("knowledge_points", []):
            if knowledge_graph.get_knowledge_info(kp):
                valid_points.append(kp)
            else:
                # 尝试模糊匹配
                matches = knowledge_graph.search_points(kp)
                if matches:
                    valid_points.append(matches[0])

        result["knowledge_points"] = valid_points
        return result

    except (json.JSONDecodeError, KeyError) as e:
        # 解析失败时返回基本结构
        return {
            "knowledge_points": [],
            "question_type": "未知",
            "difficulty": 3,
            "summary": question[:100],
            "parse_error": str(e)
        }
