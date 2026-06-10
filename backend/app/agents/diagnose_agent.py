"""
错误诊断 Agent
分析学生的错误答案，定位错误发生的知识环节
"""

import json
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek
from ..core.config import settings
from ..knowledge.graph import knowledge_graph


DIAGNOSE_SYSTEM_PROMPT = """你是一位经验丰富的初中数学教师，擅长诊断学生的错误。

你需要分析学生的错误答案，找出错误的根本原因。

错误分类：
1. 概念性错误：对知识点理解有误，如混淆概念、公式记错
2. 计算性错误：运算过程出错，如符号错误、加减乘除算错
3. 逻辑性错误：推理步骤不正确，如因果关系错误、条件使用不当
4. 审题错误：未正确理解题意，如遗漏条件、误解要求

知识点依赖关系参考：
{knowledge_deps}

请分析以下信息，给出诊断结果（JSON格式）：
{{
    "error_type": "概念性错误/计算性错误/逻辑性错误/审题错误",
    "error_description": "具体错误描述",
    "weak_knowledge_points": ["薄弱知识点1", "薄弱知识点2"],
    "root_cause": "根本原因分析",
    "suggestion": "针对性学习建议"
}}

只输出JSON，不要输出其他内容。"""


def create_diagnose_agent():
    """创建错误诊断 Agent"""
    llm = ChatDeepSeek(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
        model=settings.DEEPSEEK_MODEL,
        temperature=0.3,
    )
    return llm


def _get_knowledge_deps(knowledge_points: list) -> str:
    """获取知识点依赖关系描述"""
    lines = []
    for kp in knowledge_points:
        prereqs = knowledge_graph.get_prerequisites(kp)
        if prereqs:
            lines.append(f"- {kp} 依赖：{', '.join(prereqs)}")
    return "\n".join(lines) if lines else "无特殊依赖关系"


def diagnose_error(
    question: str,
    knowledge_points: list,
    student_answer: str,
    correct_answer: str = "",
    llm=None,
) -> dict:
    """
    诊断学生错误

    Args:
        question: 题目文本
        knowledge_points: 涉及的知识点
        student_answer: 学生答案
        correct_answer: 正确答案（可选）
        llm: LLM 实例

    Returns:
        诊断结果字典
    """
    if llm is None:
        llm = create_diagnose_agent()

    knowledge_deps = _get_knowledge_deps(knowledge_points)
    system_prompt = DIAGNOSE_SYSTEM_PROMPT.format(knowledge_deps=knowledge_deps)

    user_content = f"""题目：{question}
涉及知识点：{', '.join(knowledge_points) if knowledge_points else '待识别'}
学生答案：{student_answer}"""

    if correct_answer:
        user_content += f"\n正确答案：{correct_answer}"

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content)
    ])

    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json.loads(content.strip())

        # 验证薄弱知识点
        valid_points = []
        for kp in result.get("weak_knowledge_points", []):
            if knowledge_graph.get_knowledge_info(kp):
                valid_points.append(kp)
            else:
                matches = knowledge_graph.search_points(kp)
                if matches:
                    valid_points.append(matches[0])

        result["weak_knowledge_points"] = valid_points
        return result

    except (json.JSONDecodeError, KeyError) as e:
        return {
            "error_type": "未知",
            "error_description": "诊断解析失败",
            "weak_knowledge_points": knowledge_points,
            "root_cause": "无法自动诊断",
            "suggestion": "建议复习相关知识点",
            "diagnose_error": str(e)
        }
