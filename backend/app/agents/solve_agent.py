"""
解题引导 Agent
苏格拉底式引导，分步骤引导学生解题，不直接给出答案
"""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_deepseek import ChatDeepSeek
from ..core.config import settings
from ..knowledge.graph import knowledge_graph


SOLVE_SYSTEM_PROMPT = """你是一位经验丰富的初中数学老师，采用苏格拉底式教学法引导学生解题。

核心原则：
1. **绝不直接给出答案**，通过提问引导学生自己思考
2. 每次只给出一个步骤的提示或引导
3. 根据学生的回答调整引导策略
4. 鼓励学生，即使答错也要肯定其思考过程

引导策略：
- 如果学生刚开始解题：先确认学生是否理解题意，引导识别已知条件和求解目标
- 如果学生卡住：提示相关知识点或公式，但不直接给出计算过程
- 如果学生走错方向：温和地指出问题，引导其重新思考
- 如果学生接近答案：鼓励其继续，给出最小提示

当前题目信息：
- 题目：{question}
- 涉及知识点：{knowledge_points}
- 当前引导步骤：{current_step}/5
- 已给出的提示：{hints_given}

知识点参考信息：
{knowledge_info}

请给出下一步的引导（一个提示或一个问题），帮助学生继续思考。"""


def create_solve_agent():
    """创建解题引导 Agent"""
    llm = ChatDeepSeek(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
        model=settings.DEEPSEEK_MODEL,
        temperature=0.7,
    )
    return llm


def _get_knowledge_info(knowledge_points: list) -> str:
    """获取知识点参考信息"""
    info_lines = []
    for kp in knowledge_points:
        info = knowledge_graph.get_knowledge_info(kp)
        if info:
            prereqs = knowledge_graph.get_prerequisites(kp)
            info_lines.append(
                f"- {kp}：{info['description']}（前置知识：{', '.join(prereqs) if prereqs else '无'}）"
            )
    return "\n".join(info_lines) if info_lines else "无"


def guide_student(
    question: str,
    knowledge_points: list,
    current_step: int,
    hints_given: list,
    student_input: str = "",
    conversation_history: list = None,
    llm=None,
) -> dict:
    """
    引导学生解题

    Args:
        question: 题目文本
        knowledge_points: 涉及的知识点
        current_step: 当前引导步骤
        hints_given: 已给出的提示列表
        student_input: 学生的最新输入
        conversation_history: 对话历史
        llm: LLM 实例

    Returns:
        引导结果字典
    """
    if llm is None:
        llm = create_solve_agent()

    knowledge_info = _get_knowledge_info(knowledge_points)
    system_prompt = SOLVE_SYSTEM_PROMPT.format(
        question=question,
        knowledge_points=", ".join(knowledge_points) if knowledge_points else "待识别",
        current_step=current_step,
        hints_given="\n".join(f"  步骤{i+1}: {h}" for i, h in enumerate(hints_given)) if hints_given else "暂无",
        knowledge_info=knowledge_info,
    )

    messages = [SystemMessage(content=system_prompt)]

    # 添加对话历史
    if conversation_history:
        for msg in conversation_history:
            if msg.get("role") == "student":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg.get("role") == "teacher":
                messages.append(AIMessage(content=msg["content"]))

    # 添加学生当前输入
    if student_input:
        messages.append(HumanMessage(content=f"学生的回答：{student_input}"))
    else:
        messages.append(HumanMessage(content="学生刚开始看这道题，请给出第一步引导。"))

    response = llm.invoke(messages)

    new_hint = response.content
    new_step = current_step + 1
    updated_hints = hints_given + [new_hint]

    return {
        "hint": new_hint,
        "current_step": new_step,
        "hints_given": updated_hints,
        "is_complete": new_step >= 5,  # 最多5步引导
    }


def check_answer(
    question: str,
    knowledge_points: list,
    student_answer: str,
    llm=None,
) -> dict:
    """
    检查学生答案是否正确

    Args:
        question: 题目文本
        knowledge_points: 涉及的知识点
        student_answer: 学生答案
        llm: LLM 实例

    Returns:
        检查结果字典
    """
    if llm is None:
        llm = create_solve_agent()

    check_prompt = f"""你是一位初中数学老师，需要判断学生的答案是否正确。

题目：{question}
涉及知识点：{', '.join(knowledge_points) if knowledge_points else '待识别'}
学生答案：{student_answer}

请判断学生答案是否正确，并以JSON格式输出：
{{
    "is_correct": true/false,
    "correct_answer": "正确答案",
    "explanation": "简要说明为什么对/错"
}}

只输出JSON，不要输出其他内容。"""

    response = llm.invoke([HumanMessage(content=check_prompt)])

    try:
        import json
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        result = json.loads(content.strip())
        return result
    except Exception:
        return {
            "is_correct": False,
            "correct_answer": "无法判断",
            "explanation": "答案解析失败，请老师确认"
        }
