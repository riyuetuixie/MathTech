"""
LangGraph 多 Agent 编排
将题目解析、解题引导、错误诊断、推题四个 Agent 编排为状态机
"""

from typing import TypedDict, List, Optional, Annotated
import operator
from langgraph.graph import StateGraph, END

from .parse_agent import parse_question, create_parse_agent
from .solve_agent import guide_student, check_answer, create_solve_agent
from .diagnose_agent import diagnose_error, create_diagnose_agent
from .recommend_agent import recommend_questions, create_recommend_agent
from ..memory.redis_store import memory_store
from ..rag.vector_store import vector_store


class TutorState(TypedDict):
    """辅导系统状态"""
    student_id: str
    question: str                          # 原始题目
    parsed_info: dict                      # 解析结果
    current_step: int                      # 当前引导步骤
    hints_given: List[str]                 # 已给出的提示
    student_answer: str                    # 学生答案
    answer_check: dict                     # 答案检查结果
    diagnosis: dict                        # 诊断结果
    recommendations: dict                  # 推荐题目
    is_correct: bool                       # 是否正确
    session_history: List[dict]            # 会话历史
    mode: str                              # 当前模式: parse/solve/check/diagnose/recommend
    response: str                          # 当前响应文本


def parse_node(state: TutorState) -> dict:
    """题目解析节点"""
    llm = create_parse_agent()
    parsed = parse_question(state["question"], llm=llm)

    # 记录到会话历史
    memory_store.add_session_message(
        state["student_id"], "student",
        f"我遇到了一道题：{state['question']}"
    )

    # 构建响应
    kp_str = "、".join(parsed.get("knowledge_points", []))
    q_type = parsed.get("question_type", "未知")
    difficulty = parsed.get("difficulty", 3)

    response = (
        f"我来帮你分析这道题。\n\n"
        f"这道题涉及的知识点：{kp_str or '待进一步分析'}\n"
        f"题型：{q_type}\n"
        f"难度等级：{'⭐' * difficulty}\n\n"
        f"让我们一步步来解决这道题。首先，你能告诉我你从题目中看到了哪些已知条件吗？"
    )

    memory_store.add_session_message(
        state["student_id"], "teacher", response
    )

    return {
        "parsed_info": parsed,
        "current_step": 1,
        "hints_given": [],
        "mode": "solve",
        "response": response,
    }


def solve_node(state: TutorState) -> dict:
    """解题引导节点"""
    llm = create_solve_agent()
    knowledge_points = state.get("parsed_info", {}).get("knowledge_points", [])

    result = guide_student(
        question=state["question"],
        knowledge_points=knowledge_points,
        current_step=state.get("current_step", 1),
        hints_given=state.get("hints_given", []),
        student_input=state.get("student_answer", ""),
        conversation_history=state.get("session_history", []),
        llm=llm,
    )

    # 记录到会话历史
    if state.get("student_answer"):
        memory_store.add_session_message(
            state["student_id"], "student", state["student_answer"]
        )
    memory_store.add_session_message(
        state["student_id"], "teacher", result["hint"]
    )

    return {
        "current_step": result["current_step"],
        "hints_given": result["hints_given"],
        "mode": "solve",  # 继续引导模式
        "response": result["hint"],
    }


def check_node(state: TutorState) -> dict:
    """答案检查节点"""
    llm = create_solve_agent()
    knowledge_points = state.get("parsed_info", {}).get("knowledge_points", [])

    result = check_answer(
        question=state["question"],
        knowledge_points=knowledge_points,
        student_answer=state["student_answer"],
        llm=llm,
    )

    is_correct = result.get("is_correct", False)

    # 更新学生统计
    profile = memory_store.get_profile(state["student_id"])
    profile["total_questions"] = profile.get("total_questions", 0) + 1
    if is_correct:
        profile["correct_count"] = profile.get("correct_count", 0) + 1
    memory_store.update_profile(state["student_id"], profile)

    # 更新知识点统计
    for kp in knowledge_points:
        memory_store.update_knowledge_stats(state["student_id"], kp, is_correct)

    # 记录学生答案
    memory_store.add_session_message(
        state["student_id"], "student", f"我的答案是：{state['student_answer']}"
    )

    if is_correct:
        response = (
            f"太棒了！你的答案是正确的！🎉\n\n"
            f"解析：{result.get('explanation', '')}\n\n"
            f"你在这道题上表现得很好，继续保持！"
        )
        memory_store.add_session_message(
            state["student_id"], "teacher", response
        )
        return {
            "is_correct": True,
            "answer_check": result,
            "mode": "recommend",
            "response": response,
        }
    else:
        response = (
            f"这个答案不太对哦，不过没关系，我们一起来分析一下。\n\n"
            f"正确答案是：{result.get('correct_answer', '待确认')}\n"
            f"让我来帮你分析一下问题出在哪里..."
        )
        memory_store.add_session_message(
            state["student_id"], "teacher", response
        )
        return {
            "is_correct": False,
            "answer_check": result,
            "mode": "diagnose",
            "response": response,
        }


def diagnose_node(state: TutorState) -> dict:
    """错误诊断节点"""
    llm = create_diagnose_agent()
    knowledge_points = state.get("parsed_info", {}).get("knowledge_points", [])
    correct_answer = state.get("answer_check", {}).get("correct_answer", "")

    result = diagnose_error(
        question=state["question"],
        knowledge_points=knowledge_points,
        student_answer=state["student_answer"],
        correct_answer=correct_answer,
        llm=llm,
    )

    # 记录错题
    memory_store.add_error(state["student_id"], {
        "question": state["question"],
        "student_answer": state["student_answer"],
        "correct_answer": correct_answer,
        "knowledge_points": knowledge_points,
        "error_type": result.get("error_type", "未知"),
        "weak_knowledge_points": result.get("weak_knowledge_points", []),
    })

    weak_str = "、".join(result.get("weak_knowledge_points", []))
    response = (
        f"错误分析结果：\n\n"
        f"错误类型：{result.get('error_type', '未知')}\n"
        f"错误描述：{result.get('error_description', '')}\n"
        f"薄弱知识点：{weak_str or '无明显薄弱点'}\n"
        f"根本原因：{result.get('root_cause', '')}\n\n"
        f"学习建议：{result.get('suggestion', '')}\n\n"
        f"我为你推荐一些练习题来巩固薄弱环节。"
    )

    memory_store.add_session_message(
        state["student_id"], "teacher", response
    )

    return {
        "diagnosis": result,
        "mode": "recommend",
        "response": response,
    }


def recommend_node(state: TutorState) -> dict:
    """推题节点"""
    llm = create_recommend_agent()

    # 获取薄弱知识点
    weak_points = []
    if state.get("diagnosis"):
        weak_points = state["diagnosis"].get("weak_knowledge_points", [])
    if not weak_points:
        weak_points = memory_store.get_weak_points(state["student_id"])
    if not weak_points:
        weak_points = state.get("parsed_info", {}).get("knowledge_points", [])

    difficulty = state.get("parsed_info", {}).get("difficulty", 3)

    result = recommend_questions(
        weak_points=weak_points,
        difficulty=difficulty,
        vector_store=vector_store,
        llm=llm,
    )

    # 格式化推荐题目
    recs = []
    for r in result.get("rag_recommendations", []):
        recs.append(f"📌 {r.get('question', '')}（难度：{'⭐' * r.get('difficulty', 3)}）")
    for r in result.get("generated_recommendations", []):
        recs.append(f"📌 {r.get('question', '')}（难度：{'⭐' * r.get('difficulty', 3)}）")

    if recs:
        response = "为你推荐以下练习题：\n\n" + "\n".join(recs)
    else:
        response = "暂时没有找到合适的推荐题目，你可以继续提问其他题目。"

    memory_store.add_session_message(
        state["student_id"], "teacher", response
    )

    return {
        "recommendations": result,
        "mode": "complete",
        "response": response,
    }


def route_after_check(state: TutorState) -> str:
    """答案检查后的路由"""
    if state.get("is_correct", False):
        return "recommend"
    return "diagnose"


def route_mode(state: TutorState) -> str:
    """根据当前模式路由"""
    mode = state.get("mode", "parse")
    if mode == "parse":
        return "parse"
    elif mode == "solve":
        return "solve"
    elif mode == "check":
        return "check"
    elif mode == "diagnose":
        return "diagnose"
    elif mode == "recommend":
        return "recommend"
    return END


def build_tutor_graph() -> StateGraph:
    """构建辅导系统 LangGraph"""
    graph = StateGraph(TutorState)

    # 添加节点
    graph.add_node("parse", parse_node)
    graph.add_node("solve", solve_node)
    graph.add_node("check", check_node)
    graph.add_node("diagnose", diagnose_node)
    graph.add_node("recommend", recommend_node)

    # 设置入口
    graph.set_entry_point("parse")

    # 添加边
    graph.add_edge("parse", "solve")
    graph.add_edge("solve", END)  # solve 后暂停等待学生输入

    # check 后根据正确性路由
    graph.add_conditional_edges("check", route_after_check, {
        "diagnose": "diagnose",
        "recommend": "recommend",
    })

    graph.add_edge("diagnose", "recommend")
    graph.add_edge("recommend", END)

    return graph.compile()


# 全局编译后的图
tutor_graph = build_tutor_graph()
