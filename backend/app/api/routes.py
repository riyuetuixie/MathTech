"""
FastAPI 路由
提供辅导系统的 REST API 接口
"""

import uuid
import logging
import traceback
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ..agents.graph import tutor_graph, TutorState
from ..agents.solve_agent import guide_student, check_answer, create_solve_agent
from ..agents.diagnose_agent import diagnose_error, create_diagnose_agent
from ..agents.recommend_agent import recommend_questions, create_recommend_agent
from ..memory.redis_store import memory_store
from ..rag.vector_store import vector_store
from ..knowledge.graph import knowledge_graph

logger = logging.getLogger("mathtutor")

router = APIRouter(prefix="/api", tags=["tutor"])


# ===== 请求/响应模型 =====

class AskRequest(BaseModel):
    student_id: Optional[str] = None
    question: str

class AskResponse(BaseModel):
    student_id: str
    response: str
    parsed_info: dict
    session_id: str

class AnswerRequest(BaseModel):
    student_id: str
    question: str
    student_answer: str
    parsed_info: dict
    current_step: int = 1
    hints_given: list = []

class AnswerResponse(BaseModel):
    is_correct: bool
    response: str
    diagnosis: Optional[dict] = None
    recommendations: Optional[dict] = None

class HintRequest(BaseModel):
    student_id: str
    question: str
    parsed_info: dict
    current_step: int
    hints_given: list
    student_input: str = ""

class HintResponse(BaseModel):
    hint: str
    current_step: int
    hints_given: list
    is_complete: bool

class ReportResponse(BaseModel):
    student_id: str
    overall_accuracy: float
    total_questions: int
    correct_count: int
    weak_points: list
    knowledge_accuracy: dict
    recent_error_distribution: dict
    total_errors: int


# ===== 会话存储（内存中，生产环境应使用 Redis） =====

_sessions = {}


# ===== API 端点 =====

@router.post("/tutor/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """提交题目，开始辅导"""
    student_id = request.student_id or str(uuid.uuid4())[:8]
    session_id = str(uuid.uuid4())[:8]

    try:
        # 运行 LangGraph：parse -> solve
        initial_state = {
            "student_id": student_id,
            "question": request.question,
            "parsed_info": {},
            "current_step": 0,
            "hints_given": [],
            "student_answer": "",
            "answer_check": {},
            "diagnosis": {},
            "recommendations": {},
            "is_correct": False,
            "session_history": [],
            "mode": "parse",
            "response": "",
        }

        result = tutor_graph.invoke(initial_state)

        # 保存会话状态
        _sessions[session_id] = {
            "student_id": student_id,
            "state": result,
        }

        return AskResponse(
            student_id=student_id,
            response=result.get("response", "让我来帮你分析这道题。"),
            parsed_info=result.get("parsed_info", {}),
            session_id=session_id,
        )

    except Exception as e:
        logger.error(f"处理题目时出错: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"处理题目时出错：{str(e)}")


@router.post("/tutor/answer", response_model=AnswerResponse)
async def submit_answer(request: AnswerRequest):
    """提交学生答案"""
    try:
        llm = create_solve_agent()
        knowledge_points = request.parsed_info.get("knowledge_points", [])

        # 检查答案
        check_result = check_answer(
            question=request.question,
            knowledge_points=knowledge_points,
            student_answer=request.student_answer,
            llm=llm,
        )

        is_correct = check_result.get("is_correct", False)

        # 更新学生统计
        profile = memory_store.get_profile(request.student_id)
        profile["total_questions"] = profile.get("total_questions", 0) + 1
        if is_correct:
            profile["correct_count"] = profile.get("correct_count", 0) + 1
        memory_store.update_profile(request.student_id, profile)

        # 更新知识点统计
        for kp in knowledge_points:
            memory_store.update_knowledge_stats(request.student_id, kp, is_correct)

        if is_correct:
            response = (
                f"太棒了！你的答案是正确的！\n\n"
                f"解析：{check_result.get('explanation', '')}\n\n"
                f"你在这道题上表现得很好！"
            )

            # 推荐更多题目
            rec_agent = create_recommend_agent()
            weak_points = memory_store.get_weak_points(request.student_id)
            if not weak_points:
                weak_points = knowledge_points
            recommendations = recommend_questions(
                weak_points=weak_points,
                difficulty=request.parsed_info.get("difficulty", 3),
                vector_store=vector_store,
                llm=rec_agent,
            )

            return AnswerResponse(
                is_correct=True,
                response=response,
                recommendations=recommendations,
            )
        else:
            # 错误诊断
            diag_agent = create_diagnose_agent()
            diagnosis = diagnose_error(
                question=request.question,
                knowledge_points=knowledge_points,
                student_answer=request.student_answer,
                correct_answer=check_result.get("correct_answer", ""),
                llm=diag_agent,
            )

            # 记录错题
            memory_store.add_error(request.student_id, {
                "question": request.question,
                "student_answer": request.student_answer,
                "correct_answer": check_result.get("correct_answer", ""),
                "knowledge_points": knowledge_points,
                "error_type": diagnosis.get("error_type", "未知"),
                "weak_knowledge_points": diagnosis.get("weak_knowledge_points", []),
            })

            weak_str = "、".join(diagnosis.get("weak_knowledge_points", []))
            response = (
                f"这个答案不太对哦，不过没关系，我们一起来分析。\n\n"
                f"正确答案：{check_result.get('correct_answer', '待确认')}\n\n"
                f"错误类型：{diagnosis.get('error_type', '未知')}\n"
                f"错误描述：{diagnosis.get('error_description', '')}\n"
                f"薄弱知识点：{weak_str or '无明显薄弱点'}\n"
                f"学习建议：{diagnosis.get('suggestion', '')}\n\n"
                f"让我为你推荐一些练习题来巩固薄弱环节。"
            )

            # 推荐题目
            rec_agent = create_recommend_agent()
            recommendations = recommend_questions(
                weak_points=diagnosis.get("weak_knowledge_points", knowledge_points),
                difficulty=request.parsed_info.get("difficulty", 3),
                vector_store=vector_store,
                llm=rec_agent,
            )

            return AnswerResponse(
                is_correct=False,
                response=response,
                diagnosis=diagnosis,
                recommendations=recommendations,
            )

    except Exception as e:
        logger.error(f"检查答案时出错: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"检查答案时出错：{str(e)}")


@router.post("/tutor/hint", response_model=HintResponse)
async def get_hint(request: HintRequest):
    """请求下一步提示"""
    try:
        llm = create_solve_agent()
        knowledge_points = request.parsed_info.get("knowledge_points", [])

        # 获取会话历史
        session_history = memory_store.get_session_history(request.student_id)

        result = guide_student(
            question=request.question,
            knowledge_points=knowledge_points,
            current_step=request.current_step,
            hints_given=request.hints_given,
            student_input=request.student_input,
            conversation_history=session_history,
            llm=llm,
        )

        return HintResponse(
            hint=result["hint"],
            current_step=result["current_step"],
            hints_given=result["hints_given"],
            is_complete=result["is_complete"],
        )

    except Exception as e:
        logger.error(f"获取提示时出错: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"获取提示时出错：{str(e)}")


@router.get("/student/report/{student_id}", response_model=ReportResponse)
async def get_report(student_id: str):
    """获取学习报告"""
    try:
        report = memory_store.generate_report(student_id)
        return ReportResponse(**report)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成报告时出错：{str(e)}")


@router.get("/student/history/{student_id}")
async def get_history(student_id: str, limit: int = 20):
    """获取错题历史"""
    try:
        errors = memory_store.get_errors(student_id, limit=limit)
        return {"student_id": student_id, "errors": errors, "total": len(errors)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史时出错：{str(e)}")


@router.get("/knowledge/categories")
async def get_categories():
    """获取知识点分类"""
    categories = knowledge_graph.get_all_categories()
    result = {}
    for cat in categories:
        points = knowledge_graph.get_points_by_category(cat)
        result[cat] = points
    return result


@router.get("/knowledge/prerequisites/{knowledge_point}")
async def get_prerequisites(knowledge_point: str):
    """获取知识点前置依赖"""
    prereqs = knowledge_graph.get_all_prerequisites(knowledge_point)
    direct_prereqs = knowledge_graph.get_prerequisites(knowledge_point)
    return {
        "knowledge_point": knowledge_point,
        "direct_prerequisites": direct_prereqs,
        "all_prerequisites": list(prereqs),
    }
