"""
MathTutor Agent - 初中数学个性化辅导系统
FastAPI 主入口
"""

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .api.routes import router
from .core.config import settings
from .core.nacos_registry import nacos_registry
from .rag.vector_store import vector_store
from .knowledge.graph import knowledge_graph

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("mathtutor")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时：初始化向量库
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "question_bank.json")
    if os.path.exists(data_path):
        try:
            vector_store.load_from_json(data_path)
            logger.info(f"题库加载完成: {vector_store.get_stats()}")
        except Exception as e:
            logger.error(f"题库加载失败: {e}")

    # 检查 Redis 连接（非阻塞）
    import threading
    def _check_redis():
        try:
            from .memory.redis_store import memory_store
            memory_store.client.ping()
            logger.info("Redis 连接成功")
        except Exception as e:
            logger.warning(f"Redis 连接失败: {e}，学情记忆功能将不可用")
    threading.Thread(target=_check_redis, daemon=True).start()

    # 检查 LLM 配置
    if not settings.DEEPSEEK_API_KEY or settings.DEEPSEEK_API_KEY == "your_deepseek_api_key_here":
        logger.warning("DEEPSEEK_API_KEY 未配置！请在 .env 文件中设置有效的 API Key")
    else:
        logger.info(f"DeepSeek API 已配置 (模型: {settings.DEEPSEEK_MODEL})")

    logger.info(f"MathTutor Agent 启动成功！访问 http://{settings.APP_HOST}:{settings.APP_PORT}")

    # 注册到 Nacos（非阻塞，后台执行）
    nacos_registry.register(port=settings.APP_PORT)

    yield

    # 从 Nacos 注销
    await nacos_registry.deregister(port=settings.APP_PORT)

    logger.info("MathTutor Agent 关闭")


app = FastAPI(
    title="MathTutor Agent",
    description="初中数学个性化辅导系统 - 基于LangGraph多Agent架构",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router)

# 静态文件（前端页面）
frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")


@app.get("/")
async def root():
    """根路径返回前端页面"""
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "MathTutor Agent API", "docs": "/docs"}


@app.get("/api/health")
async def health_check():
    """健康检查接口，用于排查配置问题"""
    checks = {}

    # 检查 LLM 配置
    api_key = settings.DEEPSEEK_API_KEY
    checks["llm"] = {
        "configured": bool(api_key and api_key != "your_deepseek_api_key_here"),
        "model": settings.DEEPSEEK_MODEL,
        "base_url": settings.DEEPSEEK_BASE_URL,
    }

    # 检查 Redis
    try:
        from .memory.redis_store import memory_store
        memory_store.client.ping()
        checks["redis"] = {"status": "connected"}
    except Exception as e:
        checks["redis"] = {"status": "disconnected", "error": str(e)}

    # 检查向量库
    try:
        stats = vector_store.get_stats()
        checks["vector_store"] = {"status": "ok", "total_questions": stats["total_questions"]}
    except Exception as e:
        checks["vector_store"] = {"status": "error", "error": str(e)}

    # 检查知识图谱
    checks["knowledge_graph"] = {
        "total_points": len(knowledge_graph.nodes) if hasattr(knowledge_graph, 'nodes') else 0,
    }

    # 检查 Nacos
    checks["nacos"] = {
        "enabled": settings.NACOS_ENABLED,
        "server": settings.NACOS_SERVER_ADDRESSES,
        "service_name": settings.NACOS_SERVICE_NAME,
        "registered": nacos_registry._registered,
    }

    all_ok = (
        checks["llm"]["configured"]
        and checks["redis"]["status"] == "connected"
        and checks["vector_store"]["status"] == "ok"
    )

    return {
        "status": "ok" if all_ok else "degraded",
        "checks": checks,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.DEBUG,
    )
