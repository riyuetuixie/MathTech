import os
from dotenv import load_dotenv

# 从项目根目录加载 .env 文件
_env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), ".env")
load_dotenv(_env_path)


class Settings:
    # LLM
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    # Redis
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_DB: int = int(os.getenv("REDIS_DB", "0"))
    REDIS_PASSWORD: str = os.getenv("REDIS_PASSWORD", "")

    # Chroma
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")

    # App
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"

    # Nacos
    NACOS_ENABLED: bool = os.getenv("NACOS_ENABLED", "false").lower() == "true"
    NACOS_SERVER_ADDRESSES: str = os.getenv("NACOS_SERVER_ADDRESSES", "127.0.0.1:8848")
    NACOS_NAMESPACE: str = os.getenv("NACOS_NAMESPACE", "")
    NACOS_GROUP: str = os.getenv("NACOS_GROUP", "DEFAULT_GROUP")
    NACOS_SERVICE_NAME: str = os.getenv("NACOS_SERVICE_NAME", "mathtutor-agent")
    NACOS_CLUSTER_NAME: str = os.getenv("NACOS_CLUSTER_NAME", "DEFAULT")
    NACOS_WEIGHT: float = float(os.getenv("NACOS_WEIGHT", "1.0"))
    NACOS_USERNAME: str = os.getenv("NACOS_USERNAME", "")
    NACOS_PASSWORD: str = os.getenv("NACOS_PASSWORD", "")


settings = Settings()
