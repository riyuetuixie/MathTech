"""
Nacos 服务注册模块
将 MathTutor Agent 注册到 Nacos 服务发现
使用 nacos-sdk-python v3.x 异步 API
"""

import asyncio
import logging
import os
import socket
import threading

try:
    from v2.nacos import NacosNamingService, ClientConfig, RegisterInstanceParam, DeregisterInstanceParam
    _NACOS_SDK_AVAILABLE = True
except ImportError:
    _NACOS_SDK_AVAILABLE = False

logger = logging.getLogger("mathtutor")


def get_local_ip() -> str:
    """获取本机局域网 IP"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _run_nacos_register(settings_dict: dict, ip: str, port: int):
    """在独立线程的事件循环中执行 Nacos 注册"""
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        client_config = ClientConfig(
            server_addresses=settings_dict["server_addresses"],
            namespace_id=settings_dict.get("namespace", ""),
            username=settings_dict.get("username") or None,
            password=settings_dict.get("password") or None,
            log_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "logs", "nacos"),
        )

        logger.info(f"正在连接 Nacos: {settings_dict['server_addresses']} ...")

        naming_service = loop.run_until_complete(
            NacosNamingService.create_naming_service(client_config)
        )

        param = RegisterInstanceParam(
            ip=ip,
            port=port,
            weight=settings_dict.get("weight", 1.0),
            enabled=True,
            healthy=True,
            cluster_name=settings_dict.get("cluster_name", "DEFAULT"),
            service_name=settings_dict["service_name"],
            group_name=settings_dict.get("group", "DEFAULT_GROUP"),
            ephemeral=True,
            metadata={
                "version": "1.0.0",
                "framework": "fastapi",
                "description": "初中数学个性化辅导系统",
            },
        )

        loop.run_until_complete(naming_service.register_instance(param))
        logger.info(
            f"Nacos 注册成功: {settings_dict['service_name']} -> {ip}:{port} "
            f"(group={settings_dict.get('group', 'DEFAULT_GROUP')}, nacos={settings_dict['server_addresses']})"
        )

        # 保持事件循环运行，维持 gRPC 心跳
        loop.run_forever()

    except Exception as e:
        logger.error(f"Nacos 注册失败: {e}")


class NacosRegistry:
    """Nacos 服务注册器"""

    def __init__(self):
        self._registered = False
        self._ip = get_local_ip()
        self._thread = None

    def register(self, port: int = 8000):
        """注册服务到 Nacos（在后台线程中执行，不阻塞主线程）"""
        from .config import settings

        if not settings.NACOS_ENABLED:
            logger.info("Nacos 注册未启用（NACOS_ENABLED=false）")
            return

        if not _NACOS_SDK_AVAILABLE:
            logger.warning("nacos-sdk-python 未安装，跳过 Nacos 注册。安装命令: pip install nacos-sdk-python")
            return

        settings_dict = {
            "server_addresses": settings.NACOS_SERVER_ADDRESSES,
            "namespace": settings.NACOS_NAMESPACE,
            "group": settings.NACOS_GROUP,
            "service_name": settings.NACOS_SERVICE_NAME,
            "cluster_name": settings.NACOS_CLUSTER_NAME,
            "weight": settings.NACOS_WEIGHT,
            "username": settings.NACOS_USERNAME,
            "password": settings.NACOS_PASSWORD,
        }

        self._thread = threading.Thread(
            target=_run_nacos_register,
            args=(settings_dict, self._ip, port),
            daemon=True,
            name="nacos-register",
        )
        self._thread.start()
        self._registered = True
        logger.info(f"Nacos 注册线程已启动: {settings.NACOS_SERVER_ADDRESSES}")

    async def deregister(self, port: int = 8000):
        """从 Nacos 注销服务"""
        if not self._registered:
            return
        logger.info("Nacos 服务注销（临时实例将自动过期）")


# 全局单例
nacos_registry = NacosRegistry()
