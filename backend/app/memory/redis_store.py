"""
学情记忆模块
优先使用 Redis，Redis 不可用时降级为内存存储
"""

import json
import time
import logging
from typing import Dict, List, Optional

logger = logging.getLogger("mathtutor")


class InMemoryStore:
    """内存存储（Redis 不可用时的降级方案）"""

    def __init__(self):
        self._data: Dict[str, dict] = {}

    def _get(self, key: str) -> Optional[str]:
        return self._data.get(key, {}).get("value")

    def _set(self, key: str, value: str):
        self._data[key] = {"value": value}

    def get(self, key: str) -> Optional[str]:
        return self._get(key)

    def set(self, key: str, value: str):
        self._set(key, value)

    def delete(self, key: str):
        self._data.pop(key, None)

    def lpush(self, key: str, value: str):
        if key not in self._data:
            self._data[key] = {"value": []}
        if not isinstance(self._data[key]["value"], list):
            self._data[key]["value"] = []
        self._data[key]["value"].insert(0, value)

    def lrange(self, key: str, start: int, end: int) -> List[str]:
        data = self._data.get(key, {}).get("value", [])
        if not isinstance(data, list):
            return []
        if end == -1:
            return data[start:]
        return data[start:end + 1]

    def ltrim(self, key: str, start: int, end: int):
        if key in self._data and isinstance(self._data[key]["value"], list):
            data = self._data[key]["value"]
            if end == -1:
                self._data[key]["value"] = data[start:]
            else:
                self._data[key]["value"] = data[start:end + 1]

    def keys(self, pattern: str) -> List[str]:
        import fnmatch
        return [k for k in self._data.keys() if fnmatch.fnmatch(k, pattern)]

    def ping(self):
        return True


class MemoryStore:
    """学情记忆存储（自动降级：Redis 优先，不可用时用内存）"""

    def __init__(self):
        self._client = None
        self._use_redis = False

    def _init_client(self):
        """初始化存储客户端"""
        if self._client is not None:
            return

        try:
            import redis
            from ..core.config import settings
            client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD or None,
                decode_responses=True,
                socket_connect_timeout=3,
            )
            client.ping()
            self._client = client
            self._use_redis = True
            logger.info("Redis 连接成功，使用 Redis 存储学情数据")
        except Exception as e:
            logger.warning(f"Redis 连接失败: {e}，降级为内存存储")
            self._client = InMemoryStore()
            self._use_redis = False

    @property
    def client(self):
        if self._client is None:
            self._init_client()
        return self._client

    def _key(self, student_id: str, suffix: str) -> str:
        return f"student:{student_id}:{suffix}"

    # ===== 学生档案 =====

    def get_profile(self, student_id: str) -> dict:
        data = self.client.get(self._key(student_id, "profile"))
        if data:
            return json.loads(data)
        return {
            "student_id": student_id,
            "total_questions": 0,
            "correct_count": 0,
            "created_at": time.time(),
        }

    def update_profile(self, student_id: str, updates: dict):
        profile = self.get_profile(student_id)
        profile.update(updates)
        self.client.set(self._key(student_id, "profile"), json.dumps(profile, ensure_ascii=False))

    # ===== 错题记录 =====

    def add_error(self, student_id: str, error_record: dict):
        error_record["timestamp"] = time.time()
        key = self._key(student_id, "errors")
        self.client.lpush(key, json.dumps(error_record, ensure_ascii=False))
        self.client.ltrim(key, 0, 99)

    def get_errors(self, student_id: str, limit: int = 20) -> List[dict]:
        key = self._key(student_id, "errors")
        records = self.client.lrange(key, 0, limit - 1)
        return [json.loads(r) for r in records]

    # ===== 知识点统计 =====

    def update_knowledge_stats(self, student_id: str, knowledge_point: str, is_correct: bool):
        key = self._key(student_id, f"kp_stats:{knowledge_point}")
        stats = self.client.get(key)
        if stats:
            stats = json.loads(stats)
        else:
            stats = {"total": 0, "correct": 0}

        stats["total"] += 1
        if is_correct:
            stats["correct"] += 1

        self.client.set(key, json.dumps(stats))

    def get_knowledge_stats(self, student_id: str) -> Dict[str, dict]:
        pattern = self._key(student_id, "kp_stats:*")
        keys = self.client.keys(pattern)
        result = {}
        for key in keys:
            kp = key.split(":")[-1]
            data = self.client.get(key)
            if data:
                result[kp] = json.loads(data)
        return result

    def get_weak_points(self, student_id: str, threshold: float = 0.5) -> List[str]:
        stats = self.get_knowledge_stats(student_id)
        weak = []
        for kp, data in stats.items():
            if data["total"] >= 2:
                accuracy = data["correct"] / data["total"]
                if accuracy < threshold:
                    weak.append(kp)
        return weak

    # ===== 会话历史 =====

    def add_session_message(self, student_id: str, role: str, content: str):
        message = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
        }
        key = self._key(student_id, "sessions")
        self.client.lpush(key, json.dumps(message, ensure_ascii=False))
        self.client.ltrim(key, 0, 199)

    def get_session_history(self, student_id: str, limit: int = 50) -> List[dict]:
        key = self._key(student_id, "sessions")
        records = self.client.lrange(key, 0, limit - 1)
        return [json.loads(r) for r in reversed(records)]

    def clear_session(self, student_id: str):
        self.client.delete(self._key(student_id, "sessions"))

    # ===== 学习报告 =====

    def generate_report(self, student_id: str) -> dict:
        profile = self.get_profile(student_id)
        errors = self.get_errors(student_id, limit=50)
        knowledge_stats = self.get_knowledge_stats(student_id)
        weak_points = self.get_weak_points(student_id)

        total = profile.get("total_questions", 0)
        correct = profile.get("correct_count", 0)
        overall_accuracy = correct / total if total > 0 else 0

        kp_accuracy = {}
        for kp, data in knowledge_stats.items():
            kp_accuracy[kp] = {
                "accuracy": data["correct"] / data["total"] if data["total"] > 0 else 0,
                "total": data["total"],
                "correct": data["correct"],
            }

        recent_error_points = {}
        for err in errors[:20]:
            for kp in err.get("knowledge_points", []):
                recent_error_points[kp] = recent_error_points.get(kp, 0) + 1

        return {
            "student_id": student_id,
            "overall_accuracy": round(overall_accuracy, 4),
            "total_questions": total,
            "correct_count": correct,
            "weak_points": weak_points,
            "knowledge_accuracy": kp_accuracy,
            "recent_error_distribution": recent_error_points,
            "total_errors": len(errors),
        }


# 全局单例
memory_store = MemoryStore()
