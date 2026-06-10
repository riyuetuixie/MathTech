"""
Chroma 向量库模块
存储和检索初中数学题目的向量嵌入
"""

import json
import os
from typing import List, Optional
import chromadb
from chromadb.utils import embedding_functions
from ..core.config import settings


class QuestionVectorStore:
    """基于 Chroma 的题库向量存储"""

    def __init__(self, persist_dir: str = None):
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        self._client = None
        self._collection = None
        self._embedding_fn = None

    @property
    def client(self) -> chromadb.ClientAPI:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.persist_dir)
        return self._client

    @property
    def embedding_function(self):
        if self._embedding_fn is None:
            # 使用 Chroma 内置的默认嵌入函数
            self._embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        return self._embedding_fn

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name="math_questions",
                embedding_function=self.embedding_function,
                metadata={"description": "初中数学题库"}
            )
        return self._collection

    def add_questions(self, questions: List[dict]):
        """
        批量添加题目到向量库

        Args:
            questions: 题目列表，每个题目包含 id, question, knowledge_points, difficulty, answer, steps
        """
        ids = []
        documents = []
        metadatas = []

        for q in questions:
            qid = str(q.get("id", ""))
            question_text = q.get("question", "")
            if not qid or not question_text:
                continue

            ids.append(qid)
            documents.append(question_text)
            metadatas.append({
                "knowledge_points": json.dumps(q.get("knowledge_points", []), ensure_ascii=False),
                "difficulty": q.get("difficulty", 3),
                "question_type": q.get("question_type", ""),
                "category": q.get("category", ""),
            })

        if ids:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )

    def search(
        self,
        query: str,
        knowledge_points: List[str] = None,
        difficulty: int = None,
        n_results: int = 5,
    ) -> List[dict]:
        """
        检索相似题目

        Args:
            query: 查询文本
            knowledge_points: 过滤知识点
            difficulty: 过滤难度
            n_results: 返回数量

        Returns:
            检索结果列表
        """
        where_filter = {}
        conditions = []

        if knowledge_points:
            # Chroma 的 where 过滤对 JSON 字符串支持有限，这里用 contains
            for kp in knowledge_points:
                conditions.append({"knowledge_points": {"$contains": kp}})

        if difficulty is not None:
            conditions.append({"difficulty": difficulty})

        if conditions:
            if len(conditions) == 1:
                where_filter = conditions[0]
            else:
                where_filter = {"$and": conditions}

        kwargs = {
            "query_texts": [query],
            "n_results": n_results,
        }
        if where_filter:
            kwargs["where"] = where_filter

        try:
            results = self.collection.query(**kwargs)
        except Exception:
            # 如果过滤失败，不使用过滤条件重新查询
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
            )

        # 格式化结果
        formatted = []
        if results and results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                formatted.append({
                    "id": doc_id,
                    "question": results["documents"][0][i] if results["documents"] else "",
                    "knowledge_points": json.loads(metadata.get("knowledge_points", "[]")),
                    "difficulty": metadata.get("difficulty", 3),
                    "question_type": metadata.get("question_type", ""),
                    "category": metadata.get("category", ""),
                    "distance": results["distances"][0][i] if results.get("distances") else None,
                })

        return formatted

    def load_from_json(self, json_path: str):
        """从 JSON 文件加载题库到向量库"""
        if not os.path.exists(json_path):
            print(f"题库文件不存在: {json_path}")
            return

        with open(json_path, "r", encoding="utf-8") as f:
            questions = json.load(f)

        # 检查是否已有数据
        existing_count = self.collection.count()
        if existing_count >= len(questions):
            print(f"向量库已有 {existing_count} 条数据，跳过导入")
            return

        # 清空旧数据重新导入
        if existing_count > 0:
            self.client.delete_collection("math_questions")
            self._collection = None

        # 分批添加（Chroma 限制）
        batch_size = 100
        for i in range(0, len(questions), batch_size):
            batch = questions[i:i + batch_size]
            self.add_questions(batch)

        print(f"成功导入 {len(questions)} 道题目到向量库")

    def get_stats(self) -> dict:
        """获取向量库统计信息"""
        return {
            "total_questions": self.collection.count(),
            "collection_name": self.collection.name,
        }


# 全局单例
vector_store = QuestionVectorStore()
