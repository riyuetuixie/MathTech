"""
初始化题库数据到 Chroma 向量库
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from app.rag.vector_store import vector_store

data_path = os.path.join(os.path.dirname(__file__), "data", "question_bank.json")
vector_store.load_from_json(data_path)
print(f"向量库统计: {vector_store.get_stats()}")
