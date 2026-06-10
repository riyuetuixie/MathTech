"""
初中数学知识图谱模块
将初中数学知识点组织为图结构，支持依赖关系查询和知识点推荐
"""

from collections import defaultdict
from typing import Dict, List, Set, Optional


class KnowledgeGraph:
    """初中数学知识图谱"""

    def __init__(self):
        self.nodes: Dict[str, dict] = {}  # 知识点节点
        self.edges: Dict[str, List[str]] = defaultdict(list)  # 依赖关系: 知识点 -> 前置知识点
        self.reverse_edges: Dict[str, List[str]] = defaultdict(list)  # 反向依赖: 知识点 -> 后续知识点
        self._build_graph()

    def _build_graph(self):
        """构建初中数学知识图谱"""
        # 定义知识点及其分类
        knowledge_points = {
            # === 代数 ===
            "有理数": {"category": "代数", "grade": 7, "difficulty": 1,
                      "description": "正数、负数、零的概念及运算"},
            "有理数运算": {"category": "代数", "grade": 7, "difficulty": 2,
                         "description": "有理数的加减乘除和乘方运算"},
            "整式": {"category": "代数", "grade": 7, "difficulty": 2,
                    "description": "单项式和多项式的概念及运算"},
            "整式加减": {"category": "代数", "grade": 7, "difficulty": 2,
                       "description": "合并同类项、去括号"},
            "一元一次方程": {"category": "代数", "grade": 7, "difficulty": 3,
                          "description": "一元一次方程的解法和应用"},
            "二元一次方程组": {"category": "代数", "grade": 8, "difficulty": 3,
                           "description": "二元一次方程组的解法（代入法、加减法）"},
            "不等式": {"category": "代数", "grade": 7, "difficulty": 3,
                      "description": "一元一次不等式及其解集"},
            "不等式组": {"category": "代数", "grade": 7, "difficulty": 3,
                       "description": "一元一次不等式组"},
            "因式分解": {"category": "代数", "grade": 8, "difficulty": 3,
                       "description": "提公因式法、公式法、十字相乘法"},
            "分式": {"category": "代数", "grade": 8, "difficulty": 3,
                    "description": "分式的概念、运算和分式方程"},
            "一元二次方程": {"category": "代数", "grade": 9, "difficulty": 4,
                          "description": "一元二次方程的解法（配方法、公式法、因式分解法）"},
            "二次根式": {"category": "代数", "grade": 9, "difficulty": 3,
                       "description": "二次根式的概念和运算"},

            # === 几何 ===
            "线与角": {"category": "几何", "grade": 7, "difficulty": 1,
                     "description": "线段、射线、直线、角的概念和性质"},
            "相交线与平行线": {"category": "几何", "grade": 7, "difficulty": 2,
                           "description": "对顶角、邻补角、平行线的性质和判定"},
            "三角形基础": {"category": "几何", "grade": 7, "difficulty": 2,
                         "description": "三角形的分类、内角和、外角"},
            "全等三角形": {"category": "几何", "grade": 8, "difficulty": 3,
                         "description": "全等三角形的判定（SSS/SAS/ASA/AAS/HL）"},
            "等腰三角形": {"category": "几何", "grade": 8, "difficulty": 3,
                         "description": "等腰三角形的性质和判定"},
            "勾股定理": {"category": "几何", "grade": 8, "difficulty": 3,
                       "description": "勾股定理及其逆定理"},
            "相似三角形": {"category": "几何", "grade": 9, "difficulty": 4,
                         "description": "相似三角形的判定和性质"},
            "四边形": {"category": "几何", "grade": 8, "difficulty": 3,
                     "description": "平行四边形、矩形、菱形、正方形"},
            "圆": {"category": "几何", "grade": 9, "difficulty": 4,
                  "description": "圆的性质、弧长、扇形面积"},
            "锐角三角函数": {"category": "几何", "grade": 9, "difficulty": 4,
                          "description": "正弦、余弦、正切及解直角三角形"},

            # === 函数 ===
            "平面直角坐标系": {"category": "函数", "grade": 7, "difficulty": 2,
                           "description": "坐标系的建立和点的坐标"},
            "一次函数": {"category": "函数", "grade": 8, "difficulty": 3,
                       "description": "一次函数的图像和性质"},
            "反比例函数": {"category": "函数", "grade": 8, "difficulty": 3,
                         "description": "反比例函数的图像和性质"},
            "二次函数": {"category": "函数", "grade": 9, "difficulty": 4,
                       "description": "二次函数的图像、性质和应用"},

            # === 概率统计 ===
            "数据的收集与整理": {"category": "概率统计", "grade": 7, "difficulty": 1,
                             "description": "统计图表、平均数、中位数、众数"},
            "数据的分析": {"category": "概率统计", "grade": 8, "difficulty": 2,
                         "description": "方差、标准差、频数分布"},
            "概率初步": {"category": "概率统计", "grade": 9, "difficulty": 2,
                       "description": "随机事件、概率的计算"},
        }

        # 定义依赖关系（知识点 -> 需要先掌握的知识点）
        dependencies = {
            "有理数运算": ["有理数"],
            "整式": ["有理数运算"],
            "整式加减": ["整式"],
            "一元一次方程": ["整式加减", "有理数运算"],
            "二元一次方程组": ["一元一次方程"],
            "不等式": ["一元一次方程"],
            "不等式组": ["不等式"],
            "因式分解": ["整式加减"],
            "分式": ["因式分解", "整式加减"],
            "一元二次方程": ["因式分解", "一元一次方程"],
            "二次根式": ["有理数运算"],

            "相交线与平行线": ["线与角"],
            "三角形基础": ["相交线与平行线"],
            "全等三角形": ["三角形基础"],
            "等腰三角形": ["全等三角形"],
            "勾股定理": ["三角形基础"],
            "相似三角形": ["全等三角形"],
            "四边形": ["全等三角形", "平行线"],
            "圆": ["相似三角形", "勾股定理"],
            "锐角三角函数": ["勾股定理", "相似三角形"],

            "平面直角坐标系": ["有理数"],
            "一次函数": ["平面直角坐标系", "一元一次方程"],
            "反比例函数": ["平面直角坐标系", "分式"],
            "二次函数": ["一次函数", "一元二次方程"],

            "数据的分析": ["数据的收集与整理"],
            "概率初步": ["数据的分析"],
        }

        # 添加节点
        for name, info in knowledge_points.items():
            self.nodes[name] = info

        # 添加边
        for name, deps in dependencies.items():
            for dep in deps:
                if dep in self.nodes:
                    self.edges[name].append(dep)
                    self.reverse_edges[dep].append(name)

    def get_prerequisites(self, knowledge_point: str) -> List[str]:
        """获取某个知识点的所有前置知识点（直接依赖）"""
        return self.edges.get(knowledge_point, [])

    def get_all_prerequisites(self, knowledge_point: str) -> Set[str]:
        """获取某个知识点的所有前置知识点（递归依赖）"""
        result = set()
        to_visit = list(self.edges.get(knowledge_point, []))
        while to_visit:
            kp = to_visit.pop()
            if kp not in result:
                result.add(kp)
                to_visit.extend(self.edges.get(kp, []))
        return result

    def get_dependents(self, knowledge_point: str) -> List[str]:
        """获取依赖某个知识点的后续知识点"""
        return self.reverse_edges.get(knowledge_point, [])

    def get_weak_prerequisites(self, weak_points: List[str]) -> List[str]:
        """根据薄弱知识点，找到需要补强的基础知识点"""
        all_prereqs = set()
        for wp in weak_points:
            all_prereqs.update(self.get_all_prerequisites(wp))
        # 只保留直接前置且也是薄弱的
        result = []
        for wp in weak_points:
            for prereq in self.edges.get(wp, []):
                if prereq in all_prereqs:
                    result.append(prereq)
        return list(set(result))

    def get_related_points(self, knowledge_point: str) -> List[str]:
        """获取与某个知识点相关的知识点（前置+后续+同级）"""
        related = set()
        related.update(self.get_prerequisites(knowledge_point))
        related.update(self.get_dependents(knowledge_point))
        # 同级：共享前置知识点的
        for prereq in self.get_prerequisites(knowledge_point):
            related.update(self.get_dependents(prereq))
        related.discard(knowledge_point)
        return list(related)

    def get_knowledge_info(self, knowledge_point: str) -> Optional[dict]:
        """获取知识点详细信息"""
        return self.nodes.get(knowledge_point)

    def get_all_categories(self) -> List[str]:
        """获取所有知识分类"""
        return list(set(info["category"] for info in self.nodes.values()))

    def get_points_by_category(self, category: str) -> List[str]:
        """获取某个分类下的所有知识点"""
        return [name for name, info in self.nodes.items() if info["category"] == category]

    def get_points_by_grade(self, grade: int) -> List[str]:
        """获取某个年级的所有知识点"""
        return [name for name, info in self.nodes.items() if info["grade"] == grade]

    def search_points(self, keyword: str) -> List[str]:
        """根据关键词搜索知识点"""
        keyword = keyword.lower()
        results = []
        for name, info in self.nodes.items():
            if keyword in name.lower() or keyword in info["description"].lower():
                results.append(name)
        return results


# 全局单例
knowledge_graph = KnowledgeGraph()
