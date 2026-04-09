"""
JS-divergence 漂移检测引擎
使用 Jensen-Shannon divergence 检测门诊主诉词频分布的语义漂移
支持滑动窗口基线更新和多时间粒度
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from collections import Counter
from datetime import datetime, timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os


class ProbabilityDistribution:
    """概率分布"""

    def __init__(self, vector: np.ndarray, vocabulary: List[str]):
        """
        初始化概率分布

        Args:
            vector: 归一化后的概率向量
            vocabulary: 词汇表
        """
        self.vector = vector
        self.vocabulary = vocabulary
        self._dict = None

    def to_dict(self) -> Dict[str, float]:
        """转换为字典格式"""
        if self._dict is None:
            self._dict = {
                word: float(prob)
                for word, prob in zip(self.vocabulary, self.vector)
                if prob > 0
            }
        return self._dict

    def __getitem__(self, word: str) -> float:
        """获取词的 probability"""
        if word in self.vocabulary:
            idx = self.vocabulary.index(word)
            return float(self.vector[idx])
        return 0.0


def normalize_to_probability(vector: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    """
    将向量归一化为概率分布

    Args:
        vector: 输入向量（词频或 TF-IDF 向量）
        epsilon: 平滑因子，防止零除

    Returns:
        归一化后的概率向量
    """
    vector = np.array(vector, dtype=np.float64)
    sum_val = np.sum(vector)

    if sum_val > 0:
        return vector / sum_val
    else:
        # 全零向量，返回均匀分布
        n = len(vector)
        return np.ones(n) / n if n > 0 else np.array([])


def kl_divergence(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    计算 KL-divergence: KL(P||Q)

    Args:
        p: 目标分布 P
        q: 参考分布 Q
        epsilon: 平滑因子

    Returns:
        KL-divergence 值
    """
    p = np.array(p, dtype=np.float64)
    q = np.array(q, dtype=np.float64)

    # 确保长度一致
    min_len = min(len(p), len(q))
    p = p[:min_len]
    q = q[:min_len]

    # 平滑处理
    p = p + epsilon
    q = q + epsilon

    # 归一化
    p = p / np.sum(p)
    q = q / np.sum(q)

    # 计算 KL divergence
    # KL(P||Q) = sum(P[i] * log(P[i] / Q[i]))
    mask = (p > 0) & (q > 0)
    if np.sum(mask) == 0:
        return 0.0

    return np.sum(p[mask] * np.log(p[mask] / q[mask]))


def js_divergence(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    计算 Jensen-Shannon divergence

    JS(P||Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
    其中 M = 0.5 * (P + Q)

    Args:
        p: 分布 P
        q: 分布 Q
        epsilon: 平滑因子

    Returns:
        JS-divergence 值 (范围 [0, 1])
    """
    p = np.array(p, dtype=np.float64)
    q = np.array(q, dtype=np.float64)

    # 确保长度一致
    min_len = min(len(p), len(q))
    p = p[:min_len]
    q = q[:min_len]

    # 计算混合分布 M
    m = 0.5 * (p + q)

    # 平滑处理
    p = p + epsilon
    q = q + epsilon
    m = m + epsilon

    # 归一化
    p = p / np.sum(p)
    q = q / np.sum(q)
    m = m / np.sum(m)

    # 计算 JS divergence
    kl_pm = kl_divergence(p, m, epsilon)
    kl_qm = kl_divergence(q, m, epsilon)

    js = 0.5 * kl_pm + 0.5 * kl_qm

    # 归一化到 [0, 1] 范围（JS divergence 最大值为 log(2) ≈ 0.693）
    return js / np.log(2)


class BaselineManager:
    """基线管理器 - 使用滑动窗口维护历史分布"""

    def __init__(self, window_size: int = 30):
        """
        初始化基线管理器

        Args:
            window_size: 滑动窗口大小（天数）
        """
        self.window_size = window_size
        self.baseline_history: List[Tuple[datetime, np.ndarray]] = []
        self.current_baseline: Optional[np.ndarray] = None

    def add_distribution(self, date: datetime, distribution: np.ndarray) -> None:
        """
        添加一个时期的分布

        Args:
            date: 日期
            distribution: 概率分布向量
        """
        self.baseline_history.append((date, distribution.copy()))
        self._update_baseline()

    def _update_baseline(self) -> None:
        """根据滑动窗口更新基线"""
        # 保留最近 window_size 个分布
        if len(self.baseline_history) > self.window_size:
            self.baseline_history = self.baseline_history[-self.window_size:]

        # 计算平均基线
        if self.baseline_history:
            distributions = [dist for _, dist in self.baseline_history]
            self.current_baseline = np.mean(distributions, axis=0)

    def get_baseline(self) -> Optional[np.ndarray]:
        """获取当前基线"""
        return self.current_baseline.copy() if self.current_baseline is not None else None

    def reset(self) -> None:
        """重置基线"""
        self.baseline_history = []
        self.current_baseline = None

    def get_history_count(self) -> int:
        """获取历史分布数量"""
        return len(self.baseline_history)


class DriftDetector:
    """漂移检测器"""

    def __init__(
        self,
        window_size: int = 30,
        threshold: float = 0.2,
        vocabulary: Optional[List[str]] = None
    ):
        """
        初始化漂移检测器

        Args:
            window_size: 基线滑动窗口大小（天数）
            threshold: 漂移阈值（JS-divergence > threshold 视为漂移）
            vocabulary: 词汇表（用于构建分布）
        """
        self.window_size = window_size
        self.threshold = threshold
        self.vocabulary = vocabulary or []
        self.baseline_manager = BaselineManager(window_size)
        self._initialized = False

    def initialize(self, distributions: List[np.ndarray]) -> None:
        """
        使用初始分布序列初始化基线

        Args:
            distributions: 初始分布列表（按时间顺序）
        """
        for dist in distributions:
            self.baseline_manager.add_distribution(datetime.now(), dist)

        if self.baseline_manager.get_baseline() is not None:
            self._initialized = True

    def detect(
        self,
        current_distribution: np.ndarray,
        date: Optional[datetime] = None
    ) -> Dict:
        """
        检测当前分布是否漂移

        Args:
            current_distribution: 当前分布向量
            date: 日期（可选）

        Returns:
            检测结果字典
        """
        if date is None:
            date = datetime.now()

        baseline = self.baseline_manager.get_baseline()

        if baseline is None:
            # 没有基线，将当前分布作为初始基线
            self.baseline_manager.add_distribution(date, current_distribution)
            return {
                "date": date,
                "js_divergence": 0.0,
                "is_drift": False,
                "drift_level": "none",
                "baseline_samples": self.baseline_manager.get_history_count(),
                "message": "基线不足，使用当前分布作为初始基线"
            }

        # 计算 JS divergence
        js_div = js_divergence(current_distribution, baseline)

        # 判断漂移等级
        drift_level = self._classify_drift(js_div)

        # 判断是否漂移
        is_drift = js_div > self.threshold

        # 更新基线
        self.baseline_manager.add_distribution(date, current_distribution)
        self._initialized = True

        return {
            "date": date,
            "js_divergence": float(js_div),
            "is_drift": is_drift,
            "drift_level": drift_level,
            "threshold": self.threshold,
            "baseline_samples": self.baseline_manager.get_history_count(),
            "message": self._get_drift_message(js_div, drift_level)
        }

    def _classify_drift(self, js_div: float) -> str:
        """
        分类漂移等级

        Args:
            js_div: JS-divergence 值

        Returns:
            漂移等级: none, low, medium, high, critical
        """
        if js_div <= 0:
            return "none"
        elif js_div <= self.threshold * 0.3:
            return "low"
        elif js_div <= self.threshold * 0.6:
            return "medium"
        elif js_div <= self.threshold:
            return "high"
        else:
            return "critical"

    def _get_drift_message(self, js_div: float, drift_level: str) -> str:
        """生成漂移消息"""
        messages = {
            "none": "分布稳定，无明显漂移",
            "low": "分布略有波动，建议关注",
            "medium": "分布出现明显漂移，需要关注",
            "high": "分布漂移严重，建议分析原因",
            "critical": "分布漂移剧烈，请立即关注"
        }
        return messages.get(drift_level, "未知状态")

    def get_baseline(self) -> Optional[np.ndarray]:
        """获取当前基线分布"""
        return self.baseline_manager.get_baseline()

    def reset_baseline(self) -> None:
        """重置基线"""
        self.baseline_manager.reset()
        self._initialized = False

    def set_threshold(self, threshold: float) -> None:
        """设置漂移阈值"""
        self.threshold = threshold

    def set_vocabulary(self, vocabulary: List[str]) -> None:
        """设置词汇表"""
        self.vocabulary = vocabulary


class MultiGranularityDriftDetector:
    """多时间粒度漂移检测器"""

    def __init__(
        self,
        window_sizes: Optional[Dict[str, int]] = None,
        threshold: float = 0.2,
        vocabulary: Optional[List[str]] = None
    ):
        """
        初始化多粒度漂移检测器

        Args:
            window_sizes: 各粒度的窗口大小，默认为 {"day": 30, "week": 12}
            threshold: 漂移阈值
            vocabulary: 词汇表
        """
        self.window_sizes = window_sizes or {"day": 30, "week": 12}
        self.threshold = threshold
        self.vocabulary = vocabulary or []

        self.detectors: Dict[str, DriftDetector] = {}
        for granularity, window_size in self.window_sizes.items():
            self.detectors[granularity] = DriftDetector(
                window_size=window_size,
                threshold=threshold,
                vocabulary=vocabulary
            )

    def detect(
        self,
        distributions: Dict[str, np.ndarray],
        date: Optional[datetime] = None
    ) -> Dict:
        """
        检测多粒度漂移

        Args:
            distributions: 各粒度的分布 {"granularity": distribution}
            date: 日期

        Returns:
            各粒度的检测结果
        """
        if date is None:
            date = datetime.now()

        results = {}
        for granularity, dist in distributions.items():
            if granularity in self.detectors:
                results[granularity] = self.detectors[granularity].detect(dist, date)

        # 综合判断
        drift_detected = any(r.get("is_drift", False) for r in results.values())
        max_js = max((r.get("js_divergence", 0) for r in results.values()), default=0)

        results["_summary"] = {
            "date": date,
            "any_drift": drift_detected,
            "max_js_divergence": float(max_js),
            "drift_granularities": [
                g for g, r in results.items()
                if g != "_summary" and r.get("is_drift", False)
            ]
        }

        return results

    def get_baselines(self) -> Dict[str, Optional[np.ndarray]]:
        """获取各粒度的基线"""
        return {
            g: d.get_baseline()
            for g, d in self.detectors.items()
        }


class DepartmentalDriftDetector:
    """科室粒度漂移检测器 - 为每个科室维护独立的漂移检测基线"""

    def __init__(
        self,
        window_size: int = 30,
        threshold: float = 0.2,
        vocabulary: Optional[List[str]] = None,
        aggregate_threshold: Optional[float] = None
    ):
        """
        初始化科室粒度漂移检测器

        Args:
            window_size: 基线滑动窗口大小（天数）
            threshold: 漂移阈值（JS-divergence > threshold 视为漂移）
            vocabulary: 词汇表（用于构建分布）
            aggregate_threshold: 全院聚合检测的阈值（当科室检测均异常时触发）
        """
        self.window_size = window_size
        self.threshold = threshold
        self.vocabulary = vocabulary or []
        self.aggregate_threshold = aggregate_threshold or threshold * 0.8

        # 各科室的漂移检测器
        self._department_detectors: Dict[str, DriftDetector] = {}
        # 全院聚合检测器
        self._aggregate_detector = DriftDetector(
            window_size=window_size,
            threshold=self.aggregate_threshold,
            vocabulary=vocabulary
        )
        self._initialized = False

    def detect(
        self,
        department: str,
        current_distribution: np.ndarray,
        date: Optional[datetime] = None
    ) -> Dict:
        """
        检测指定科室的漂移

        Args:
            department: 科室名称
            current_distribution: 当前分布向量
            date: 日期（可选）

        Returns:
            检测结果字典
        """
        if date is None:
            date = datetime.now()

        # 获取或创建科室检测器
        if department not in self._department_detectors:
            self._department_detectors[department] = DriftDetector(
                window_size=self.window_size,
                threshold=self.threshold,
                vocabulary=self.vocabulary
            )

        detector = self._department_detectors[department]
        result = detector.detect(current_distribution, date)

        # 同时更新全院聚合
        aggregate_result = self._aggregate_detector.detect(current_distribution, date)
        result["aggregate_js_divergence"] = aggregate_result["js_divergence"]
        result["aggregate_is_drift"] = aggregate_result["is_drift"]

        self._initialized = True
        return result

    def detect_batch(
        self,
        distributions_by_department: Dict[str, np.ndarray],
        date: Optional[datetime] = None
    ) -> Dict[str, Dict]:
        """
        批量检测多个科室的漂移

        Args:
            distributions_by_department: 各科室的分布 {"科室名": distribution}
            date: 日期（可选）

        Returns:
            各科室的检测结果
        """
        if date is None:
            date = datetime.now()

        results = {}
        any_drift = False
        max_js = 0.0
        drifting_departments = []

        for dept, dist in distributions_by_department.items():
            result = self.detect(dept, dist, date)
            results[dept] = result

            if result.get("is_drift", False):
                any_drift = True
                drifting_departments.append(dept)

            js = result.get("js_divergence", 0)
            if js > max_js:
                max_js = js

        results["_summary"] = {
            "date": date,
            "any_drift": any_drift,
            "max_js_divergence": float(max_js),
            "drifting_departments": drifting_departments,
            "total_departments": len(distributions_by_department),
            "drift_ratio": len(drifting_departments) / len(distributions_by_department) if distributions_by_department else 0
        }

        return results

    def get_department_baseline(self, department: str) -> Optional[np.ndarray]:
        """获取指定科室的基线分布"""
        if department in self._department_detectors:
            return self._department_detectors[department].get_baseline()
        return None

    def get_all_department_baselines(self) -> Dict[str, Optional[np.ndarray]]:
        """获取所有科室的基线分布"""
        return {
            dept: detector.get_baseline()
            for dept, detector in self._department_detectors.items()
        }

    def get_aggregate_baseline(self) -> Optional[np.ndarray]:
        """获取全院聚合基线"""
        return self._aggregate_detector.get_baseline()

    def reset_department(self, department: str) -> None:
        """重置指定科室的基线"""
        if department in self._department_detectors:
            self._department_detectors[department].reset_baseline()

    def reset_all(self) -> None:
        """重置所有科室和全院基线"""
        for detector in self._department_detectors.values():
            detector.reset_baseline()
        self._aggregate_detector.reset_baseline()
        self._initialized = False

    def get_departments(self) -> List[str]:
        """获取已知的科室列表"""
        return list(self._department_detectors.keys())

    def set_threshold(self, threshold: float) -> None:
        """设置漂移阈值"""
        self.threshold = threshold
        for detector in self._department_detectors.values():
            detector.set_threshold(threshold)
        self._aggregate_detector.set_threshold(self.aggregate_threshold)

    def set_vocabulary(self, vocabulary: List[str]) -> None:
        """设置词汇表并重置基线（因为词汇表改变意味着向量维度改变）"""
        self.vocabulary = vocabulary
        # 重置所有检测器的基线（词汇表改变后旧基线无效）
        self.reset_all()
        # 设置新词汇表
        for detector in self._department_detectors.values():
            detector.set_vocabulary(vocabulary)
        self._aggregate_detector.set_vocabulary(vocabulary)

    def detect_batch_parallel(
        self,
        distributions_by_department: Dict[str, np.ndarray],
        date: Optional[datetime] = None,
        max_workers: Optional[int] = None
    ) -> Dict[str, Dict]:
        """
        并行批量检测多个科室的漂移（使用多进程）

        Args:
            distributions_by_department: 各科室的分布 {"科室名": distribution}
            date: 日期（可选）
            max_workers: 最大工作进程数，默认为 CPU 核心数

        Returns:
            各科室的检测结果
        """
        if date is None:
            date = datetime.now()

        if max_workers is None:
            max_workers = max(1, mp.cpu_count() - 1)

        departments = list(distributions_by_department.keys())
        distributions = list(distributions_by_department.values())

        # 少于2个科室或单核机器，不使用并行
        if len(departments) < 2 or max_workers < 2:
            return self.detect_batch(distributions_by_department, date)

        # 并行计算每个科室的漂移检测
        # 由于 DriftDetector 对象无法序列化，我们使用独立计算方式
        results = {}
        any_drift = False
        max_js = 0.0
        drifting_departments = []

        try:
            # 使用 ProcessPoolExecutor 进行并行计算
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # 提交所有任务
                future_to_dept = {}
                for dept, dist in zip(departments, distributions):
                    future = executor.submit(
                        _parallel_js_divergence_compute,
                        dept,
                        dist,
                        self._get_department_state(dept),
                        self.window_size,
                        self.threshold,
                        self.vocabulary,
                        date
                    )
                    future_to_dept[future] = dept

                # 收集结果
                for future in as_completed(future_to_dept):
                    dept = future_to_dept[future]
                    try:
                        result = future.result()
                        results[dept] = result

                        if result.get("is_drift", False):
                            any_drift = True
                            drifting_departments.append(dept)

                        js = result.get("js_divergence", 0)
                        if js > max_js:
                            max_js = js
                    except Exception as e:
                        # 如果某个科室计算失败，记录错误并跳过
                        results[dept] = {
                            "date": date,
                            "js_divergence": 0.0,
                            "is_drift": False,
                            "drift_level": "none",
                            "error": str(e)
                        }

        except Exception as e:
            # 如果并行失败，回退到顺序执行
            return self.detect_batch(distributions_by_department, date)

        # 更新各科室的检测器状态（顺序执行，保证状态一致性）
        for dept, dist in zip(departments, distributions):
            if dept in results and "error" not in results[dept]:
                # 更新科室检测器的内部状态
                self._update_department_state(dept, dist, date)

        # 顺序更新全院聚合检测器
        for dept, dist in zip(departments, distributions):
            if dept in results and "error" not in results[dept]:
                aggregate_result = self._aggregate_detector.detect(dist, date)
                results[dept]["aggregate_js_divergence"] = aggregate_result["js_divergence"]
                results[dept]["aggregate_is_drift"] = aggregate_result["is_drift"]

        results["_summary"] = {
            "date": date,
            "any_drift": any_drift,
            "max_js_divergence": float(max_js),
            "drifting_departments": drifting_departments,
            "total_departments": len(departments),
            "drift_ratio": len(drifting_departments) / len(departments) if departments else 0,
            "parallel": True
        }

        return results

    def _get_department_state(self, department: str) -> Optional[Dict]:
        """获取科室检测器的状态（用于并行计算）"""
        if department not in self._department_detectors:
            return None

        detector = self._department_detectors[department]
        return {
            "history": [(d, v.copy()) for d, v in detector.baseline_manager.baseline_history],
            "initialized": detector._initialized
        }

    def _update_department_state(self, department: str, distribution: np.ndarray, date: datetime) -> None:
        """更新科室检测器的内部状态"""
        if department not in self._department_detectors:
            self._department_detectors[department] = DriftDetector(
                window_size=self.window_size,
                threshold=self.threshold,
                vocabulary=self.vocabulary
            )

        detector = self._department_detectors[department]
        detector.detect(distribution, date)

    def get_parallel_info(self) -> Dict:
        """获取并行计算信息"""
        return {
            "cpu_count": mp.cpu_count(),
            "recommended_workers": max(1, mp.cpu_count() - 1),
            "department_count": len(self._department_detectors)
        }


def _parallel_js_divergence_compute(
    department: str,
    distribution: np.ndarray,
    state: Optional[Dict],
    window_size: int,
    threshold: float,
    vocabulary: List[str],
    date: datetime
) -> Dict:
    """
    用于并行计算的 JS-divergence 计算函数（模块级函数，可被 pickle）

    Args:
        department: 科室名称
        distribution: 概率分布向量
        state: 检测器状态
        window_size: 滑动窗口大小
        threshold: 漂移阈值
        vocabulary: 词汇表
        date: 日期

    Returns:
        检测结果
    """
    # 重建检测器
    detector = DriftDetector(
        window_size=window_size,
        threshold=threshold,
        vocabulary=vocabulary
    )

    # 恢复状态
    if state is not None and state.get("history"):
        for hist_date, hist_dist in state["history"]:
            detector.baseline_manager.add_distribution(hist_date, hist_dist)
        detector._initialized = state.get("initialized", False)

    # 执行检测
    result = detector.detect(distribution, date)
    result["department"] = department

    return result


def compute_distribution_from_vector(
    vector: np.ndarray,
    vocabulary: List[str]
) -> np.ndarray:
    """
    将向量转换为概率分布

    Args:
        vector: 输入向量
        vocabulary: 词汇表

    Returns:
        归一化后的概率分布
    """
    return normalize_to_probability(vector)


def compute_daily_distribution(
    complaints: List[str],
    vocabulary: List[str],
    vectorizer=None
) -> np.ndarray:
    """
    从主诉文本列表计算日分布

    Args:
        complaints: 主诉文本列表
        vocabulary: 词汇表
        vectorizer: 向量化器（可选）

    Returns:
        日分布向量
    """
    from vectorizer import BagOfWordsVectorizer

    if not complaints:
        # 返回零分布
        return np.zeros(len(vocabulary))

    if vectorizer is None:
        vectorizer = BagOfWordsVectorizer(max_features=len(vocabulary))

    # 向量化
    vectors = vectorizer.fit_transform(complaints)

    # 聚合（取平均）
    daily_dist = np.mean(vectors, axis=0)

    # 确保长度一致
    if len(daily_dist) < len(vocabulary):
        daily_dist = np.pad(daily_dist, (0, len(vocabulary) - len(daily_dist)))
    elif len(daily_dist) > len(vocabulary):
        daily_dist = daily_dist[:len(vocabulary)]

    # 归一化为概率分布
    return normalize_to_probability(daily_dist)


if __name__ == "__main__":
    # 测试代码
    print("=== JS-divergence 漂移检测测试 ===\n")

    # 词汇表
    vocab = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹", "头痛", "咽痛", "乏力"]

    # 模拟正常基线分布（流感季节）
    normal_dist = np.array([0.3, 0.25, 0.1, 0.1, 0.05, 0.1, 0.05, 0.05])
    normal_dist = normalize_to_probability(normal_dist)

    # 初始化检测器
    detector = DriftDetector(window_size=7, threshold=0.2, vocabulary=vocab)

    # 初始基线
    initial_distributions = [normal_dist + np.random.rand(len(vocab)) * 0.01 for _ in range(7)]
    detector.initialize(initial_distributions)

    print("基线已初始化，使用 7 天滑动窗口")
    print(f"当前阈值: {detector.threshold}")
    print()

    # 测试场景 1: 正常波动（无漂移）
    print("【场景1】正常波动：")
    for i in range(3):
        current = normal_dist + np.random.rand(len(vocab)) * 0.02
        current = normalize_to_probability(current)
        result = detector.detect(current)
        print(f"  Day {i+1}: JS={result['js_divergence']:.4f}, 漂移={result['is_drift']}, 等级={result['drift_level']}")

    print()

    # 测试场景 2: 轻微漂移（肠道病毒开始流行）
    print("【场景2】轻微漂移（腹泻/呕吐增加）：")
    drifted_dist = normal_dist.copy()
    drifted_dist[2] += 0.15  # 腹泻增加
    drifted_dist[3] += 0.10  # 呕吐增加
    drifted_dist[0] -= 0.10  # 发热减少
    drifted_dist[1] -= 0.08  # 咳嗽减少
    drifted_dist = normalize_to_probability(drifted_dist)

    for i in range(3):
        current = drifted_dist + np.random.rand(len(vocab)) * 0.02
        current = normalize_to_probability(current)
        result = detector.detect(current)
        print(f"  Day {i+1}: JS={result['js_divergence']:.4f}, 漂移={result['is_drift']}, 等级={result['drift_level']}")

    print()

    # 测试场景 3: 严重漂移（不明原因暴发）
    print("【场景3】严重漂移（疑似院感暴发）：")
    critical_dist = np.array([0.15, 0.10, 0.25, 0.20, 0.15, 0.05, 0.05, 0.05])
    critical_dist = normalize_to_probability(critical_dist)

    for i in range(3):
        current = critical_dist + np.random.rand(len(vocab)) * 0.02
        current = normalize_to_probability(current)
        result = detector.detect(current)
        print(f"  Day {i+1}: JS={result['js_divergence']:.4f}, 漂移={result['is_drift']}, 等级={result['drift_level']}")

    print()

    # 测试 JS-divergence 公式验证
    print("【JS-divergence 公式验证】")
    p = np.array([0.5, 0.5])
    q = np.array([0.5, 0.5])
    js_same = js_divergence(p, q)
    print(f"  相同分布 P=Q: JS={js_same:.4f} (期望=0)")

    p = np.array([0.5, 0.5])
    q = np.array([0.9, 0.1])
    js_diff = js_divergence(p, q)
    print(f"  不同分布 P≠Q: JS={js_diff:.4f} (期望>0)")
