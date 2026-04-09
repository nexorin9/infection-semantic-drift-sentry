"""
API 服务封装模块
将核心引擎封装为可调用的 API 函数，供 Web API 层调用
支持同步和异步模式，实现结果序列化和错误处理
"""

import json
import logging
import traceback
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict, field
from enum import Enum

# 导入核心引擎模块
try:
    from .tokenizer import ChineseTokenizer, get_default_tokenizer
    from .vectorizer import BagOfWordsVectorizer, TFIDFVectorizer
    from .drift_detector import DriftDetector, BaselineManager, DepartmentalDriftDetector
    from .ewma_engine import EWMAController, EWMAResult, MultiMetricEWMAController
    from .alert_engine import AlertRuleEngine, AlertLevel, Alert, AlertThreshold, DepartmentWhitelist, SeasonalBaseline
except ImportError:
    from tokenizer import ChineseTokenizer, get_default_tokenizer
    from vectorizer import BagOfWordsVectorizer, TFIDFVectorizer
    from drift_detector import DriftDetector, BaselineManager, DepartmentalDriftDetector
    from ewma_engine import EWMAController, EWMAResult, MultiMetricEWMAController
    from alert_engine import AlertRuleEngine, AlertLevel, Alert, AlertThreshold, DepartmentWhitelist, SeasonalBaseline


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("api_wrapper")


class ProcessingStatus(Enum):
    """处理状态"""
    SUCCESS = "success"
    ERROR = "error"
    PARTIAL = "partial"  # 部分成功


@dataclass
class APIResponse:
    """API 响应数据结构"""
    status: str
    message: str
    data: Optional[Dict] = None
    errors: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)

    def to_json(self) -> str:
        """转换为 JSON 字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @staticmethod
    def success(message: str, data: Optional[Dict] = None) -> "APIResponse":
        """创建成功响应"""
        return APIResponse(
            status=ProcessingStatus.SUCCESS.value,
            message=message,
            data=data
        )

    @staticmethod
    def error(message: str, errors: Optional[List[str]] = None) -> "APIResponse":
        """创建错误响应"""
        return APIResponse(
            status=ProcessingStatus.ERROR.value,
            message=message,
            errors=errors or []
        )

    @staticmethod
    def partial(message: str, data: Optional[Dict] = None, errors: Optional[List[str]] = None) -> "APIResponse":
        """创建部分成功响应"""
        return APIResponse(
            status=ProcessingStatus.PARTIAL.value,
            message=message,
            data=data,
            errors=errors or []
        )


@dataclass
class EngineConfig:
    """引擎配置"""
    # 分词配置
    use_custom_dict: bool = False
    custom_dict_path: Optional[str] = None
    stopwords: Optional[List[str]] = None

    # 向量化配置
    vectorizer_type: str = "bow"  # "bow" 或 "tfidf"
    max_features: int = 500

    # 漂移检测配置
    drift_window_size: int = 30
    drift_threshold: float = 0.2

    # EWMA 配置
    ewma_lambda: float = 0.3
    ewma_L: float = 3.0
    ewma_target: float = 0.0

    # 告警配置
    js_concern_threshold: float = 0.15
    js_warning_threshold: float = 0.25
    js_urgent_threshold: float = 0.35
    whitelisted_departments: Optional[List[str]] = None

    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict) -> "EngineConfig":
        """从字典创建配置"""
        return EngineConfig(**data)


class SemanticDriftEngine:
    """语义漂移检测引擎（主引擎类）"""

    def __init__(self, config: Optional[EngineConfig] = None):
        """
        初始化语义漂移检测引擎

        Args:
            config: 引擎配置
        """
        self.config = config or EngineConfig()
        self._initialized = False
        self._init_components()

    def _init_components(self) -> None:
        """初始化各组件"""
        try:
            # 初始化分词器
            stopwords = set(self.config.stopwords) if self.config.stopwords else None
            self.tokenizer = ChineseTokenizer(
                custom_dict_path=self.config.custom_dict_path if self.config.use_custom_dict else None,
                stopwords=stopwords
            )
            logger.info("分词器初始化完成")

            # 初始化向量化器
            if self.config.vectorizer_type.lower() == "tfidf":
                self.vectorizer = TFIDFVectorizer(
                    tokenizer=self.tokenizer,
                    max_features=self.config.max_features
                )
            else:
                self.vectorizer = BagOfWordsVectorizer(
                    tokenizer=self.tokenizer,
                    max_features=self.config.max_features
                )
            logger.info(f"向量化器初始化完成: {self.config.vectorizer_type}")

            # 初始化漂移检测器（支持科室粒度）
            self.drift_detector = DepartmentalDriftDetector(
                window_size=self.config.drift_window_size,
                threshold=self.config.drift_threshold
            )
            logger.info(f"漂移检测器初始化完成(科室粒度): window={self.config.drift_window_size}, threshold={self.config.drift_threshold}")

            # 初始化全院 EWMA 控制器
            self.ewma_controller = EWMAController(
                name="全院-js-divergence",
                lambda_=self.config.ewma_lambda,
                L=self.config.ewma_L,
                target=self.config.ewma_target
            )

            # 初始化科室粒度 EWMA 控制器
            self._department_ewma_controllers: Dict[str, EWMAController] = {}

            # 初始化多指标 EWMA 控制器（用于综合监控）
            self._multi_ewma = MultiMetricEWMAController(
                default_lambda=self.config.ewma_lambda,
                default_L=self.config.ewma_L
            )

            logger.info(f"EWMA 控制器初始化完成: lambda={self.config.ewma_lambda}")

            # 初始化告警引擎
            thresholds = AlertThreshold(
                js_concern_threshold=self.config.js_concern_threshold,
                js_warning_threshold=self.config.js_warning_threshold,
                js_urgent_threshold=self.config.js_urgent_threshold
            )

            whitelist = DepartmentWhitelist()
            if self.config.whitelisted_departments:
                for dept in self.config.whitelisted_departments:
                    whitelist.add(dept, "API 配置白名单")

            seasonal_baseline = SeasonalBaseline()

            self.alert_engine = AlertRuleEngine(
                thresholds=thresholds,
                whitelist=whitelist,
                seasonal_baseline=seasonal_baseline
            )
            logger.info("告警引擎初始化完成")

            self._initialized = True

        except Exception as e:
            logger.error(f"组件初始化失败: {e}")
            logger.error(traceback.format_exc())
            raise

    def _get_department_ewma(self, department: str) -> EWMAController:
        """获取或创建科室 EWMA 控制器"""
        if department not in self._department_ewma_controllers:
            self._department_ewma_controllers[department] = EWMAController(
                name=f"{department}-js-divergence",
                lambda_=self.config.ewma_lambda,
                L=self.config.ewma_L,
                target=self.config.ewma_target
            )
        return self._department_ewma_controllers[department]

    def _get_or_create_department_detector(self, department: str) -> DepartmentalDriftDetector:
        """获取科室漂移检测器（兼容 DepartmentalDriftDetector 接口）"""
        return self.drift_detector

    def process_complaints(
        self,
        complaints: List[str],
        dates: Optional[List[str]] = None,
        departments: Optional[List[str]] = None,
        fit_vectorizer: bool = True,
        department_level: bool = True
    ) -> APIResponse:
        """
        处理主诉文本列表，执行完整的漂移检测流程

        Args:
            complaints: 主诉文本列表
            dates: 对应的日期列表（YYYY-MM-DD格式）
            departments: 对应的科室列表
            fit_vectorizer: 是否重新训练向量化器
            department_level: 是否启用科室粒度检测

        Returns:
            APIResponse: 处理结果
        """
        if not complaints:
            return APIResponse.error("主诉列表为空", ["complaints 参数不能为空"])

        errors = []

        try:
            # 如果没有提供日期，使用当前日期
            if dates is None:
                dates = [datetime.now().strftime("%Y-%m-%d")] * len(complaints)

            # 如果没有提供科室，使用"全院"
            if departments is None:
                departments = ["全院"] * len(complaints)

            # 确保长度一致
            min_len = min(len(complaints), len(dates), len(departments))
            complaints = complaints[:min_len]
            dates = dates[:min_len]
            departments = departments[:min_len]

            # Step 1: 分词
            logger.info(f"开始分词: {len(complaints)} 条记录")
            tokenized = self.tokenizer.tokenize_batch(complaints)

            # Step 2: 向量化
            logger.info("开始向量化")
            if fit_vectorizer or not hasattr(self.vectorizer, 'vocabulary_') or not self.vectorizer.vocabulary_:
                vectors = self.vectorizer.fit_transform(complaints)
            else:
                vectors = self.vectorizer.transform(complaints)

            vocabulary = self.vectorizer.get_vocabulary()
            logger.info(f"向量化完成: 词汇表大小={len(vocabulary)}")

            # 更新漂移检测器的词汇表（确保科室检测器和聚合检测器都使用相同的词汇表）
            if hasattr(self.drift_detector, 'set_vocabulary'):
                self.drift_detector.set_vocabulary(vocabulary)

            # Step 3: 聚合为日分布（按日期和科室）
            daily_distributions = self._aggregate_daily_distributions(
                complaints, dates, departments, vectors, vocabulary
            )

            # Step 4: 对每个日分布进行漂移检测和 EWMA 分析
            results = []
            department_results: Dict[str, List[Dict]] = {}
            all_dates = sorted(set(dates))

            for date_str, dept, dist in daily_distributions:
                date = datetime.strptime(date_str, "%Y-%m-%d")

                # 漂移检测（使用科室粒度检测器）
                if department_level:
                    drift_result = self.drift_detector.detect(dept, dist, date)
                else:
                    drift_result = self.drift_detector._aggregate_detector.detect(dist, date)

                # 全院 EWMA 控制图
                ewma_result = self.ewma_controller.add(date, drift_result["js_divergence"])

                # 科室 EWMA 控制图（如果启用）
                if department_level:
                    dept_ewma = self._get_department_ewma(dept)
                    dept_ewma_result = dept_ewma.add(date, drift_result["js_divergence"])

                    # 多指标 EWMA 记录
                    self._multi_ewma.add(dept, date, drift_result["js_divergence"])

                # 告警评估（使用科室级别）
                if department_level:
                    dept_alert = self.alert_engine.evaluate_ewma_result(
                        dept_ewma_result,
                        department=dept,
                        drift_result=drift_result
                    )
                    alert = dept_alert
                else:
                    alert = self.alert_engine.evaluate_ewma_result(
                        ewma_result,
                        department=dept,
                        drift_result=drift_result
                    )

                result_entry = {
                    "date": date_str,
                    "department": dept,
                    "js_divergence": drift_result["js_divergence"],
                    "is_drift": drift_result["is_drift"],
                    "drift_level": drift_result["drift_level"],
                    "ewma_value": ewma_result.ewma,
                    "ewma_ucl": ewma_result.ucl,
                    "ewma_lcl": ewma_result.lcl,
                    "is_anomaly": ewma_result.is_anomaly,
                    "alert_level": alert.alert_level.value,
                    "alert_message": alert.message
                }

                if department_level:
                    result_entry["aggregate_js_divergence"] = drift_result.get("aggregate_js_divergence")
                    result_entry["aggregate_is_drift"] = drift_result.get("aggregate_is_drift")
                    result_entry["dept_ewma_value"] = dept_ewma_result.ewma
                    result_entry["dept_ewma_ucl"] = dept_ewma_result.ucl
                    result_entry["dept_ewma_lcl"] = dept_ewma_result.lcl

                results.append(result_entry)

                # 按科室分组结果
                if dept not in department_results:
                    department_results[dept] = []
                department_results[dept].append(result_entry)

            # 获取词汇表
            vocab_list = vocabulary if vocabulary else []

            # 构建返回数据
            response_data = {
                "results": results,
                "vocabulary": vocab_list,
                "total_records": len(complaints),
                "processed_records": len(results),
                "departments": list(department_results.keys()) if department_level else []
            }

            if department_level:
                response_data["department_results"] = department_results

            return APIResponse.success(
                f"成功处理 {len(results)} 条记录" + (f"，覆盖 {len(department_results)} 个科室" if department_level else ""),
                data=response_data
            )

        except Exception as e:
            logger.error(f"处理主诉文本失败: {e}")
            logger.error(traceback.format_exc())
            return APIResponse.error(
                "处理主诉文本时发生错误",
                errors=[str(e), traceback.format_exc()]
            )

    def _aggregate_daily_distributions(
        self,
        complaints: List[str],
        dates: List[str],
        departments: List[str],
        vectors,
        vocabulary: List[str]
    ):
        """按日期和科室聚合分布"""
        from collections import defaultdict
        import numpy as np
        from drift_detector import normalize_to_probability

        # 按 (日期, 科室) 分组
        daily_data = defaultdict(list)
        for i, (complaint, date, dept) in enumerate(zip(complaints, dates, departments)):
            if i < len(vectors):
                daily_data[(date, dept)].append(vectors[i])

        # 计算每日分布
        distributions = []
        vocab_len = len(vocabulary)

        for (date_str, dept), vecs in sorted(daily_data.items()):
            if vecs:
                # 确保所有向量长度一致
                padded_vecs = []
                for vec in vecs:
                    vec_arr = np.asarray(vec)
                    if vec_arr.shape[0] < vocab_len:
                        vec_arr = np.pad(vec_arr, (0, vocab_len - vec_arr.shape[0]))
                    elif vec_arr.shape[0] > vocab_len:
                        vec_arr = vec_arr[:vocab_len]
                    padded_vecs.append(vec_arr)

                # 取平均
                avg_vec = np.mean(padded_vecs, axis=0)
                # 归一化为概率分布
                dist = normalize_to_probability(avg_vec)
                distributions.append((date_str, dept, dist))

        return distributions

    def detect_drift(self, distribution: List[float], date_str: Optional[str] = None) -> Dict:
        """
        单独执行漂移检测

        Args:
            distribution: 概率分布向量
            date_str: 日期字符串

        Returns:
            漂移检测结果
        """
        try:
            import numpy as np
            from drift_detector import normalize_to_probability

            dist = np.array(distribution)
            date = datetime.strptime(date_str, "%Y-%m-%d") if date_str else datetime.now()

            result = self.drift_detector.detect(dist, date)
            return result

        except Exception as e:
            logger.error(f"漂移检测失败: {e}")
            return {
                "error": str(e),
                "date": date_str,
                "js_divergence": 0.0,
                "is_drift": False,
                "drift_level": "none"
            }

    def update_ewma(self, js_divergence: float, date_str: Optional[str] = None) -> Dict:
        """
        单独执行 EWMA 更新

        Args:
            js_divergence: JS-divergence 值
            date_str: 日期字符串

        Returns:
            EWMA 结果
        """
        try:
            date = datetime.strptime(date_str, "%Y-%m-%d") if date_str else datetime.now()
            result = self.ewma_controller.add(date, js_divergence)

            return {
                "date": date_str or date.isoformat(),
                "js_divergence": js_divergence,
                "ewma_value": result.ewma,
                "ucl": result.ucl,
                "lcl": result.lcl,
                "is_anomaly": result.is_anomaly,
                "alert_level": result.alert_level,
                "z_score": result.z_score
            }

        except Exception as e:
            logger.error(f"EWMA 更新失败: {e}")
            return {
                "error": str(e),
                "date": date_str,
                "js_divergence": js_divergence,
                "ewma_value": 0.0
            }

    def evaluate_alert(
        self,
        ewma_result: Dict,
        department: str = "全院",
        drift_result: Optional[Dict] = None
    ) -> Dict:
        """
        单独执行告警评估

        Args:
            ewma_result: EWMA 结果字典
            department: 科室
            drift_result: 漂移检测结果（可选）

        Returns:
            告警结果
        """
        try:
            from ewma_engine import EWMAResult
            from datetime import datetime as dt

            # 转换 EWMA 结果
            if isinstance(ewma_result.get("date"), str):
                date = dt.fromisoformat(ewma_result["date"])
            else:
                date = ewma_result.get("date", datetime.now())

            ewma_res = EWMAResult(
                date=date,
                value=ewma_result.get("js_divergence", 0.0),
                ewma=ewma_result.get("ewma_value", 0.0),
                ucl=ewma_result.get("ucl", 0.0),
                lcl=ewma_result.get("lcl", 0.0),
                is_anomaly=ewma_result.get("is_anomaly", False),
                alert_level=ewma_result.get("alert_level", "normal"),
                z_score=ewma_result.get("z_score", 0.0),
                message=""
            )

            alert = self.alert_engine.evaluate_ewma_result(
                ewma_res,
                department=department,
                drift_result=drift_result
            )

            return {
                "department": alert.department,
                "alert_level": alert.alert_level.value,
                "alert_message": alert.message,
                "js_divergence": alert.js_divergence,
                "ewma_value": alert.ewma_value,
                "z_score": alert.z_score,
                "consecutive_count": alert.consecutive_count,
                "is_whitelisted": alert.is_whitelisted,
                "season": alert.season.value
            }

        except Exception as e:
            logger.error(f"告警评估失败: {e}")
            return {
                "error": str(e),
                "department": department,
                "alert_level": "error"
            }

    def get_alert_history(
        self,
        department: Optional[str] = None,
        level: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        获取告警历史

        Args:
            department: 科室过滤
            level: 告警等级过滤
            limit: 返回数量限制

        Returns:
            告警历史列表
        """
        try:
            level_enum = AlertLevel[level.upper()] if level else None
            alerts = self.alert_engine.get_alert_history(
                department=department,
                level=level_enum,
                limit=limit
            )

            return [
                {
                    "date": a.date.isoformat() if isinstance(a.date, datetime) else str(a.date),
                    "department": a.department,
                    "alert_level": a.alert_level.value,
                    "js_divergence": a.js_divergence,
                    "ewma_value": a.ewma_value,
                    "message": a.message
                }
                for a in alerts
            ]

        except Exception as e:
            logger.error(f"获取告警历史失败: {e}")
            return []

    def get_statistics(self) -> Dict:
        """获取引擎统计信息"""
        try:
            stats = self.alert_engine.get_statistics()
            ewma_status = self.ewma_controller.get_status()

            # 获取科室基线信息
            departments = []
            department_baselines = {}
            department_ewma_status = {}

            if hasattr(self.drift_detector, 'get_all_department_baselines'):
                baselines = self.drift_detector.get_all_department_baselines()
                for dept, baseline in baselines.items():
                    departments.append(dept)
                    department_baselines[dept] = {
                        "has_baseline": baseline is not None,
                        "feature_count": len(baseline) if baseline is not None else 0
                    }

            # 获取科室 EWMA 状态
            for dept, ewma_ctrl in self._department_ewma_controllers.items():
                dept_status = ewma_ctrl.get_status()
                department_ewma_status[dept] = dept_status

            return {
                "initialized": self._initialized,
                "config": self.config.to_dict(),
                "alert_statistics": stats,
                "ewma_status": ewma_status,
                "department_count": len(departments),
                "departments": departments,
                "department_baselines": department_baselines,
                "department_ewma_status": department_ewma_status
            }

        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            return {"error": str(e)}

    def get_department_drift_status(self, department: str) -> Dict:
        """获取指定科室的漂移检测状态"""
        try:
            baseline = None
            ewma_status = None

            if hasattr(self.drift_detector, 'get_department_baseline'):
                baseline = self.drift_detector.get_department_baseline(department)

            if department in self._department_ewma_controllers:
                ewma_status = self._department_ewma_controllers[department].get_status()

            return {
                "department": department,
                "has_baseline": baseline is not None,
                "baseline_samples": len(baseline) if baseline is not None else 0,
                "ewma_initialized": ewma_status.get("initialized", False) if ewma_status else False,
                "ewma_value": ewma_status.get("ewma") if ewma_status else None,
                "recent_anomalies": ewma_status.get("recent_anomalies", 0) if ewma_status else 0
            }

        except Exception as e:
            logger.error(f"获取科室状态失败: {e}")
            return {"error": str(e), "department": department}

    def get_all_department_drift_status(self) -> Dict[str, Dict]:
        """获取所有科室的漂移检测状态"""
        try:
            all_status = {}
            departments = list(self._department_ewma_controllers.keys())

            if hasattr(self.drift_detector, 'get_all_department_baselines'):
                baselines = self.drift_detector.get_all_department_baselines()
                for dept in baselines:
                    if dept not in departments:
                        departments.append(dept)

            for dept in departments:
                all_status[dept] = self.get_department_drift_status(dept)

            return all_status

        except Exception as e:
            logger.error(f"获取所有科室状态失败: {e}")
            return {"error": str(e)}

    def reset(self) -> APIResponse:
        """重置引擎状态"""
        try:
            # 重置科室粒度漂移检测器
            if hasattr(self.drift_detector, 'reset_all'):
                self.drift_detector.reset_all()
            else:
                self.drift_detector.reset_baseline()

            # 重置全院 EWMA
            self.ewma_controller.reset()

            # 重置科室 EWMA 控制器
            self._department_ewma_controllers.clear()

            # 重置多指标 EWMA
            self._multi_ewma = MultiMetricEWMAController(
                default_lambda=self.config.ewma_lambda,
                default_L=self.config.ewma_L
            )

            # 重置告警引擎
            self.alert_engine.reset()

            self._initialized = False
            self._init_components()

            logger.info("引擎状态已重置")
            return APIResponse.success("引擎状态已重置")

        except Exception as e:
            logger.error(f"重置引擎失败: {e}")
            return APIResponse.error(f"重置引擎失败: {e}")

    def is_initialized(self) -> bool:
        """检查引擎是否已初始化"""
        return self._initialized


# 全局引擎实例（用于单例模式）
_global_engine: Optional[SemanticDriftEngine] = None


def get_engine(config: Optional[EngineConfig] = None) -> SemanticDriftEngine:
    """
    获取全局引擎实例（单例模式）

    Args:
        config: 引擎配置（首次调用时需要）

    Returns:
        语义漂移检测引擎实例
    """
    global _global_engine

    if _global_engine is None:
        _global_engine = SemanticDriftEngine(config)

    return _global_engine


def init_engine(config: Optional[Dict] = None) -> APIResponse:
    """
    初始化全局引擎

    Args:
        config: 配置字典

    Returns:
        初始化结果
    """
    try:
        engine_config = EngineConfig.from_dict(config) if config else EngineConfig()
        engine = get_engine(engine_config)

        if engine.is_initialized():
            return APIResponse.success("引擎初始化完成", engine.get_statistics())
        else:
            return APIResponse.error("引擎初始化失败")

    except Exception as e:
        logger.error(f"初始化引擎失败: {e}")
        return APIResponse.error(f"初始化引擎失败: {str(e)}")


def process_clinic_data(
    complaints: List[str],
    dates: Optional[List[str]] = None,
    departments: Optional[List[str]] = None
) -> APIResponse:
    """
    便捷函数：处理门诊主诉数据

    Args:
        complaints: 主诉文本列表
        dates: 日期列表
        departments: 科室列表

    Returns:
        处理结果
    """
    engine = get_engine()
    return engine.process_complaints(complaints, dates, departments)


def serialize_result(result: APIResponse) -> str:
    """序列化 API 响应为 JSON 字符串"""
    return result.to_json()


def deserialize_request(json_str: str) -> Dict:
    """反序列化 JSON 请求为字典"""
    try:
        data = json.loads(json_str)
        return data
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}")


if __name__ == "__main__":
    # 测试代码
    print("=== API 封装测试 ===\n")

    # 创建引擎
    config = EngineConfig(
        vectorizer_type="bow",
        max_features=100,
        drift_window_size=7,
        drift_threshold=0.2,
        whitelisted_departments=["儿科", "皮肤科"]
    )
    engine = SemanticDriftEngine(config)

    # 测试数据
    complaints = [
        "发热、咳嗽、咽痛3天",
        "反复腹泻伴呕吐2天",
        "皮疹瘙痒3天",
        "头痛头晕乏力1周",
        "发热、咳嗽",
        "腹泻、呕吐",
        "发热、咽痛",
        "皮疹、瘙痒"
    ]

    dates = ["2026-03-01"] * 4 + ["2026-03-02"] * 4
    departments = ["内科", "儿科", "皮肤科", "急诊科"] * 2

    print("测试 process_complaints:")
    result = engine.process_complaints(complaints, dates, departments)
    print(f"状态: {result.status}")
    print(f"消息: {result.message}")
    if result.data:
        print(f"处理记录数: {result.data.get('processed_records')}")
        print(f"词汇表大小: {len(result.data.get('vocabulary', []))}")
        print("前3条结果:")
        for r in result.data.get("results", [])[:3]:
            print(f"  [{r['date']}] {r['department']}: JS={r['js_divergence']:.4f}, 告警={r['alert_level']}")

    print("\n测试 get_statistics:")
    stats = engine.get_statistics()
    print(f"引擎已初始化: {stats.get('initialized')}")
    print(f"告警统计: {stats.get('alert_statistics')}")

    print("\n测试 reset:")
    reset_result = engine.reset()
    print(f"重置结果: {reset_result.status} - {reset_result.message}")

    print("\n=== API 封装测试完成 ===")