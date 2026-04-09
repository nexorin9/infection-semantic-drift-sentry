"""
告警规则引擎
根据 EWMA 控制图异常信号触发分级告警，支持白名单科室过滤和季节性基线调整
"""

from typing import List, Dict, Optional, Set, Tuple
from datetime import datetime, date
from dataclasses import dataclass, field
from enum import Enum

try:
    from .ewma_engine import EWMAResult
except ImportError:
    from ewma_engine import EWMAResult


class AlertLevel(Enum):
    """告警等级"""
    NORMAL = "normal"
    CONCERN = "concern"
    WARNING = "warning"
    URGENT = "urgent"

    def __str__(self):
        return self.value

    @staticmethod
    def from_ewma_level(level: str) -> "AlertLevel":
        """从 EWMA 告警等级转换"""
        mapping = {
            "normal": AlertLevel.NORMAL,
            "concern": AlertLevel.CONCERN,
            "warning": AlertLevel.WARNING,
            "urgent": AlertLevel.URGENT,
        }
        return mapping.get(level, AlertLevel.NORMAL)


class Season(Enum):
    """季节类型"""
    FLU_SEASON = "flu_season"      # 流感季（11月-次年3月）
    NON_FLU_SEASON = "non_flu_season"  # 非流感季


@dataclass
class AlertThreshold:
    """告警阈值配置"""
    #concern_threshold: float = 0.3   # EWMA 接近控制限时触发关注
    #warning_threshold: float = 0.5   # 偏离控制限时触发警告
    #urgent_threshold: float = 0.7     # 严重偏离时触发紧急

    # 基于 JS-divergence 的阈值
    js_concern_threshold: float = 0.15  # JS-divergence 关注阈值
    js_warning_threshold: float = 0.25  # JS-divergence 警告阈值
    js_urgent_threshold: float = 0.35  # JS-divergence 紧急阈值

    # 连续异常次数阈值
    consecutive_concern_limit: int = 3   # 连续关注次数转为警告
    consecutive_warning_limit: int = 2   # 连续警告次数转为紧急

    # Z-score 阈值
    zscore_warning: float = 2.0
    zscore_urgent: float = 3.0

    def adjust_for_season(self, season: Season) -> "AlertThreshold":
        """根据季节调整阈值"""
        if season == Season.FLU_SEASON:
            # 流感季放宽阈值（基线本身波动较大）
            return AlertThreshold(
                js_concern_threshold=self.js_concern_threshold * 1.2,
                js_warning_threshold=self.js_warning_threshold * 1.2,
                js_urgent_threshold=self.js_urgent_threshold * 1.2,
                consecutive_concern_limit=self.consecutive_concern_limit,
                consecutive_warning_limit=self.consecutive_warning_limit,
                zscore_warning=self.zscore_warning,
                zscore_urgent=self.zscore_urgent,
            )
        else:
            return self


@dataclass
class Alert:
    """告警信息"""
    date: datetime
    department: str
    alert_level: AlertLevel
    js_divergence: float
    ewma_value: float
    z_score: float
    drift_level: str
    consecutive_count: int  # 连续异常次数
    is_whitelisted: bool
    season: Season
    message: str
    details: Dict = field(default_factory=dict)


class DepartmentWhitelist:
    """科室白名单管理"""

    def __init__(self):
        self._whitelist: Set[str] = set()
        self._whitelist_reasons: Dict[str, str] = {}

    def add(self, department: str, reason: str = "") -> None:
        """添加科室到白名单"""
        self._whitelist.add(department)
        if reason:
            self._whitelist_reasons[department] = reason

    def remove(self, department: str) -> None:
        """从白名单移除"""
        self._whitelist.discard(department)
        self._whitelist_reasons.pop(department, None)

    def is_whitelisted(self, department: str) -> bool:
        """检查科室是否在白名单"""
        return department in self._whitelist

    def get_reason(self, department: str) -> str:
        """获取白名单原因"""
        return self._whitelist_reasons.get(department, "")

    def get_all(self) -> Set[str]:
        """获取所有白名单科室"""
        return self._whitelist.copy()

    def clear(self) -> None:
        """清空白名单"""
        self._whitelist.clear()
        self._whitelist_reasons.clear()


class SeasonalBaseline:
    """季节性基线管理"""

    # 流感季月份（11月-次年3月）
    FLU_MONTHS = {11, 12, 1, 2, 3}

    def __init__(self):
        self._current_season: Season = Season.NON_FLU_SEASON
        self._season_history: List[Tuple[datetime, Season]] = []

    def get_season(self, dt: Optional[datetime] = None) -> Season:
        """
        获取指定日期的季节

        Args:
            dt: 日期（默认当前日期）

        Returns:
            季节类型
        """
        if dt is None:
            dt = datetime.now()

        month = dt.month
        if month in self.FLU_MONTHS:
            return Season.FLU_SEASON
        else:
            return Season.NON_FLU_SEASON

    def update_season(self, dt: Optional[datetime] = None) -> Season:
        """
        更新当前季节

        Args:
            dt: 日期（默认当前日期）

        Returns:
            更新后的季节
        """
        season = self.get_season(dt)
        if season != self._current_season:
            self._current_season = season
            self._season_history.append((datetime.now(), season))
        return season

    @property
    def current_season(self) -> Season:
        """获取当前季节"""
        return self._current_season

    def is_flu_season(self, dt: Optional[datetime] = None) -> bool:
        """判断是否为流感季"""
        return self.get_season(dt) == Season.FLU_SEASON


class AlertRuleEngine:
    """告警规则引擎"""

    def __init__(
        self,
        thresholds: Optional[AlertThreshold] = None,
        whitelist: Optional[DepartmentWhitelist] = None,
        seasonal_baseline: Optional[SeasonalBaseline] = None,
    ):
        """
        初始化告警规则引擎

        Args:
            thresholds: 告警阈值配置
            whitelist: 科室白名单
            seasonal_baseline: 季节性基线管理器
        """
        self.thresholds = thresholds or AlertThreshold()
        self.whitelist = whitelist or DepartmentWhitelist()
        self.seasonal_baseline = seasonal_baseline or SeasonalBaseline()

        # 状态跟踪
        self._consecutive_counts: Dict[str, int] = {}  # department -> consecutive count
        self._recent_alerts: Dict[str, List[Alert]] = {}  # department -> recent alerts
        self._alert_history: List[Alert] = []

    def evaluate_ewma_result(
        self,
        ewma_result: EWMAResult,
        department: str = "全院",
        drift_result: Optional[Dict] = None,
    ) -> Alert:
        """
        评估 EWMA 结果并生成告警

        Args:
            ewma_result: EWMA 控制图结果
            department: 科室名称
            drift_result: 漂移检测结果（可选）

        Returns:
            生成的告警
        """
        # 更新季节
        current_season = self.seasonal_baseline.update_season(ewma_result.date)

        # 检查白名单
        is_whitelisted = self.whitelist.is_whitelisted(department)

        # 获取季节调整后的阈值
        adjusted_threshold = self.thresholds.adjust_for_season(current_season)

        # 计算综合告警等级
        alert_level = self._compute_alert_level(
            ewma_result, drift_result, adjusted_threshold, is_whitelisted
        )

        # 更新连续异常计数
        consecutive_count = self._update_consecutive_count(department, alert_level)

        # 再次评估（考虑连续异常）
        alert_level = self._adjust_for_consecutive(
            alert_level, consecutive_count, adjusted_threshold
        )

        # 生成告警消息
        message = self._generate_alert_message(
            department, alert_level, ewma_result, consecutive_count, current_season
        )

        # 创建告警对象
        alert = Alert(
            date=ewma_result.date,
            department=department,
            alert_level=alert_level,
            js_divergence=ewma_result.value,
            ewma_value=ewma_result.ewma,
            z_score=ewma_result.z_score,
            drift_level=drift_result.get("drift_level", "none") if drift_result else "none",
            consecutive_count=consecutive_count,
            is_whitelisted=is_whitelisted,
            season=current_season,
            message=message,
            details={
                "ucl": ewma_result.ucl,
                "lcl": ewma_result.lcl,
                "is_anomaly": ewma_result.is_anomaly,
                "ewma_alert_level": ewma_result.alert_level,
            }
        )

        # 记录告警
        self._record_alert(department, alert)

        return alert

    def _compute_alert_level(
        self,
        ewma_result: EWMAResult,
        drift_result: Optional[Dict],
        threshold: AlertThreshold,
        is_whitelisted: bool,
    ) -> AlertLevel:
        """计算告警等级"""
        # 白名单科室直接返回正常
        if is_whitelisted:
            return AlertLevel.NORMAL

        # 基础等级从 EWMA 结果来
        base_level = AlertLevel.from_ewma_level(ewma_result.alert_level)

        # 如果 EWMA 已经判定为异常/警告/紧急，直接采用
        if base_level in (AlertLevel.WARNING, AlertLevel.URGENT):
            return base_level

        # 综合考虑 JS-divergence 和 Z-score
        js_div = ewma_result.value
        z_score = abs(ewma_result.z_score)

        # JS-divergence 判定
        if js_div >= threshold.js_urgent_threshold or z_score >= threshold.zscore_urgent:
            return AlertLevel.URGENT
        elif js_div >= threshold.js_warning_threshold or z_score >= threshold.zscore_warning:
            return AlertLevel.WARNING
        elif js_div >= threshold.js_concern_threshold:
            return AlertLevel.CONCERN

        # 考虑漂移检测结果
        if drift_result and drift_result.get("is_drift", False):
            drift_level = drift_result.get("drift_level", "none")
            if drift_level in ("critical", "high"):
                return AlertLevel.WARNING
            elif drift_level == "medium":
                return AlertLevel.CONCERN

        return base_level

    def _update_consecutive_count(self, department: str, alert_level: AlertLevel) -> int:
        """更新连续异常计数"""
        if department not in self._consecutive_counts:
            self._consecutive_counts[department] = 0

        if alert_level in (AlertLevel.CONCERN, AlertLevel.WARNING, AlertLevel.URGENT):
            self._consecutive_counts[department] += 1
        else:
            self._consecutive_counts[department] = 0

        return self._consecutive_counts[department]

    def _adjust_for_consecutive(
        self,
        current_level: AlertLevel,
        consecutive_count: int,
        threshold: AlertThreshold,
    ) -> AlertLevel:
        """根据连续异常次数调整告警等级"""
        if consecutive_count >= threshold.consecutive_warning_limit:
            if current_level == AlertLevel.CONCERN:
                return AlertLevel.WARNING
            elif current_level == AlertLevel.WARNING:
                return AlertLevel.URGENT
        elif consecutive_count >= threshold.consecutive_concern_limit:
            if current_level == AlertLevel.NORMAL:
                return AlertLevel.CONCERN
        return current_level

    def _generate_alert_message(
        self,
        department: str,
        alert_level: AlertLevel,
        ewma_result: EWMAResult,
        consecutive_count: int,
        season: Season,
    ) -> str:
        """生成告警消息"""
        season_str = "流感季" if season == Season.FLU_SEASON else "非流感季"
        dept_str = department if department else "全院"

        level_messages = {
            AlertLevel.NORMAL: f"【{dept_str}】{season_str}，EWMA={ewma_result.ewma:.4f}，运行正常",
            AlertLevel.CONCERN: f"【{dept_str}】{season_str}告警：JS-divergence={ewma_result.value:.4f}，连续异常{consecutive_count}次，请关注",
            AlertLevel.WARNING: f"【{dept_str}】{season_str}警告：JS-divergence={ewma_result.value:.4f}，EWMA={ewma_result.ewma:.4f}，超出预期波动，建议分析",
            AlertLevel.URGENT: f"【{dept_str}】{season_str}紧急：JS-divergence={ewma_result.value:.4f}，EWMA={ewma_result.ewma:.4f}，请立即关注！",
        }

        return level_messages.get(alert_level, str(alert_level))

    def _record_alert(self, department: str, alert: Alert) -> None:
        """记录告警"""
        self._alert_history.append(alert)

        if department not in self._recent_alerts:
            self._recent_alerts[department] = []
        self._recent_alerts[department].append(alert)

        # 只保留最近 100 条
        if len(self._recent_alerts[department]) > 100:
            self._recent_alerts[department] = self._recent_alerts[department][-100:]

    def get_alert_history(
        self,
        department: Optional[str] = None,
        level: Optional[AlertLevel] = None,
        limit: int = 100,
    ) -> List[Alert]:
        """
        获取告警历史

        Args:
            department: 科室（可选，为 None 则返回所有）
            level: 告警等级（可选）
            limit: 返回数量限制

        Returns:
            告警列表
        """
        alerts = self._alert_history

        if department:
            alerts = [a for a in alerts if a.department == department]
        if level:
            alerts = [a for a in alerts if a.alert_level == level]

        return alerts[-limit:]

    def get_recent_alerts(self, department: str, n: int = 10) -> List[Alert]:
        """获取科室最近 N 条告警"""
        return self._recent_alerts.get(department, [])[-n:]

    def get_statistics(self) -> Dict:
        """获取告警统计信息"""
        total = len(self._alert_history)
        by_level = {
            "normal": 0,
            "concern": 0,
            "warning": 0,
            "urgent": 0,
        }

        for alert in self._alert_history:
            by_level[alert.alert_level.value] += 1

        departments_with_alerts = len(self._recent_alerts)

        return {
            "total_alerts": total,
            "by_level": by_level,
            "departments_with_alerts": departments_with_alerts,
            "current_season": self.seasonal_baseline.current_season.value,
            "whitelisted_departments": len(self.whitelist.get_all()),
        }

    def reset(self) -> None:
        """重置引擎状态"""
        self._consecutive_counts.clear()
        self._recent_alerts.clear()
        self._alert_history.clear()


class AlertRuleEngineBuilder:
    """告警规则引擎构建器"""

    @staticmethod
    def create_flu_season_engine() -> AlertRuleEngine:
        """创建流感季告警引擎（阈值更宽松）"""
        thresholds = AlertThreshold(
            js_concern_threshold=0.18,
            js_warning_threshold=0.30,
            js_urgent_threshold=0.42,
        )
        return AlertRuleEngine(thresholds=thresholds)

    @staticmethod
    def create_default_engine() -> AlertRuleEngine:
        """创建默认告警引擎"""
        return AlertRuleEngine()


if __name__ == "__main__":
    # 测试代码
    from ewma_engine import EWMAController

    print("=== 告警规则引擎测试 ===\n")

    # 创建引擎
    engine = AlertRuleEngineBuilder.create_default_engine()

    # 添加白名单科室
    engine.whitelist.add("儿科", "儿科主诉分布与其他科室差异大")
    engine.whitelist.add("发热门诊", "发热门诊本身波动大")

    print("【场景1】正常科室告警：")
    controller = EWMAController(name="JS-div", lambda_=0.3, target=0.0)

    for i in range(5):
        date = datetime(2024, 1, 15)
        value = 0.08 + i * 0.01  # 正常波动
        result = controller.add(date, value)
        alert = engine.evaluate_ewma_result(result, department="内科")
        print(f"  Day {i+1}: level={alert.alert_level.value}, {alert.message}")

    print("\n【场景2】白名单科室告警（应被过滤）：")
    for i in range(3):
        date = datetime(2024, 1, 15)
        value = 0.25  # 高值
        result = controller.add(date, value)
        alert = engine.evaluate_ewma_result(result, department="儿科")
        print(f"  儿科: level={alert.alert_level.value}, whitelisted={alert.is_whitelisted}")

    print("\n【场景3】流感季告警（阈值更宽松）：")
    flu_engine = AlertRuleEngineBuilder.create_flu_season_engine()
    controller2 = EWMAController(name="JS-div", lambda_=0.3, target=0.0)

    # 模拟流感季数据（11月）
    for i in range(3):
        date = datetime(2024, 11, 10 + i)
        value = 0.28  # 流感季高一点也正常
        result = controller2.add(date, value)
        alert = flu_engine.evaluate_ewma_result(result, department="呼吸科")
        print(f"  流感季: level={alert.alert_level.value}, season={alert.season.value}")

    print("\n【告警统计】")
    stats = engine.get_statistics()
    print(f"  总告警数: {stats['total_alerts']}")
    print(f"  按等级: {stats['by_level']}")
    print(f"  当前季节: {stats['current_season']}")
    print(f"  白名单科室数: {stats['whitelisted_departments']}")
