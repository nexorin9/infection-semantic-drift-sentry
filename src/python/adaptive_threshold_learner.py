"""
异常基线自动标注模块
从已确认的院感暴发事件中学习阈值，实现自适应告警阈值调整

功能：
1. 历史事件标注数据格式
2. 异常事件与漂移信号的关联分析
3. 自适应阈值学习
4. EWMA 引擎自适应阈值支持
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import json
import os

try:
    from .ewma_engine import EWMAController, EWMAResult
except ImportError:
    from ewma_engine import EWMAController, EWMAResult


class OutbreakStatus(Enum):
    """暴发状态"""
    NONE = "none"           # 无暴发
    SUSPECTED = "suspected" # 可疑
    CONFIRMED = "confirmed" # 已确认
    RESOLVED = "resolved"   # 已解除


@dataclass
class OutbreakEvent:
    """
    暴发事件标注数据格式

    Attributes:
        event_id: 事件唯一标识
        start_date: 事件开始日期
        end_date: 事件结束日期（可选）
        department: 科室（可选，空表示全院）
        status: 暴发状态
        severity: 严重程度（1-5，5最严重）
        confirmed_cases: 确认病例数
        suspected_cases: 可疑病例数
        notes: 备注信息
        labels: 自定义标签列表
    """
    event_id: str
    start_date: datetime
    end_date: Optional[datetime] = None
    department: str = ""
    status: OutbreakStatus = OutbreakStatus.CONFIRMED
    severity: int = 3  # 1-5
    confirmed_cases: int = 0
    suspected_cases: int = 0
    notes: str = ""
    labels: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "event_id": self.event_id,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "department": self.department,
            "status": self.status.value,
            "severity": self.severity,
            "confirmed_cases": self.confirmed_cases,
            "suspected_cases": self.suspected_cases,
            "notes": self.notes,
            "labels": self.labels,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "OutbreakEvent":
        """从字典创建"""
        return cls(
            event_id=data["event_id"],
            start_date=datetime.fromisoformat(data["start_date"]),
            end_date=datetime.fromisoformat(data["end_date"]) if data.get("end_date") else None,
            department=data.get("department", ""),
            status=OutbreakStatus(data.get("status", "confirmed")),
            severity=data.get("severity", 3),
            confirmed_cases=data.get("confirmed_cases", 0),
            suspected_cases=data.get("suspected_cases", 0),
            notes=data.get("notes", ""),
            labels=data.get("labels", []),
        )


@dataclass
class DriftSignal:
    """
    漂移信号数据格式

    Attributes:
        date: 日期
        department: 科室
        js_divergence: JS散度值
        ewma_value: EWMA值
        z_score: Z分数
        is_anomaly: 是否异常
        alert_level: 告警等级
    """
    date: datetime
    department: str
    js_divergence: float
    ewma_value: float
    z_score: float
    is_anomaly: bool
    alert_level: str


@dataclass
class LearnedThresholds:
    """
    学习到的阈值

    Attributes:
        js_concern_threshold: 关注阈值
        js_warning_threshold: 警告阈值
        js_urgent_threshold: 紧急阈值
        zscore_warning: Z分数警告阈值
        zscore_urgent: Z分数紧急阈值
        consecutive_concern_limit: 连续关注次数限制
        consecutive_warning_limit: 连续警告次数限制
        confidence: 阈值置信度（0-1）
        sample_size: 用于学习的样本数
        learned_at: 学习时间
    """
    js_concern_threshold: float = 0.15
    js_warning_threshold: float = 0.25
    js_urgent_threshold: float = 0.35
    zscore_warning: float = 2.0
    zscore_urgent: float = 3.0
    consecutive_concern_limit: int = 3
    consecutive_warning_limit: int = 2
    confidence: float = 0.0
    sample_size: int = 0
    learned_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        return {
            "js_concern_threshold": self.js_concern_threshold,
            "js_warning_threshold": self.js_warning_threshold,
            "js_urgent_threshold": self.js_urgent_threshold,
            "zscore_warning": self.zscore_warning,
            "zscore_urgent": self.zscore_urgent,
            "consecutive_concern_limit": self.consecutive_concern_limit,
            "consecutive_warning_limit": self.consecutive_warning_limit,
            "confidence": self.confidence,
            "sample_size": self.sample_size,
            "learned_at": self.learned_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "LearnedThresholds":
        return cls(
            js_concern_threshold=data["js_concern_threshold"],
            js_warning_threshold=data["js_warning_threshold"],
            js_urgent_threshold=data["js_urgent_threshold"],
            zscore_warning=data["zscore_warning"],
            zscore_urgent=data["zscore_urgent"],
            consecutive_concern_limit=data["consecutive_concern_limit"],
            consecutive_warning_limit=data["consecutive_warning_limit"],
            confidence=data.get("confidence", 0.0),
            sample_size=data.get("sample_size", 0),
            learned_at=datetime.fromisoformat(data["learned_at"]) if data.get("learned_at") else datetime.now(),
        )


class OutbreakEventStore:
    """暴发事件存储器"""

    def __init__(self):
        self._events: List[OutbreakEvent] = []

    def add(self, event: OutbreakEvent) -> None:
        """添加事件"""
        self._events.append(event)

    def add_from_dict(self, data: Dict) -> None:
        """从字典添加事件"""
        self._events.append(OutbreakEvent.from_dict(data))

    def add_batch(self, events: List[OutbreakEvent]) -> None:
        """批量添加事件"""
        self._events.extend(events)

    def get_events_in_range(
        self,
        start_date: datetime,
        end_date: datetime,
        department: str = ""
    ) -> List[OutbreakEvent]:
        """获取指定时间范围内的事件"""
        events = []
        for event in self._events:
            # 检查时间范围
            if event.start_date > end_date:
                continue
            if event.end_date and event.end_date < start_date:
                continue
            # 检查科室
            if department and event.department and event.department != department:
                continue
            events.append(event)
        return events

    def get_confirmed_events(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        department: str = ""
    ) -> List[OutbreakEvent]:
        """获取已确认的事件"""
        events = [e for e in self._events if e.status == OutbreakStatus.CONFIRMED]

        if start_date:
            events = [e for e in events if e.start_date >= start_date]
        if end_date:
            events = [e for e in events if e.start_date <= end_date]
        if department:
            events = [e for e in events if not e.department or e.department == department]

        return events

    def save_to_file(self, filepath: str) -> None:
        """保存到文件"""
        data = [e.to_dict() for e in self._events]
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_from_file(self, filepath: str) -> None:
        """从文件加载"""
        if not os.path.exists(filepath):
            return
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._events = [OutbreakEvent.from_dict(e) for e in data]

    def clear(self) -> None:
        """清空所有事件"""
        self._events.clear()

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self._events)


class DriftSignalCollector:
    """漂移信号收集器"""

    def __init__(self):
        self._signals: List[DriftSignal] = []

    def add(self, signal: DriftSignal) -> None:
        """添加漂移信号"""
        self._signals.append(signal)

    def add_from_ewma_result(
        self,
        result: EWMAResult,
        department: str = ""
    ) -> None:
        """从 EWMA 结果添加信号"""
        self._signals.append(DriftSignal(
            date=result.date,
            department=department,
            js_divergence=result.value,
            ewma_value=result.ewma,
            z_score=result.z_score,
            is_anomaly=result.is_anomaly,
            alert_level=result.alert_level,
        ))

    def get_signals_in_range(
        self,
        start_date: datetime,
        end_date: datetime,
        department: str = ""
    ) -> List[DriftSignal]:
        """获取指定时间范围内的信号"""
        signals = []
        for signal in self._signals:
            if signal.date < start_date or signal.date > end_date:
                continue
            if department and signal.department and signal.department != department:
                continue
            signals.append(signal)
        return signals

    def get_anomaly_signals(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        department: str = ""
    ) -> List[DriftSignal]:
        """获取异常信号"""
        signals = [s for s in self._signals if s.is_anomaly]

        if start_date:
            signals = [s for s in signals if s.date >= start_date]
        if end_date:
            signals = [s for s in signals if s.date <= end_date]
        if department:
            signals = [s for s in signals if not s.department or s.department == department]

        return signals

    def clear(self) -> None:
        """清空所有信号"""
        self._signals.clear()

    def __len__(self) -> int:
        return len(self._signals)

    def __iter__(self):
        return iter(self._signals)


class AdaptiveThresholdLearner:
    """
    自适应阈值学习器

    从历史暴发事件和对应的漂移信号中学习最优阈值
    """

    def __init__(self):
        self._event_store = OutbreakEventStore()
        self._signal_collector = DriftSignalCollector()
        self._learned_thresholds: Optional[LearnedThresholds] = None

    @property
    def event_store(self) -> OutbreakEventStore:
        """获取事件存储器"""
        return self._event_store

    @property
    def signal_collector(self) -> DriftSignalCollector:
        """获取信号收集器"""
        return self._signal_collector

    @property
    def learned_thresholds(self) -> Optional[LearnedThresholds]:
        """获取学习到的阈值"""
        return self._learned_thresholds

    def learn_thresholds(
        self,
        window_days: int = 7,
        min_confirmed_events: int = 3,
        quantile_range: Tuple[float, float] = (0.4, 0.9),
    ) -> LearnedThresholds:
        """
        从历史数据学习阈值

        Args:
            window_days: 事件前后窗口天数
            min_confirmed_events: 最少需要的事件数
            quantile_range: 用于分位数计算的(下界, 上界)

        Returns:
            学习到的阈值
        """
        confirmed_events = self._event_store.get_confirmed_events()
        if len(confirmed_events) < min_confirmed_events:
            # 数据不足，返回默认阈值
            self._learned_thresholds = self._create_default_thresholds(len(confirmed_events), min_confirmed_events)
            return self._learned_thresholds

        # 收集事件期间的漂移信号
        event_signals: List[DriftSignal] = []
        non_event_signals: List[DriftSignal] = []

        for event in confirmed_events:
            start = event.start_date - timedelta(days=window_days)
            end = event.end_date if event.end_date else event.start_date + timedelta(days=window_days)

            # 获取事件期间的信号
            signals_in = self._signal_collector.get_signals_in_range(
                start, end, event.department
            )
            event_signals.extend(signals_in)

            # 获取非事件期间的信号（用于正常基线）
            if event.end_date:
                # 事件结束后的窗口期作为正常基线
                normal_start = event.end_date + timedelta(days=1)
                normal_end = normal_start + timedelta(days=window_days)
            else:
                normal_start = event.start_date + timedelta(days=window_days * 2)
                normal_end = normal_start + timedelta(days=window_days)

            signals_out = self._signal_collector.get_signals_in_range(
                normal_start, normal_end, event.department
            )
            non_event_signals.extend(signals_out)

        if len(event_signals) < 5:
            self._learned_thresholds = self._create_default_thresholds(len(event_signals), 5)
            return self._learned_thresholds

        # 计算异常信号和正常信号的统计量
        event_js = [s.js_divergence for s in event_signals]
        normal_js = [s.js_divergence for s in non_event_signals] if non_event_signals else [0.1]

        # 使用分位数计算阈值
        q_low, q_high = quantile_range

        # 关注阈值：事件信号的上分位数
        concern_threshold = np.percentile(event_js, q_high * 100) if event_js else 0.15

        # 警告阈值：更高的分位数或均值+2*标准差
        warning_threshold = np.percentile(event_js, (q_high + 0.05) * 100) if event_js else 0.25
        if len(event_js) > 1:
            mean = np.mean(event_js)
            std = np.std(event_js, ddof=1)
            alt_warning = mean + 2 * std
            warning_threshold = max(warning_threshold, alt_warning)

        # 紧急阈值：最高分位数或均值+3*标准差
        urgent_threshold = np.percentile(event_js, min(0.98, (q_high + 0.1) * 100)) if event_js else 0.35
        if len(event_js) > 1:
            mean = np.mean(event_js)
            std = np.std(event_js, ddof=1)
            alt_urgent = mean + 3 * std
            urgent_threshold = max(urgent_threshold, alt_urgent)

        # 计算Z-score阈值
        z_scores = [s.z_score for s in event_signals if abs(s.z_score) > 0]
        zscore_warning = np.percentile(z_scores, q_high * 100) if z_scores else 2.0
        zscore_urgent = np.percentile(z_scores, min(0.98, (q_high + 0.1) * 100)) if z_scores else 3.0

        # 计算连续异常次数阈值
        consecutive_counts = self._calc_consecutive_anomalies(event_signals)
        avg_consecutive = np.mean(consecutive_counts) if consecutive_counts else 3
        concern_limit = max(2, int(avg_consecutive * 0.8))
        warning_limit = max(1, int(avg_consecutive * 0.5))

        # 计算置信度
        confidence = min(1.0, len(confirmed_events) / min_confirmed_events * 0.5 +
                         len(event_signals) / 50 * 0.5)

        self._learned_thresholds = LearnedThresholds(
            js_concern_threshold=concern_threshold,
            js_warning_threshold=warning_threshold,
            js_urgent_threshold=urgent_threshold,
            zscore_warning=zscore_warning,
            zscore_urgent=zscore_urgent,
            consecutive_concern_limit=concern_limit,
            consecutive_warning_limit=warning_limit,
            confidence=confidence,
            sample_size=len(event_signals),
            learned_at=datetime.now(),
        )

        return self._learned_thresholds

    def _calc_consecutive_anomalies(self, signals: List[DriftSignal]) -> List[int]:
        """计算连续异常次数"""
        if not signals:
            return []

        counts = []
        current_count = 0

        for signal in signals:
            if signal.is_anomaly:
                current_count += 1
            else:
                if current_count > 0:
                    counts.append(current_count)
                current_count = 0

        if current_count > 0:
            counts.append(current_count)

        return counts

    def _create_default_thresholds(self, sample_size: int, min_required: int) -> LearnedThresholds:
        """创建默认阈值（数据不足时）"""
        confidence = sample_size / min_required if min_required > 0 else 0.0
        return LearnedThresholds(
            confidence=confidence,
            sample_size=sample_size,
            learned_at=datetime.now(),
        )

    def analyze_event_signal_correlation(
        self,
        event: OutbreakEvent,
        window_days: int = 7,
    ) -> Dict:
        """
        分析单个事件与漂移信号的相关性

        Args:
            event: 暴发事件
            window_days: 分析窗口天数

        Returns:
            相关性分析结果
        """
        start = event.start_date - timedelta(days=window_days)
        end = (event.end_date if event.end_date else event.start_date) + timedelta(days=window_days)

        signals = self._signal_collector.get_signals_in_range(
            start, end, event.department
        )

        if not signals:
            return {
                "event_id": event.event_id,
                "has_signals": False,
                "correlation_score": 0.0,
                "lead_time_days": None,
                "summary": "无漂移信号数据",
            }

        # 计算提前预警时间
        anomaly_signals = [s for s in signals if s.is_anomaly]
        first_anomaly = anomaly_signals[0] if anomaly_signals else None
        lead_time = None
        if first_anomaly:
            lead_time = (event.start_date - first_anomaly.date).days

        # 计算相关性得分
        max_js = max(s.js_divergence for s in signals)
        avg_js = np.mean([s.js_divergence for s in signals])
        anomaly_rate = len(anomaly_signals) / len(signals) if signals else 0

        # 综合得分
        correlation_score = min(1.0, (max_js * 0.4 + avg_js * 0.3 + anomaly_rate * 0.3) / 0.5)

        return {
            "event_id": event.event_id,
            "has_signals": True,
            "signal_count": len(signals),
            "anomaly_count": len(anomaly_signals),
            "anomaly_rate": anomaly_rate,
            "max_js_divergence": max_js,
            "avg_js_divergence": avg_js,
            "lead_time_days": lead_time,
            "correlation_score": correlation_score,
            "summary": f"检测到{len(anomaly_signals)}个异常信号，最大JS散度={max_js:.4f}",
        }

    def get_correlation_report(self) -> Dict:
        """获取整体相关性报告"""
        confirmed_events = self._event_store.get_confirmed_events()
        if not confirmed_events:
            return {
                "total_events": 0,
                "analyzed_events": 0,
                "avg_correlation_score": 0.0,
                "avg_lead_time_days": None,
                "recommendations": ["无历史事件数据，无法分析相关性"],
            }

        correlations = []
        lead_times = []

        for event in confirmed_events:
            result = self.analyze_event_signal_correlation(event)
            if result["has_signals"]:
                correlations.append(result["correlation_score"])
                if result["lead_time_days"] is not None:
                    lead_times.append(result["lead_time_days"])

        avg_correlation = np.mean(correlations) if correlations else 0.0
        avg_lead_time = np.mean(lead_times) if lead_times else None

        recommendations = []
        if avg_correlation > 0.7:
            recommendations.append("历史事件与漂移信号相关性高，当前阈值设置合理")
        elif avg_correlation > 0.4:
            recommendations.append("历史事件与漂移信号存在中等相关性，建议微调阈值")
        else:
            recommendations.append("历史事件与漂移信号相关性弱，建议检查数据源或调整检测方法")

        if avg_lead_time and avg_lead_time > 3:
            recommendations.append(f"平均提前{avg_lead_time:.1f}天预警，时间充裕")

        return {
            "total_events": len(confirmed_events),
            "analyzed_events": len(correlations),
            "avg_correlation_score": avg_correlation,
            "avg_lead_time_days": avg_lead_time,
            "recommendations": recommendations,
        }


class AdaptiveEWMAController(EWMAController):
    """
    自适应 EWMA 控制器

    支持从历史事件学习自适应阈值
    """

    def __init__(
        self,
        name: str = "adaptive",
        lambda_: float = 0.3,
        L: float = 3.0,
        target: float = 0.0,
        sigma0: Optional[float] = None,
        history_size: int = 100,
        learner: Optional[AdaptiveThresholdLearner] = None,
    ):
        super().__init__(name, lambda_, L, target, sigma0, history_size)
        self._learner = learner
        self._use_adaptive = False

    def set_learner(self, learner: AdaptiveThresholdLearner) -> None:
        """设置学习器"""
        self._learner = learner
        self._update_from_learner()

    def _update_from_learner(self) -> None:
        """从学习器更新阈值"""
        if self._learner and self._learner.learned_thresholds:
            thresholds = self._learner.learned_thresholds
            # 更新 sigma0
            if thresholds.confidence > 0.5:
                # 使用学习到的阈值反推 sigma0
                # 基于 JS 散度的统计特性
                self.sigma0 = thresholds.js_warning_threshold / 3.0
                self._use_adaptive = True

    def enable_adaptive(self) -> None:
        """启用自适应模式"""
        self._update_from_learner()
        self._use_adaptive = True

    def disable_adaptive(self) -> None:
        """禁用自适应模式"""
        self._use_adaptive = False

    @property
    def is_adaptive_enabled(self) -> bool:
        """是否启用自适应"""
        return self._use_adaptive

    def get_status(self) -> Dict:
        """获取状态"""
        status = super().get_status()
        status["adaptive_enabled"] = self._use_adaptive
        if self._learner and self._learner.learned_thresholds:
            thresholds = self._learner.learned_thresholds
            status["learned_confidence"] = thresholds.confidence
            status["learned_sample_size"] = thresholds.sample_size
        return status


def create_sample_outbreak_events() -> List[OutbreakEvent]:
    """创建示例暴发事件数据"""
    events = [
        OutbreakEvent(
            event_id="OUT-2024-001",
            start_date=datetime(2024, 1, 15),
            end_date=datetime(2024, 1, 28),
            department="呼吸科",
            status=OutbreakStatus.CONFIRMED,
            severity=4,
            confirmed_cases=23,
            suspected_cases=8,
            notes="甲流暴发",
            labels=["流感", "呼吸道"],
        ),
        OutbreakEvent(
            event_id="OUT-2024-002",
            start_date=datetime(2024, 2, 10),
            end_date=datetime(2024, 2, 20),
            department="儿科",
            status=OutbreakStatus.CONFIRMED,
            severity=3,
            confirmed_cases=15,
            suspected_cases=5,
            notes="诺如病毒暴发",
            labels=["胃肠炎", "病毒"],
        ),
        OutbreakEvent(
            event_id="OUT-2024-003",
            start_date=datetime(2024, 3, 5),
            end_date=datetime(2024, 3, 15),
            department="感染科",
            status=OutbreakStatus.CONFIRMED,
            severity=5,
            confirmed_cases=35,
            suspected_cases=12,
            notes="新冠变异株暴发",
            labels=["新冠", "呼吸道"],
        ),
    ]
    return events


if __name__ == "__main__":
    # 测试代码
    print("=== 异常基线自动标注测试 ===\n")

    # 创建学习器
    learner = AdaptiveThresholdLearner()

    # 添加示例事件
    sample_events = create_sample_outbreak_events()
    learner.event_store.add_batch(sample_events)
    print(f"添加了 {len(sample_events)} 个示例暴发事件")

    # 模拟漂移信号数据
    np.random.seed(42)
    for event in sample_events:
        # 事件前窗口期 - 高信号
        for i in range(7):
            date = event.start_date - timedelta(days=7-i)
            js_div = 0.2 + np.random.rand() * 0.15  # 较高的漂移
            learner.signal_collector.add(DriftSignal(
                date=date,
                department=event.department,
                js_divergence=js_div,
                ewma_value=js_div * 0.9,
                z_score=(js_div - 0.1) / 0.05,
                is_anomaly=js_div > 0.2,
                alert_level="warning" if js_div > 0.25 else "concern",
            ))

        # 事件期间 - 最高信号
        event_days = 14
        for i in range(event_days):
            date = event.start_date + timedelta(days=i)
            js_div = 0.25 + np.random.rand() * 0.2  # 更高的漂移
            learner.signal_collector.add(DriftSignal(
                date=date,
                department=event.department,
                js_divergence=js_div,
                ewma_value=js_div * 0.9,
                z_score=(js_div - 0.1) / 0.05,
                is_anomaly=True,
                alert_level="urgent" if js_div > 0.35 else "warning",
            ))

        # 事件后 - 恢复正常
        for i in range(7):
            date = event.end_date + timedelta(days=1+i) if event.end_date else event.start_date + timedelta(days=21+i)
            js_div = 0.08 + np.random.rand() * 0.05  # 正常水平
            learner.signal_collector.add(DriftSignal(
                date=date,
                department=event.department,
                js_divergence=js_div,
                ewma_value=js_div * 0.9,
                z_score=(js_div - 0.1) / 0.05,
                is_anomaly=False,
                alert_level="normal",
            ))

    print(f"添加了 {len(learner.signal_collector)} 个漂移信号")

    # 学习阈值
    print("\n【学习阈值】")
    thresholds = learner.learn_thresholds()
    print(f"  关注阈值: {thresholds.js_concern_threshold:.4f}")
    print(f"  警告阈值: {thresholds.js_warning_threshold:.4f}")
    print(f"  紧急阈值: {thresholds.js_urgent_threshold:.4f}")
    print(f"  置信度: {thresholds.confidence:.2f}")
    print(f"  样本数: {thresholds.sample_size}")

    # 相关性分析
    print("\n【相关性分析】")
    report = learner.get_correlation_report()
    print(f"  分析事件数: {report['analyzed_events']}")
    print(f"  平均相关性得分: {report['avg_correlation_score']:.4f}")
    print(f"  平均提前预警天数: {report.get('avg_lead_time_days', 'N/A')}")
    for rec in report['recommendations']:
        print(f"  - {rec}")

    # 测试自适应 EWMA 控制器
    print("\n【自适应 EWMA 控制器测试】")
    adaptive_ctrl = AdaptiveEWMAController(name="adaptive-test")
    adaptive_ctrl.set_learner(learner)
    adaptive_ctrl.enable_adaptive()

    for i in range(10):
        date = datetime(2024, 4, 1 + i)
        value = 0.15 + np.random.rand() * 0.1
        result = adaptive_ctrl.add(date, value)
        status = "自适应" if adaptive_ctrl.is_adaptive_enabled else "静态"
        print(f"  Day {i+1}: value={value:.4f}, EWMA={result.ewma:.4f}, [{status}]")

    ctrl_status = adaptive_ctrl.get_status()
    print(f"\n控制器状态: {ctrl_status}")