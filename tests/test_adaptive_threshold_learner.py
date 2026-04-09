"""
异常基线自动标注测试
测试自适应阈值学习、事件信号关联分析等功能
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
import sys
import os
import json

# 添加 src/python 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from adaptive_threshold_learner import (
    AdaptiveThresholdLearner,
    AdaptiveEWMAController,
    OutbreakEvent,
    OutbreakEventStore,
    DriftSignal,
    DriftSignalCollector,
    LearnedThresholds,
    OutbreakStatus,
    create_sample_outbreak_events,
)


class TestOutbreakEvent:
    """测试暴发事件"""

    def test_event_creation(self):
        """测试事件创建"""
        event = OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            end_date=datetime(2024, 1, 15),
            department="呼吸科",
            status=OutbreakStatus.CONFIRMED,
            severity=4,
            confirmed_cases=10,
            suspected_cases=5,
        )

        assert event.event_id == "TEST-001"
        assert event.department == "呼吸科"
        assert event.status == OutbreakStatus.CONFIRMED
        assert event.severity == 4

    def test_event_to_dict(self):
        """测试事件转字典"""
        event = OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            status=OutbreakStatus.CONFIRMED,
        )

        data = event.to_dict()
        assert data["event_id"] == "TEST-001"
        assert data["status"] == "confirmed"
        assert "start_date" in data

    def test_event_from_dict(self):
        """测试从字典创建事件"""
        data = {
            "event_id": "TEST-001",
            "start_date": "2024-01-01T00:00:00",
            "end_date": "2024-01-15T00:00:00",
            "department": "呼吸科",
            "status": "confirmed",
            "severity": 4,
            "confirmed_cases": 10,
            "suspected_cases": 5,
            "notes": "测试",
            "labels": ["流感"],
        }

        event = OutbreakEvent.from_dict(data)
        assert event.event_id == "TEST-001"
        assert event.department == "呼吸科"
        assert event.severity == 4


class TestDriftSignal:
    """测试漂移信号"""

    def test_signal_creation(self):
        """测试信号创建"""
        signal = DriftSignal(
            date=datetime(2024, 1, 1),
            department="呼吸科",
            js_divergence=0.25,
            ewma_value=0.22,
            z_score=2.5,
            is_anomaly=True,
            alert_level="warning",
        )

        assert signal.js_divergence == 0.25
        assert signal.is_anomaly is True
        assert signal.alert_level == "warning"


class TestOutbreakEventStore:
    """测试事件存储器"""

    def test_add_and_query(self):
        """测试添加和查询"""
        store = OutbreakEventStore()

        event1 = OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            end_date=datetime(2024, 1, 15),
            department="呼吸科",
            status=OutbreakStatus.CONFIRMED,
        )
        event2 = OutbreakEvent(
            event_id="TEST-002",
            start_date=datetime(2024, 2, 1),
            end_date=datetime(2024, 2, 15),
            department="儿科",
            status=OutbreakStatus.CONFIRMED,
        )

        store.add(event1)
        store.add(event2)

        assert len(store) == 2

        # 测试范围查询
        events = store.get_events_in_range(
            datetime(2024, 1, 1),
            datetime(2024, 1, 31),
        )
        assert len(events) == 1
        assert events[0].event_id == "TEST-001"

    def test_confirmed_events(self):
        """测试已确认事件查询"""
        store = OutbreakEventStore()

        store.add(OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            status=OutbreakStatus.CONFIRMED,
        ))
        store.add(OutbreakEvent(
            event_id="TEST-002",
            start_date=datetime(2024, 2, 1),
            status=OutbreakStatus.SUSPECTED,
        ))

        confirmed = store.get_confirmed_events()
        assert len(confirmed) == 1
        assert confirmed[0].event_id == "TEST-001"

    def test_save_and_load(self, tmp_path):
        """测试保存和加载"""
        store = OutbreakEventStore()
        store.add(OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            status=OutbreakStatus.CONFIRMED,
        ))

        filepath = tmp_path / "events.json"
        store.save_to_file(str(filepath))

        new_store = OutbreakEventStore()
        new_store.load_from_file(str(filepath))

        assert len(new_store) == 1
        assert new_store._events[0].event_id == "TEST-001"


class TestDriftSignalCollector:
    """测试漂移信号收集器"""

    def test_add_and_query(self):
        """测试添加和查询"""
        collector = DriftSignalCollector()

        for i in range(10):
            signal = DriftSignal(
                date=datetime(2024, 1, i + 1),
                department="呼吸科",
                js_divergence=0.1 + i * 0.02,
                ewma_value=0.1 + i * 0.02,
                z_score=i * 0.3,
                is_anomaly=i >= 7,
                alert_level="warning" if i >= 7 else "normal",
            )
            collector.add(signal)

        assert len(collector) == 10

        # 测试范围查询
        signals = collector.get_signals_in_range(
            datetime(2024, 1, 3),
            datetime(2024, 1, 7),
        )
        assert len(signals) == 5

    def test_anomaly_signals(self):
        """测试异常信号查询"""
        collector = DriftSignalCollector()

        for i in range(10):
            signal = DriftSignal(
                date=datetime(2024, 1, i + 1),
                department="呼吸科",
                js_divergence=0.1 + i * 0.02,
                ewma_value=0.1 + i * 0.02,
                z_score=i * 0.3,
                is_anomaly=i >= 7,
                alert_level="warning" if i >= 7 else "normal",
            )
            collector.add(signal)

        anomalies = collector.get_anomaly_signals()
        assert len(anomalies) == 3  # 第8、9、10天


class TestAdaptiveThresholdLearner:
    """测试自适应阈值学习器"""

    def test_initialization(self):
        """测试初始化"""
        learner = AdaptiveThresholdLearner()

        assert learner.event_store is not None
        assert learner.signal_collector is not None
        assert learner.learned_thresholds is None

    def test_learn_with_insufficient_data(self):
        """测试数据不足时的学习"""
        learner = AdaptiveThresholdLearner()

        # 添加少量事件
        learner.event_store.add(OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            status=OutbreakStatus.CONFIRMED,
        ))

        # 学习（数据不足）
        thresholds = learner.learn_thresholds(min_confirmed_events=3)

        assert thresholds.confidence < 1.0
        assert thresholds.sample_size < 10

    def test_learn_with_sufficient_data(self):
        """测试数据充足时的学习"""
        learner = AdaptiveThresholdLearner()

        # 添加多个事件（使用 timedelta 避免日期越界）
        base_dates = [
            datetime(2024, 1, 1),
            datetime(2024, 2, 1),
            datetime(2024, 3, 1),
            datetime(2024, 4, 1),
            datetime(2024, 5, 1),
        ]
        for i, base_date in enumerate(base_dates):
            event = OutbreakEvent(
                event_id=f"TEST-{i:03d}",
                start_date=base_date,
                end_date=base_date + timedelta(days=14),
                department="呼吸科",
                status=OutbreakStatus.CONFIRMED,
                severity=3,
                confirmed_cases=10,
            )
            learner.event_store.add(event)

        # 添加对应的漂移信号
        np.random.seed(42)
        for event in learner.event_store:
            # 事件前高信号
            for j in range(7):
                date = event.start_date - timedelta(days=7-j)
                js_div = 0.2 + np.random.rand() * 0.15
                learner.signal_collector.add(DriftSignal(
                    date=date,
                    department=event.department,
                    js_divergence=js_div,
                    ewma_value=js_div * 0.9,
                    z_score=2.0 + np.random.rand(),
                    is_anomaly=True,
                    alert_level="warning",
                ))

            # 事件期间
            for j in range(14):
                date = event.start_date + timedelta(days=j)
                js_div = 0.25 + np.random.rand() * 0.2
                learner.signal_collector.add(DriftSignal(
                    date=date,
                    department=event.department,
                    js_divergence=js_div,
                    ewma_value=js_div * 0.9,
                    z_score=3.0 + np.random.rand(),
                    is_anomaly=True,
                    alert_level="urgent",
                ))

        # 学习阈值
        thresholds = learner.learn_thresholds(min_confirmed_events=3)

        assert thresholds.js_concern_threshold > 0
        assert thresholds.js_warning_threshold > thresholds.js_concern_threshold
        assert thresholds.js_urgent_threshold > thresholds.js_warning_threshold
        assert thresholds.confidence > 0
        assert thresholds.sample_size > 0

    def test_event_signal_correlation(self):
        """测试事件信号相关性分析"""
        learner = AdaptiveThresholdLearner()

        # 添加事件
        event = OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 15),
            end_date=datetime(2024, 1, 28),
            department="呼吸科",
            status=OutbreakStatus.CONFIRMED,
            severity=4,
        )
        learner.event_store.add(event)

        # 添加信号
        for i in range(7):
            date = datetime(2024, 1, 10 + i)
            js_div = 0.2 + np.random.rand() * 0.1
            learner.signal_collector.add(DriftSignal(
                date=date,
                department="呼吸科",
                js_divergence=js_div,
                ewma_value=js_div * 0.9,
                z_score=2.5,
                is_anomaly=js_div > 0.25,
                alert_level="warning",
            ))

        # 分析相关性
        result = learner.analyze_event_signal_correlation(event)

        assert result["event_id"] == "TEST-001"
        assert result["has_signals"] is True
        assert result["signal_count"] == 7
        assert result["correlation_score"] > 0

    def test_correlation_report(self):
        """测试相关性报告"""
        learner = AdaptiveThresholdLearner()

        # 添加多个事件（使用不同的月份避免日期越界）
        base_dates = [
            datetime(2024, 1, 1),
            datetime(2024, 2, 15),
            datetime(2024, 4, 1),
        ]
        for i, base_date in enumerate(base_dates):
            event = OutbreakEvent(
                event_id=f"TEST-{i:03d}",
                start_date=base_date,
                department="呼吸科",
                status=OutbreakStatus.CONFIRMED,
            )
            learner.event_store.add(event)

            # 添加信号
            for j in range(5):
                date = event.start_date - timedelta(days=5-j)
                learner.signal_collector.add(DriftSignal(
                    date=date,
                    department="呼吸科",
                    js_divergence=0.25,
                    ewma_value=0.22,
                    z_score=2.5,
                    is_anomaly=True,
                    alert_level="warning",
                ))

        report = learner.get_correlation_report()

        assert "total_events" in report
        assert "analyzed_events" in report
        assert "avg_correlation_score" in report
        assert "recommendations" in report
        assert isinstance(report["recommendations"], list)


class TestAdaptiveEWMAController:
    """测试自适应 EWMA 控制器"""

    def test_initialization(self):
        """测试初始化"""
        ctrl = AdaptiveEWMAController(name="test")

        assert ctrl.name == "test"
        assert ctrl.is_adaptive_enabled is False

    def test_set_learner(self):
        """测试设置学习器"""
        learner = AdaptiveThresholdLearner()
        ctrl = AdaptiveEWMAController(name="test")

        ctrl.set_learner(learner)
        assert ctrl._learner is learner

    def test_enable_adaptive(self):
        """测试启用自适应"""
        learner = AdaptiveThresholdLearner()

        # 添加数据并学习（使用不同的月份）
        base_dates = [
            datetime(2024, 1, 1),
            datetime(2024, 2, 15),
            datetime(2024, 4, 1),
            datetime(2024, 5, 15),
            datetime(2024, 7, 1),
        ]
        for i, base_date in enumerate(base_dates):
            event = OutbreakEvent(
                event_id=f"TEST-{i:03d}",
                start_date=base_date,
                department="呼吸科",
                status=OutbreakStatus.CONFIRMED,
            )
            learner.event_store.add(event)

            for j in range(5):
                date = event.start_date - timedelta(days=5-j)
                learner.signal_collector.add(DriftSignal(
                    date=date,
                    department="呼吸科",
                    js_divergence=0.25,
                    ewma_value=0.22,
                    z_score=2.5,
                    is_anomaly=True,
                    alert_level="warning",
                ))

        learner.learn_thresholds()

        ctrl = AdaptiveEWMAController(name="test")
        ctrl.set_learner(learner)
        ctrl.enable_adaptive()

        assert ctrl.is_adaptive_enabled is True

    def test_disable_adaptive(self):
        """测试禁用自适应"""
        ctrl = AdaptiveEWMAController(name="test")
        ctrl.enable_adaptive()
        assert ctrl.is_adaptive_enabled is True

        ctrl.disable_adaptive()
        assert ctrl.is_adaptive_enabled is False

    def test_get_status(self):
        """测试获取状态"""
        learner = AdaptiveThresholdLearner()
        ctrl = AdaptiveEWMAController(name="test")
        ctrl.set_learner(learner)

        status = ctrl.get_status()
        assert "adaptive_enabled" in status
        assert status["adaptive_enabled"] is False


class TestLearnedThresholds:
    """测试学习到的阈值"""

    def test_to_dict(self):
        """测试转字典"""
        thresholds = LearnedThresholds(
            js_concern_threshold=0.15,
            js_warning_threshold=0.25,
            js_urgent_threshold=0.35,
            confidence=0.8,
            sample_size=100,
        )

        data = thresholds.to_dict()
        assert data["js_concern_threshold"] == 0.15
        assert data["confidence"] == 0.8
        assert data["sample_size"] == 100

    def test_from_dict(self):
        """测试从字典创建"""
        data = {
            "js_concern_threshold": 0.15,
            "js_warning_threshold": 0.25,
            "js_urgent_threshold": 0.35,
            "zscore_warning": 2.0,
            "zscore_urgent": 3.0,
            "consecutive_concern_limit": 3,
            "consecutive_warning_limit": 2,
            "confidence": 0.8,
            "sample_size": 100,
            "learned_at": "2024-01-01T00:00:00",
        }

        thresholds = LearnedThresholds.from_dict(data)
        assert thresholds.js_concern_threshold == 0.15
        assert thresholds.confidence == 0.8


class TestEdgeCases:
    """边界情况测试"""

    def test_empty_event_store(self):
        """测试空事件存储"""
        learner = AdaptiveThresholdLearner()
        thresholds = learner.learn_thresholds()

        assert thresholds is not None
        assert thresholds.confidence == 0.0

    def test_event_without_signals(self):
        """测试无信号的事件"""
        learner = AdaptiveThresholdLearner()

        event = OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            department="呼吸科",
            status=OutbreakStatus.CONFIRMED,
        )
        learner.event_store.add(event)

        result = learner.analyze_event_signal_correlation(event)
        assert result["has_signals"] is False
        assert result["correlation_score"] == 0.0

    def test_multiple_departments(self):
        """测试多科室处理"""
        learner = AdaptiveThresholdLearner()

        event1 = OutbreakEvent(
            event_id="TEST-001",
            start_date=datetime(2024, 1, 1),
            department="呼吸科",
            status=OutbreakStatus.CONFIRMED,
        )
        event2 = OutbreakEvent(
            event_id="TEST-002",
            start_date=datetime(2024, 1, 15),
            department="儿科",
            status=OutbreakStatus.CONFIRMED,
        )
        learner.event_store.add(event1)
        learner.event_store.add(event2)

        # 添加信号
        for i in range(5):
            learner.signal_collector.add(DriftSignal(
                date=datetime(2024, 1, 1 + i),
                department="呼吸科",
                js_divergence=0.25,
                ewma_value=0.22,
                z_score=2.5,
                is_anomaly=True,
                alert_level="warning",
            ))
            learner.signal_collector.add(DriftSignal(
                date=datetime(2024, 1, 15 + i),
                department="儿科",
                js_divergence=0.2,
                ewma_value=0.18,
                z_score=2.0,
                is_anomaly=True,
                alert_level="concern",
            ))

        # 按科室分析
        result1 = learner.analyze_event_signal_correlation(event1)
        result2 = learner.analyze_event_signal_correlation(event2)

        assert result1["has_signals"] is True
        assert result2["has_signals"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])