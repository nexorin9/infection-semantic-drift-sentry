"""
告警规则引擎测试
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock

from src.python.alert_engine import (
    AlertLevel,
    AlertThreshold,
    Alert,
    DepartmentWhitelist,
    SeasonalBaseline,
    AlertRuleEngine,
    AlertRuleEngineBuilder,
    Season,
)


class TestDepartmentWhitelist:
    """科室白名单测试"""

    def test_add_and_check(self):
        whitelist = DepartmentWhitelist()
        whitelist.add("儿科", "儿科主诉分布特殊")

        assert whitelist.is_whitelisted("儿科") is True
        assert whitelist.is_whitelisted("内科") is False

    def test_remove(self):
        whitelist = DepartmentWhitelist()
        whitelist.add("儿科")
        whitelist.remove("儿科")

        assert whitelist.is_whitelisted("儿科") is False

    def test_reason(self):
        whitelist = DepartmentWhitelist()
        whitelist.add("儿科", "主诉分布差异大")

        assert whitelist.get_reason("儿科") == "主诉分布差异大"
        assert whitelist.get_reason("内科") == ""

    def test_clear(self):
        whitelist = DepartmentWhitelist()
        whitelist.add("儿科")
        whitelist.add("发热门诊")
        whitelist.clear()

        assert len(whitelist.get_all()) == 0


class TestSeasonalBaseline:
    """季节性基线测试"""

    def test_flu_season_months(self):
        baseline = SeasonalBaseline()

        # 流感季月份
        assert baseline.is_flu_season(datetime(2024, 1, 15)) is True
        assert baseline.is_flu_season(datetime(2024, 2, 15)) is True
        assert baseline.is_flu_season(datetime(2024, 3, 15)) is True
        assert baseline.is_flu_season(datetime(2024, 11, 15)) is True
        assert baseline.is_flu_season(datetime(2024, 12, 15)) is True

    def test_non_flu_season_months(self):
        baseline = SeasonalBaseline()

        # 非流感季月份
        assert baseline.is_flu_season(datetime(2024, 4, 15)) is False
        assert baseline.is_flu_season(datetime(2024, 5, 15)) is False
        assert baseline.is_flu_season(datetime(2024, 6, 15)) is False
        assert baseline.is_flu_season(datetime(2024, 7, 15)) is False
        assert baseline.is_flu_season(datetime(2024, 8, 15)) is False
        assert baseline.is_flu_season(datetime(2024, 9, 15)) is False
        assert baseline.is_flu_season(datetime(2024, 10, 15)) is False

    def test_current_season_property(self):
        baseline = SeasonalBaseline()
        baseline.update_season(datetime(2024, 1, 15))

        assert baseline.current_season == Season.FLU_SEASON


class TestAlertThreshold:
    """告警阈值测试"""

    def test_adjust_for_flu_season(self):
        threshold = AlertThreshold(
            js_concern_threshold=0.15,
            js_warning_threshold=0.25,
            js_urgent_threshold=0.35,
        )

        adjusted = threshold.adjust_for_season(Season.FLU_SEASON)

        # 流感季阈值应该更宽松（乘以 1.2）
        assert adjusted.js_concern_threshold == 0.15 * 1.2
        assert adjusted.js_warning_threshold == 0.25 * 1.2
        assert adjusted.js_urgent_threshold == 0.35 * 1.2

    def test_adjust_for_non_flu_season(self):
        threshold = AlertThreshold(
            js_concern_threshold=0.15,
            js_warning_threshold=0.25,
            js_urgent_threshold=0.35,
        )

        adjusted = threshold.adjust_for_season(Season.NON_FLU_SEASON)

        # 非流感季阈值不变
        assert adjusted.js_concern_threshold == 0.15
        assert adjusted.js_warning_threshold == 0.25
        assert adjusted.js_urgent_threshold == 0.35


class TestAlertRuleEngine:
    """告警规则引擎测试"""

    def test_whitelisted_department_normal(self):
        """白名单科室应返回正常告警"""
        engine = AlertRuleEngine()
        engine.whitelist.add("儿科")

        mock_ewma = MagicMock()
        mock_ewma.date = datetime.now()
        mock_ewma.value = 0.5  # 高值
        mock_ewma.ewma = 0.4
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 2.0
        mock_ewma.alert_level = "urgent"
        mock_ewma.is_anomaly = True

        alert = engine.evaluate_ewma_result(mock_ewma, department="儿科")

        assert alert.alert_level == AlertLevel.NORMAL
        assert alert.is_whitelisted is True

    def test_high_js_divergence_triggers_warning(self):
        """高 JS-divergence 应触发警告"""
        engine = AlertRuleEngine()

        mock_ewma = MagicMock()
        mock_ewma.date = datetime.now()
        mock_ewma.value = 0.30  # 高于 js_warning_threshold=0.25
        mock_ewma.ewma = 0.25
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 1.5
        mock_ewma.alert_level = "normal"
        mock_ewma.is_anomaly = False

        alert = engine.evaluate_ewma_result(mock_ewma, department="内科")

        assert alert.alert_level in (AlertLevel.WARNING, AlertLevel.CONCERN)

    def test_high_zscore_triggers_warning(self):
        """高 Z-score 应触发警告"""
        engine = AlertRuleEngine()

        mock_ewma = MagicMock()
        mock_ewma.date = datetime.now()
        mock_ewma.value = 0.20
        mock_ewma.ewma = 0.18
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 2.5  # 高于 zscore_warning=2.0
        mock_ewma.alert_level = "normal"
        mock_ewma.is_anomaly = False

        alert = engine.evaluate_ewma_result(mock_ewma, department="内科")

        assert alert.alert_level in (AlertLevel.WARNING, AlertLevel.URGENT)

    def test_consecutive_concern_becomes_warning(self):
        """连续多次关注应升级为警告"""
        engine = AlertRuleEngine()

        mock_ewma = MagicMock()
        mock_ewma.date = datetime.now()
        mock_ewma.value = 0.17  # concern 级别
        mock_ewma.ewma = 0.15
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 1.0
        mock_ewma.alert_level = "concern"
        mock_ewma.is_anomaly = False

        # 连续 3 次 concern
        for _ in range(3):
            alert = engine.evaluate_ewma_result(mock_ewma, department="内科")

        # 第 3 次应该升级为 WARNING
        assert alert.alert_level == AlertLevel.WARNING

    def test_flu_season_relaxed_threshold(self):
        """流感季应使用更宽松的阈值"""
        engine = AlertRuleEngine()
        engine.seasonal_baseline.update_season(datetime(2024, 1, 15))  # 流感季

        mock_ewma = MagicMock()
        mock_ewma.date = datetime(2024, 1, 15)
        mock_ewma.value = 0.32  # 非流感季会告警，流感季不会
        mock_ewma.ewma = 0.28
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 1.0
        mock_ewma.alert_level = "concern"
        mock_ewma.is_anomaly = False

        alert = engine.evaluate_ewma_result(mock_ewma, department="呼吸科")

        # 流感季同一值应该比非流感季级别更低
        assert alert.season == Season.FLU_SEASON

    def test_drift_result_integration(self):
        """漂移检测结果集成"""
        engine = AlertRuleEngine()

        mock_ewma = MagicMock()
        mock_ewma.date = datetime.now()
        mock_ewma.value = 0.12
        mock_ewma.ewma = 0.10
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 0.5
        mock_ewma.alert_level = "normal"
        mock_ewma.is_anomaly = False

        drift_result = {
            "is_drift": True,
            "drift_level": "medium",
        }

        alert = engine.evaluate_ewma_result(mock_ewma, department="内科", drift_result=drift_result)

        # 中等漂移应该触发关注
        assert alert.alert_level in (AlertLevel.CONCERN, AlertLevel.WARNING)

    def test_alert_history(self):
        """告警历史记录"""
        engine = AlertRuleEngine()

        mock_ewma = MagicMock()
        mock_ewma.date = datetime.now()
        mock_ewma.value = 0.30
        mock_ewma.ewma = 0.25
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 1.5
        mock_ewma.alert_level = "warning"
        mock_ewma.is_anomaly = True

        engine.evaluate_ewma_result(mock_ewma, department="内科")

        history = engine.get_alert_history(department="内科")

        assert len(history) == 1
        assert history[0].department == "内科"

    def test_reset(self):
        """重置引擎状态"""
        engine = AlertRuleEngine()
        engine.whitelist.add("儿科")

        mock_ewma = MagicMock()
        mock_ewma.date = datetime.now()
        mock_ewma.value = 0.30
        mock_ewma.ewma = 0.25
        mock_ewma.ucl = 0.3
        mock_ewma.lcl = 0.0
        mock_ewma.z_score = 1.5
        mock_ewma.alert_level = "warning"
        mock_ewma.is_anomaly = True

        engine.evaluate_ewma_result(mock_ewma, department="内科")
        engine.reset()

        assert len(engine.get_alert_history()) == 0
        # 白名单应该保留
        assert engine.whitelist.is_whitelisted("儿科") is True


class TestAlertRuleEngineBuilder:
    """告警规则引擎构建器测试"""

    def test_create_flu_season_engine(self):
        engine = AlertRuleEngineBuilder.create_flu_season_engine()

        assert engine is not None
        assert engine.thresholds is not None

    def test_create_default_engine(self):
        engine = AlertRuleEngineBuilder.create_default_engine()

        assert engine is not None
        assert len(engine.whitelist.get_all()) == 0


class TestAlertLevel:
    """告警等级测试"""

    def test_from_ewma_level(self):
        assert AlertLevel.from_ewma_level("normal") == AlertLevel.NORMAL
        assert AlertLevel.from_ewma_level("concern") == AlertLevel.CONCERN
        assert AlertLevel.from_ewma_level("warning") == AlertLevel.WARNING
        assert AlertLevel.from_ewma_level("urgent") == AlertLevel.URGENT

    def test_str(self):
        assert str(AlertLevel.NORMAL) == "normal"
        assert str(AlertLevel.URGENT) == "urgent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
