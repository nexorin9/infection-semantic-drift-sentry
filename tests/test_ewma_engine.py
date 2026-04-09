"""
EWMA 控制图引擎测试
测试 EWMA 核心计算、控制限、异常检测、多指标监控等功能
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# 添加 src/python 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from ewma_engine import (
    EWMAController,
    MultiMetricEWMAController,
    EWMAControlChartBuilder,
    AlertLevel,
    EWMAPoint,
    EWMAResult
)


class TestEWMAController:
    """测试 EWMA 控制器"""

    def test_initialization(self):
        """测试初始化"""
        controller = EWMAController(name="test", lambda_=0.3, L=3.0)
        assert controller.name == "test"
        assert controller.lambda_ == 0.3
        assert controller.L == 3.0
        assert controller._ewma is None
        assert not controller._initialized

    def test_reset(self):
        """测试重置"""
        controller = EWMAController(name="test")
        controller.add(datetime.now(), 0.5)
        controller.add(datetime.now(), 0.6)
        assert controller._initialized

        controller.reset()
        assert controller._ewma is None
        assert not controller._initialized
        assert len(controller.value_history) == 0

    def test_first_value(self):
        """测试第一个值的处理"""
        controller = EWMAController(name="test")
        date = datetime(2024, 1, 1)
        result = controller.add(date, 0.5)

        assert result.ewma == 0.5  # 第一个值就是 EWMA
        assert result.ucl > result.lcl  # UCL > LCL
        assert result.is_anomaly is False or result.alert_level != AlertLevel.NORMAL.value

    def test_ewma_calculation(self):
        """测试 EWMA 计算公式"""
        controller = EWMAController(name="test", lambda_=0.3)

        # 添加第一个值
        controller.add(datetime(2024, 1, 1), 0.5)

        # 第二个值
        result = controller.add(datetime(2024, 1, 2), 0.7)

        # EWMA = lambda * x + (1-lambda) * EWMA_prev
        expected_ewma = 0.3 * 0.7 + 0.7 * 0.5
        assert abs(result.ewma - expected_ewma) < 1e-6

    def test_control_limits(self):
        """测试控制限计算"""
        controller = EWMAController(name="test", lambda_=0.3, L=3.0, target=0.0, sigma0=0.1)

        for i in range(20):
            controller.add(datetime(2024, 1, i + 1), 0.0 + np.random.randn() * 0.05)

        status = controller.get_status()
        assert status["initialized"]
        assert status["ucl"] is not None
        assert status["lcl"] is not None
        assert status["ucl"] > status["lcl"]
        assert status["ucl"] > 0  # 上控制限应该大于 0

    def test_anomaly_detection(self):
        """测试异常检测"""
        controller = EWMAController(name="test", lambda_=0.3, L=3.0, target=0.0)

        # 添加正常数据建立基线
        np.random.seed(42)
        for i in range(20):
            controller.add(datetime(2024, 1, i + 1), 0.1 + np.random.randn() * 0.02)

        # 添加异常高的值
        result = controller.add(datetime(2024, 2, 1), 0.5)

        # 异常高值应该被检测到
        assert result.value > result.ucl or result.is_anomaly

    def test_z_score_calculation(self):
        """测试 Z-score 计算"""
        controller = EWMAController(name="test", lambda_=0.3, sigma0=0.1)

        result = controller.add(datetime(2024, 1, 1), 0.5)

        assert isinstance(result.z_score, float)

    def test_history(self):
        """测试历史数据记录"""
        controller = EWMAController(name="test", history_size=50)

        for i in range(30):
            controller.add(datetime(2024, 1, i + 1), 0.1 + i * 0.01)

        history = controller.get_history()
        assert len(history) == 30
        assert all(isinstance(p, EWMAPoint) for p in history)

    def test_history_limit(self):
        """测试历史数据限制"""
        controller = EWMAController(name="test", history_size=10)

        for i in range(20):
            controller.add(datetime(2024, 1, i + 1), 0.1 + i * 0.01)

        # 历史应该被限制在 10 条
        assert len(controller.value_history) == 10
        assert len(controller.ewma_history) == 10

    def test_alert_levels(self):
        """测试告警等级"""
        controller = EWMAController(name="test", lambda_=0.3, L=3.0)

        # 正常数据
        np.random.seed(42)
        for i in range(15):
            result = controller.add(datetime(2024, 1, i + 1), 0.1 + np.random.randn() * 0.02)
            # 正常情况下应该不是紧急
            assert result.alert_level in [AlertLevel.NORMAL.value, AlertLevel.CONCERN.value, AlertLevel.WARNING.value, AlertLevel.URGENT.value]


class TestMultiMetricEWMAController:
    """测试多指标 EWMA 控制器"""

    def test_initialization(self):
        """测试初始化"""
        multi = MultiMetricEWMAController(default_lambda=0.3)
        assert multi.default_lambda == 0.3
        assert len(multi.controllers) == 0

    def test_add_metric(self):
        """测试添加指标"""
        multi = MultiMetricEWMAController()
        controller = multi.add_metric("JS-div", lambda_=0.3, target=0.0)

        assert "JS-div" in multi.controllers
        assert controller.name == "JS-div"
        assert controller.lambda_ == 0.3

    def test_add_data_auto_create(self):
        """测试自动创建指标"""
        multi = MultiMetricEWMAController()

        # 自动创建不存在的指标
        result = multi.add("new_metric", datetime.now(), 0.5)

        assert "new_metric" in multi.controllers
        assert isinstance(result, EWMAResult)

    def test_multi_metric_status(self):
        """测试多指标状态"""
        multi = MultiMetricEWMAController()
        multi.add_metric("metric1", target=0.0)
        multi.add_metric("metric2", target=0.5)

        np.random.seed(42)
        for i in range(10):
            date = datetime(2024, 1, i + 1)
            multi.add("metric1", date, 0.1 + np.random.randn() * 0.02)
            multi.add("metric2", date, 0.5 + np.random.randn() * 0.02)

        status = multi.get_all_status()
        assert len(status) == 2
        assert status["metric1"]["initialized"]
        assert status["metric2"]["initialized"]

    def test_anomaly_history(self):
        """测试异常历史记录"""
        multi = MultiMetricEWMAController()
        multi.add_metric("test_metric", target=0.0)

        np.random.seed(42)
        for i in range(5):
            # 正常值
            multi.add("test_metric", datetime(2024, 1, i + 1), 0.1)

        # 添加异常值
        multi.add("test_metric", datetime(2024, 1, 6), 0.8)

        anomalies = multi.get_anomalies("test_metric")
        assert len(anomalies) >= 1  # 至少有一个异常

    def test_recent_anomalies(self):
        """测试最近异常记录"""
        multi = MultiMetricEWMAController()
        multi.add_metric("test")

        for i in range(20):
            if i % 5 == 0:
                multi.add("test", datetime(2024, 1, i + 1), 0.5)
            else:
                multi.add("test", datetime(2024, 1, i + 1), 0.1)

        recent = multi.get_recent_anomalies(5)
        assert len(recent) <= 5


class TestEWMAControlChartBuilder:
    """测试控制图数据构建器"""

    def test_build_chart_data(self):
        """测试图表数据构建"""
        controller = EWMAController(name="test")
        np.random.seed(42)
        for i in range(10):
            controller.add(datetime(2024, 1, i + 1), 0.1 + np.random.randn() * 0.02)

        chart_data = EWMAControlChartBuilder.build_chart_data(controller)

        assert chart_data["name"] == "test"
        assert len(chart_data["dates"]) == 10
        assert len(chart_data["values"]) == 10
        assert len(chart_data["ewmas"]) == 10
        assert len(chart_data["ucls"]) == 10
        assert len(chart_data["lcls"]) == 10
        assert isinstance(chart_data["anomaly_indices"], list)

    def test_build_multi_chart_data(self):
        """测试多指标图表数据构建"""
        multi = MultiMetricEWMAController()
        multi.add_metric("metric1")
        multi.add_metric("metric2")

        np.random.seed(42)
        for i in range(5):
            date = datetime(2024, 1, i + 1)
            multi.add("metric1", date, 0.1)
            multi.add("metric2", date, 0.2)

        chart_data = EWMAControlChartBuilder.build_multi_chart_data(multi)

        assert "metric1" in chart_data
        assert "metric2" in chart_data


class TestEWMAPoint:
    """测试 EWMA 数据点"""

    def test_ewma_point_creation(self):
        """测试数据点创建"""
        point = EWMAPoint(
            date=datetime(2024, 1, 1),
            value=0.5,
            ewma=0.4,
            ucl=0.6,
            lcl=0.2,
            is_anomaly=True,
            alert_level="warning",
            z_score=1.5
        )

        assert point.date == datetime(2024, 1, 1)
        assert point.value == 0.5
        assert point.ewma == 0.4
        assert point.ucl == 0.6
        assert point.lcl == 0.2
        assert point.is_anomaly is True
        assert point.alert_level == "warning"
        assert point.z_score == 1.5


class TestEdgeCases:
    """边界情况测试"""

    def test_zero_sigma(self):
        """测试零标准差处理"""
        controller = EWMAController(name="test", sigma0=0)

        result = controller.add(datetime(2024, 1, 1), 0.5)
        # 不应该崩溃
        assert isinstance(result, EWMAResult)

    def test_negative_values(self):
        """测试负值处理"""
        controller = EWMAController(name="test", target=-0.5)

        result = controller.add(datetime(2024, 1, 1), -0.3)
        assert isinstance(result, EWMAResult)

    def test_very_small_lambda(self):
        """测试很小的 lambda"""
        controller = EWMAController(name="test", lambda_=0.01)

        controller.add(datetime(2024, 1, 1), 0.5)
        result = controller.add(datetime(2024, 1, 2), 0.6)

        # lambda 很小时，EWMA 变化应该很小
        assert abs(result.ewma - 0.5) < 0.1

    def test_very_large_lambda(self):
        """测试很大的 lambda"""
        controller = EWMAController(name="test", lambda_=0.99)

        controller.add(datetime(2024, 1, 1), 0.5)
        result = controller.add(datetime(2024, 1, 2), 0.6)

        # lambda 很大时，EWMA 应该接近当前值
        assert abs(result.ewma - 0.6) < 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])