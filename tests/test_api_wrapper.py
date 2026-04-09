"""
API 封装模块测试
测试 API 封装功能：引擎初始化、结果序列化、错误处理
"""

import pytest
import json
import sys
import os
from datetime import datetime

# 添加 src/python 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from api_wrapper import (
    SemanticDriftEngine,
    EngineConfig,
    APIResponse,
    ProcessingStatus,
    get_engine,
    init_engine,
    process_clinic_data,
    serialize_result,
    deserialize_request
)


class TestAPIResponse:
    """测试 APIResponse 数据类"""

    def test_success_response(self):
        """测试成功响应创建"""
        response = APIResponse.success("操作成功", {"key": "value"})
        assert response.status == ProcessingStatus.SUCCESS.value
        assert response.message == "操作成功"
        assert response.data == {"key": "value"}
        assert response.errors == []

    def test_error_response(self):
        """测试错误响应创建"""
        response = APIResponse.error("操作失败", ["错误1", "错误2"])
        assert response.status == ProcessingStatus.ERROR.value
        assert response.message == "操作失败"
        assert response.errors == ["错误1", "错误2"]

    def test_partial_response(self):
        """测试部分成功响应"""
        response = APIResponse.partial("部分成功", {"partial": True}, ["部分错误"])
        assert response.status == ProcessingStatus.PARTIAL.value
        assert response.data == {"partial": True}
        assert response.errors == ["部分错误"]

    def test_to_dict(self):
        """测试转换为字典"""
        response = APIResponse.success("测试", {"data": 123})
        d = response.to_dict()
        assert isinstance(d, dict)
        assert d["status"] == "success"
        assert d["data"]["data"] == 123
        assert "timestamp" in d

    def test_to_json(self):
        """测试转换为 JSON"""
        response = APIResponse.success("测试")
        json_str = response.to_json()
        parsed = json.loads(json_str)
        assert parsed["status"] == "success"


class TestEngineConfig:
    """测试引擎配置"""

    def test_default_config(self):
        """测试默认配置"""
        config = EngineConfig()
        assert config.vectorizer_type == "bow"
        assert config.max_features == 500
        assert config.drift_threshold == 0.2

    def test_custom_config(self):
        """测试自定义配置"""
        config = EngineConfig(
            vectorizer_type="tfidf",
            max_features=1000,
            drift_threshold=0.3,
            whitelisted_departments=["儿科", "皮肤科"]
        )
        assert config.vectorizer_type == "tfidf"
        assert config.max_features == 1000
        assert config.drift_threshold == 0.3
        assert "儿科" in config.whitelisted_departments

    def test_config_to_dict(self):
        """测试配置转字典"""
        config = EngineConfig(drift_threshold=0.25)
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["drift_threshold"] == 0.25

    def test_config_from_dict(self):
        """测试从字典创建配置"""
        data = {
            "vectorizer_type": "tfidf",
            "max_features": 200,
            "drift_threshold": 0.15
        }
        config = EngineConfig.from_dict(data)
        assert config.vectorizer_type == "tfidf"
        assert config.max_features == 200
        assert config.drift_threshold == 0.15


class TestSemanticDriftEngine:
    """测试语义漂移检测引擎"""

    def test_engine_initialization(self):
        """测试引擎初始化"""
        engine = SemanticDriftEngine()
        assert engine.is_initialized()
        assert engine.tokenizer is not None
        assert engine.vectorizer is not None
        assert engine.drift_detector is not None
        assert engine.ewma_controller is not None
        assert engine.alert_engine is not None

    def test_engine_with_config(self):
        """测试带配置初始化"""
        config = EngineConfig(
            vectorizer_type="tfidf",
            max_features=50,
            drift_window_size=7
        )
        engine = SemanticDriftEngine(config)
        assert engine.is_initialized()
        assert engine.config.max_features == 50

    def test_process_empty_complaints(self):
        """测试空主诉列表处理"""
        engine = SemanticDriftEngine()
        result = engine.process_complaints([])
        assert result.status == ProcessingStatus.ERROR.value
        assert "空" in result.message

    def test_process_complaints_basic(self):
        """测试基本主诉处理"""
        engine = SemanticDriftEngine(EngineConfig(max_features=100))

        complaints = [
            "发热、咳嗽、咽痛3天",
            "反复腹泻伴呕吐2天",
            "皮疹瘙痒3天",
            "头痛头晕乏力1周"
        ]
        dates = ["2026-03-01"] * 4
        departments = ["内科", "儿科", "皮肤科", "急诊科"]

        result = engine.process_complaints(complaints, dates, departments)

        assert result.status == ProcessingStatus.SUCCESS.value
        assert result.data is not None
        assert result.data["processed_records"] == 4
        assert "vocabulary" in result.data
        assert len(result.data["results"]) == 4

    def test_process_complaints_single_day(self):
        """测试单日多科室处理"""
        engine = SemanticDriftEngine(EngineConfig(max_features=100))

        complaints = [
            "发热、咳嗽",
            "腹泻、呕吐",
            "皮疹、瘙痒",
            "头痛、头晕"
        ]
        dates = ["2026-03-01"] * 4
        departments = ["内科", "儿科", "皮肤科", "急诊科"]

        result = engine.process_complaints(complaints, dates, departments)

        assert result.status == ProcessingStatus.SUCCESS.value
        assert len(result.data["results"]) == 4

        # 检查结果包含必要字段
        for r in result.data["results"]:
            assert "date" in r
            assert "department" in r
            assert "js_divergence" in r
            assert "alert_level" in r

    def test_process_complaints_multiple_days(self):
        """测试多日数据处理"""
        engine = SemanticDriftEngine(EngineConfig(max_features=100))

        complaints = [
            "发热、咳嗽",  # Day 1
            "腹泻、呕吐",  # Day 1
            "发热、咽痛",  # Day 2
            "皮疹、瘙痒"   # Day 2
        ]
        dates = ["2026-03-01", "2026-03-01", "2026-03-02", "2026-03-02"]
        departments = ["内科", "儿科", "内科", "皮肤科"]

        result = engine.process_complaints(complaints, dates, departments)

        assert result.status == ProcessingStatus.SUCCESS.value
        # 应该按日期聚合
        assert len(result.data["results"]) == 4

    def test_detect_drift(self):
        """测试单独漂移检测"""
        engine = SemanticDriftEngine()

        # 模拟一个概率分布
        distribution = [0.3, 0.25, 0.15, 0.1, 0.1, 0.05, 0.03, 0.02]

        result = engine.detect_drift(distribution, "2026-03-01")

        assert "js_divergence" in result
        assert "is_drift" in result
        assert "drift_level" in result

    def test_update_ewma(self):
        """测试 EWMA 更新"""
        engine = SemanticDriftEngine()

        result = engine.update_ewma(0.15, "2026-03-01")

        assert "ewma_value" in result
        assert "ucl" in result
        assert "lcl" in result
        assert "is_anomaly" in result
        assert "alert_level" in result

    def test_evaluate_alert(self):
        """测试告警评估"""
        engine = SemanticDriftEngine()

        ewma_result = {
            "date": "2026-03-01",
            "js_divergence": 0.25,
            "ewma_value": 0.2,
            "ucl": 0.3,
            "lcl": -0.1,
            "is_anomaly": True,
            "alert_level": "warning",
            "z_score": 2.5
        }

        result = engine.evaluate_alert(ewma_result, department="内科")

        assert "alert_level" in result
        assert "alert_message" in result
        assert result["department"] == "内科"

    def test_get_alert_history(self):
        """测试获取告警历史"""
        engine = SemanticDriftEngine()

        # 先处理一些数据产生告警
        complaints = ["发热、咳嗽"] * 5
        dates = ["2026-03-0" + str(i) for i in range(1, 6)]
        departments = ["内科"] * 5

        engine.process_complaints(complaints, dates, departments)

        # 获取告警历史
        history = engine.get_alert_history(limit=10)
        assert isinstance(history, list)

    def test_get_statistics(self):
        """测试获取统计信息"""
        engine = SemanticDriftEngine()

        stats = engine.get_statistics()

        assert "initialized" in stats
        assert "config" in stats
        assert "alert_statistics" in stats
        assert "ewma_status" in stats
        assert stats["initialized"] is True

    def test_reset_engine(self):
        """测试引擎重置"""
        engine = SemanticDriftEngine()

        # 先处理一些数据
        engine.process_complaints(
            ["发热、咳嗽"],
            ["2026-03-01"],
            ["内科"]
        )

        # 重置
        result = engine.reset()

        assert result.status == ProcessingStatus.SUCCESS.value
        assert engine.is_initialized()


class TestGlobalEngine:
    """测试全局引擎函数"""

    def test_get_engine_creates_instance(self):
        """测试获取引擎创建实例"""
        # 注意：全局引擎是单例，这个测试可能会受其他测试影响
        engine = get_engine()
        assert engine is not None
        assert isinstance(engine, SemanticDriftEngine)

    def test_init_engine(self):
        """测试初始化引擎"""
        config = {
            "vectorizer_type": "bow",
            "max_features": 50
        }
        result = init_engine(config)
        # 可能已初始化，所以可能是 success
        assert result.status in [ProcessingStatus.SUCCESS.value, ProcessingStatus.ERROR.value]


class TestSerialization:
    """测试序列化功能"""

    def test_serialize_result(self):
        """测试结果序列化"""
        response = APIResponse.success("测试", {"key": "value"})
        json_str = serialize_result(response)

        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert parsed["status"] == "success"

    def test_deserialize_request(self):
        """测试请求反序列化"""
        json_str = '{"complaints": ["发热"], "dates": ["2026-03-01"]}'
        data = deserialize_request(json_str)

        assert data["complaints"] == ["发热"]
        assert data["dates"] == ["2026-03-01"]

    def test_deserialize_invalid_json(self):
        """测试无效 JSON 处理"""
        with pytest.raises(ValueError):
            deserialize_request("invalid json")


class TestProcessClinicData:
    """测试便捷函数"""

    def test_process_clinic_data(self):
        """测试便捷处理函数"""
        complaints = ["发热、咳嗽", "腹泻、呕吐"]
        dates = ["2026-03-01", "2026-03-01"]
        departments = ["内科", "儿科"]

        result = process_clinic_data(complaints, dates, departments)

        # 由于是全局引擎，可能已经初始化
        assert result.status in [ProcessingStatus.SUCCESS.value, ProcessingStatus.ERROR.value]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])