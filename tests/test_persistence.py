"""
数据持久化模块测试
测试 SQLite 存储功能
"""

import pytest
import os
import sys
import tempfile
import json
from datetime import datetime, timedelta

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "python"))

from persistence import (
    PersistenceManager,
    DatabaseSchema,
    get_persistence_manager,
    save_detection_to_db,
    save_alert_to_db,
    get_alerts_from_db,
    get_db_info
)


@pytest.fixture
def temp_db():
    """创建临时数据库用于测试"""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    pm = PersistenceManager(db_path)
    yield pm

    # 清理
    try:
        os.unlink(db_path)
    except:
        pass


class TestDatabaseSchema:
    """测试数据库 Schema"""

    def test_create_tables(self, temp_db):
        """测试创建表结构"""
        conn = temp_db.get_connection()
        cursor = conn.cursor()

        # 检查各表是否存在
        cursor.execute("""
            SELECT name FROM sqlite_master
            WHERE type='table' AND name IN (
                'detection_results', 'ewma_results', 'alert_history',
                'baselines', 'drift_events', 'system_config'
            )
        """)
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()

        assert "detection_results" in tables
        assert "ewma_results" in tables
        assert "alert_history" in tables
        assert "baselines" in tables


class TestDetectionResults:
    """测试检测结果存储"""

    def test_save_detection_result(self, temp_db):
        """测试保存单条检测结果"""
        result = {
            "date": "2026-04-09",
            "department": "内科",
            "js_divergence": 0.25,
            "is_drift": True,
            "drift_level": "high",
            "threshold": 0.2,
            "baseline_samples": 30,
            "vocabulary_size": 500
        }

        result_id = temp_db.save_detection_result(result)
        assert result_id > 0

    def test_save_batch_results(self, temp_db):
        """测试批量保存检测结果"""
        results = [
            {
                "date": f"2026-04-{i:02d}",
                "department": "内科",
                "js_divergence": 0.1 + i * 0.01,
                "is_drift": i > 5,
                "drift_level": "low" if i <= 5 else "high"
            }
            for i in range(1, 8)
        ]

        count = temp_db.save_detection_results_batch(results)
        assert count == len(results)

    def test_get_detection_results(self, temp_db):
        """测试查询检测结果"""
        # 保存测试数据
        result = {
            "date": "2026-04-09",
            "department": "内科",
            "js_divergence": 0.25,
            "is_drift": True,
            "drift_level": "high"
        }
        temp_db.save_detection_result(result)

        # 查询
        results = temp_db.get_detection_results(
            start_date="2026-04-01",
            end_date="2026-04-30",
            department="内科"
        )

        assert len(results) >= 1
        assert results[0]["department"] == "内科"
        assert results[0]["is_drift"] == 1

    def test_get_detection_results_filter(self, temp_db):
        """测试检测结果过滤查询"""
        # 保存不同科室的数据
        temp_db.save_detection_result({
            "date": "2026-04-09",
            "department": "内科",
            "js_divergence": 0.25,
            "is_drift": True,
            "drift_level": "high"
        })
        temp_db.save_detection_result({
            "date": "2026-04-09",
            "department": "儿科",
            "js_divergence": 0.15,
            "is_drift": False,
            "drift_level": "low"
        })

        # 按漂移过滤
        drifting = temp_db.get_detection_results(is_drift=True)
        assert all(r["is_drift"] == 1 for r in drifting)


class TestEWMAResults:
    """测试 EWMA 结果存储"""

    def test_save_ewma_result(self, temp_db):
        """测试保存 EWMA 结果"""
        result = {
            "date": "2026-04-09",
            "department": "内科",
            "value": 0.25,
            "ewma_value": 0.22,
            "ucl": 0.30,
            "lcl": 0.10,
            "is_anomaly": True,
            "alert_level": "warning",
            "z_score": 2.5
        }

        result_id = temp_db.save_ewma_result(result)
        assert result_id > 0

    def test_get_ewma_results(self, temp_db):
        """测试查询 EWMA 结果"""
        temp_db.save_ewma_result({
            "date": "2026-04-09",
            "department": "内科",
            "value": 0.25,
            "ewma_value": 0.22,
            "ucl": 0.30,
            "lcl": 0.10,
            "is_anomaly": True,
            "alert_level": "warning",
            "z_score": 2.5
        })

        results = temp_db.get_ewma_results(department="内科")
        assert len(results) >= 1
        assert results[0]["ewma"] == 0.22


class TestAlertHistory:
    """测试告警历史存储"""

    def test_save_alert(self, temp_db):
        """测试保存告警"""
        alert = {
            "date": "2026-04-09",
            "department": "内科",
            "alert_level": "warning",
            "js_divergence": 0.25,
            "ewma_value": 0.22,
            "z_score": 2.5,
            "drift_level": "high",
            "consecutive_count": 2,
            "is_whitelisted": False,
            "season": "non_flu_season",
            "message": "测试告警消息"
        }

        alert_id = temp_db.save_alert(alert)
        assert alert_id > 0

    def test_save_alerts_batch(self, temp_db):
        """测试批量保存告警"""
        alerts = [
            {
                "date": f"2026-04-{i:02d}",
                "department": "内科",
                "alert_level": "warning" if i % 2 == 0 else "concern",
                "js_divergence": 0.2 + i * 0.01,
                "ewma_value": 0.18 + i * 0.01,
                "message": f"告警消息 {i}"
            }
            for i in range(1, 6)
        ]

        count = temp_db.save_alerts_batch(alerts)
        assert count == len(alerts)

    def test_get_alerts(self, temp_db):
        """测试查询告警"""
        temp_db.save_alert({
            "date": "2026-04-09",
            "department": "内科",
            "alert_level": "warning",
            "js_divergence": 0.25,
            "ewma_value": 0.22,
            "message": "测试告警"
        })

        alerts = temp_db.get_alerts(alert_level="warning")
        assert len(alerts) >= 1
        assert alerts[0]["alert_level"] == "warning"

    def test_get_alert_statistics(self, temp_db):
        """测试告警统计"""
        # 保存多条告警
        for i in range(5):
            temp_db.save_alert({
                "date": f"2026-04-{i+1:02d}",
                "department": "内科",
                "alert_level": ["normal", "concern", "warning"][i % 3],
                "js_divergence": 0.1 + i * 0.05,
                "ewma_value": 0.1 + i * 0.03,
                "message": f"告警 {i}"
            })

        stats = temp_db.get_alert_statistics()
        assert stats["total_alerts"] >= 5
        assert "by_level" in stats
        assert "recent_alerts" in stats


class TestBaselineData:
    """测试基线数据存储"""

    def test_save_baseline(self, temp_db):
        """测试保存基线"""
        import numpy as np

        baseline_vector = np.array([0.1, 0.2, 0.15, 0.25, 0.3])
        vocabulary = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹"]

        baseline_id = temp_db.save_baseline(
            date_str="2026-04-09",
            department="内科",
            baseline_vector=baseline_vector,
            window_size=30,
            vocabulary=vocabulary
        )

        assert baseline_id > 0

    def test_get_baseline(self, temp_db):
        """测试获取基线"""
        import numpy as np

        baseline_vector = np.array([0.1, 0.2, 0.15, 0.25, 0.3])
        vocabulary = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹"]

        temp_db.save_baseline(
            date_str="2026-04-09",
            department="内科",
            baseline_vector=baseline_vector,
            window_size=30,
            vocabulary=vocabulary
        )

        baseline = temp_db.get_baseline(department="内科")
        assert baseline is not None
        assert len(baseline["vocabulary"]) == 5
        assert isinstance(baseline["baseline_vector"], list)

    def test_get_all_baselines(self, temp_db):
        """测试获取所有基线"""
        import numpy as np

        # 保存多个基线
        for dept in ["内科", "儿科", "皮肤科"]:
            temp_db.save_baseline(
                date_str="2026-04-09",
                department=dept,
                baseline_vector=np.random.rand(5),
                window_size=30,
                vocabulary=["词1", "词2", "词3", "词4", "词5"]
            )

        baselines = temp_db.get_all_baselines()
        assert len(baselines) >= 3


class TestDriftEvents:
    """测试漂移事件存储"""

    def test_save_drift_event(self, temp_db):
        """测试保存漂移事件"""
        event_id = temp_db.save_drift_event(
            start_date="2026-04-01",
            department="内科",
            drift_level="critical",
            end_date="2026-04-05",
            confirmed=True,
            notes="确认的院感暴发"
        )

        assert event_id > 0

    def test_get_drift_events(self, temp_db):
        """测试查询漂移事件"""
        temp_db.save_drift_event(
            start_date="2026-04-01",
            department="内科",
            drift_level="critical"
        )

        events = temp_db.get_drift_events(department="内科")
        assert len(events) >= 1
        assert events[0]["drift_level"] == "critical"


class TestSystemConfig:
    """测试系统配置"""

    def test_save_config(self, temp_db):
        """测试保存配置"""
        temp_db.save_config("threshold", 0.25)
        temp_db.save_config("window_size", 30)
        temp_db.save_config("custom_dict", ["词1", "词2"])

    def test_get_config(self, temp_db):
        """测试获取配置"""
        temp_db.save_config("test_key", "test_value")
        temp_db.save_config("json_key", {"nested": "value"})

        value = temp_db.get_config("test_key")
        assert value == "test_value"

        json_value = temp_db.get_config("json_key")
        assert isinstance(json_value, dict)
        assert json_value["nested"] == "value"

    def test_get_config_default(self, temp_db):
        """测试获取默认配置"""
        value = temp_db.get_config("nonexistent", "default_value")
        assert value == "default_value"


class TestExportImport:
    """测试数据导出导入"""

    def test_export_to_dict(self, temp_db):
        """测试导出数据"""
        # 保存测试数据
        temp_db.save_detection_result({
            "date": "2026-04-09",
            "department": "内科",
            "js_divergence": 0.25,
            "is_drift": True,
            "drift_level": "high"
        })
        temp_db.save_alert({
            "date": "2026-04-09",
            "department": "内科",
            "alert_level": "warning",
            "js_divergence": 0.25,
            "ewma_value": 0.22,
            "message": "测试"
        })

        data = temp_db.export_to_dict()
        assert "detection_results" in data
        assert "alert_history" in data
        assert len(data["detection_results"]) >= 1

    def test_import_from_dict(self, temp_db):
        """测试导入数据"""
        data = {
            "detection_results": [
                {
                    "date": "2026-04-09",
                    "department": "内科",
                    "js_divergence": 0.25,
                    "is_drift": 1,
                    "drift_level": "high",
                    "threshold": 0.2,
                    "baseline_samples": 30,
                    "vocabulary_size": 500
                }
            ]
        }

        count = temp_db.import_from_dict(data)
        assert count >= 1


class TestDatabaseInfo:
    """测试数据库信息"""

    def test_get_database_info(self, temp_db):
        """测试获取数据库信息"""
        # 保存测试数据
        temp_db.save_detection_result({
            "date": "2026-04-09",
            "department": "内科",
            "js_divergence": 0.25,
            "is_drift": True,
            "drift_level": "high"
        })

        info = temp_db.get_database_info()
        assert "db_path" in info
        assert "detection_results_count" in info
        assert info["detection_results_count"] >= 1


class TestClearOldData:
    """测试清理旧数据"""

    def test_clear_old_data(self, temp_db):
        """测试清理旧数据"""
        # 保存旧数据
        old_date = (datetime.now() - timedelta(days=100)).strftime("%Y-%m-%d")
        temp_db.save_detection_result({
            "date": old_date,
            "department": "内科",
            "js_divergence": 0.25,
            "is_drift": True,
            "drift_level": "high"
        })

        # 保存新数据
        temp_db.save_detection_result({
            "date": datetime.now().strftime("%Y-%m-%d"),
            "department": "内科",
            "js_divergence": 0.20,
            "is_drift": False,
            "drift_level": "low"
        })

        # 清理 90 天前的数据
        count = temp_db.clear_old_data(days=90)
        assert count >= 1

        # 验证新数据仍存在
        results = temp_db.get_detection_results(department="内科")
        assert all(
            datetime.strptime(r["date"], "%Y-%m-%d") >
            datetime.now() - timedelta(days=90)
            for r in results
        )


class TestConvenienceFunctions:
    """测试便捷函数"""

    def test_save_detection_to_db(self, temp_db):
        """测试便捷保存检测结果"""
        result = {
            "date": "2026-04-09",
            "department": "内科",
            "js_divergence": 0.25,
            "is_drift": True,
            "drift_level": "high"
        }

        # 使用全局管理器（需要先设置路径）
        import persistence
        old_path = persistence._persistence_manager.db_path if persistence._persistence_manager else None
        persistence._persistence_manager = temp_db

        try:
            result_id = save_detection_to_db(result)
            assert result_id > 0
        finally:
            if old_path:
                persistence._persistence_manager = PersistenceManager(old_path)

    def test_get_db_info(self, temp_db):
        """测试便捷获取数据库信息"""
        import persistence
        old_manager = persistence._persistence_manager
        persistence._persistence_manager = temp_db

        try:
            info = get_db_info()
            assert "db_path" in info
        finally:
            if old_manager:
                persistence._persistence_manager = old_manager


if __name__ == "__main__":
    pytest.main([__file__, "-v"])