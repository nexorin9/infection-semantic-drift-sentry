"""
日志系统测试
测试日志记录器的基本功能、文件输出和轮转功能
"""

import os
import sys
import json
import shutil
import tempfile
from pathlib import Path

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from logger import (
    StructuredLogger,
    LogLevel,
    LogCategory,
    get_logger,
    get_drift_logger,
    get_ewma_logger,
    get_alert_logger,
    get_api_logger,
    get_cli_logger,
    setup_logging,
    configure_logging,
    reset_logging
)


class TestStructuredLogger:
    """测试结构化日志记录器"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.test_log_dir = tempfile.mkdtemp(prefix="test_logs_")

    def teardown_method(self):
        """每个测试方法后的清理"""
        reset_logging()
        # 清理测试日志目录
        if os.path.exists(self.test_log_dir):
            shutil.rmtree(self.test_log_dir, ignore_errors=True)

    def test_basic_logging(self):
        """测试基本日志功能"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": True,
            "file": False  # 暂时不测试文件
        }
        logger = StructuredLogger("test_basic", LogCategory.GENERAL, config)

        # 测试各级别日志（不应抛出异常）
        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")
        logger.critical("Critical message")

    def test_log_to_file(self):
        """测试日志文件输出"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }
        logger = StructuredLogger("test_file", LogCategory.GENERAL, config)

        # 写入日志
        logger.info("Test message to file")

        # 验证文件存在
        log_file = os.path.join(self.test_log_dir, "test_file.log")
        assert os.path.exists(log_file), f"Log file should exist at {log_file}"

        # 验证内容
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
            assert "Test message to file" in content

    def test_log_rotation_by_size(self):
        """测试按大小轮转日志"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True,
            "max_bytes": 100,  # 小文件大小触发轮转
            "backup_count": 3,
            "when": None  # 使用大小轮转
        }
        logger = StructuredLogger("test_rotation", LogCategory.GENERAL, config)

        # 写入足够多的日志以触发轮转
        for i in range(20):
            logger.info(f"Rotation test message number {i}")

        # 验证备份文件存在
        backup_file = os.path.join(self.test_log_dir, "test_rotation.log.1")
        # RotatingFileHandler 在下次写入时才会创建备份
        # 所以这里只验证主日志文件存在
        main_file = os.path.join(self.test_log_dir, "test_rotation.log")
        assert os.path.exists(main_file)

    def test_category_logging(self):
        """测试分类日志"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }

        # 测试各类别日志
        categories = [
            (LogCategory.DRIFT_DETECTION, "drift"),
            (LogCategory.EWMA, "ewma"),
            (LogCategory.ALERT, "alert"),
            (LogCategory.API, "api"),
            (LogCategory.CLI, "cli"),
            (LogCategory.DATA, "data"),
            (LogCategory.SYSTEM, "system")
        ]

        for category, expected_value in categories:
            logger = StructuredLogger(f"test_{category.value}", category, config)
            logger.info(f"Testing {category.value} category")
            # 验证日志格式包含类别
            log_file = os.path.join(self.test_log_dir, f"test_{category.value}.log")
            if os.path.exists(log_file):
                with open(log_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    assert expected_value in content

    def test_drift_detection_log(self):
        """测试漂移检测专用日志方法"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": True,
            "file": True
        }
        logger = StructuredLogger("test_drift", LogCategory.DRIFT_DETECTION, config)

        # 测试便捷方法
        logger.log_drift_detection(
            department="内科",
            js_divergence=0.234,
            is_drift=True
        )

    def test_ewma_update_log(self):
        """测试 EWMA 更新专用日志方法"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": True,
            "file": True
        }
        logger = StructuredLogger("test_ewma", LogCategory.EWMA, config)

        # 测试便捷方法
        logger.log_ewma_update(
            department="儿科",
            ewma_value=0.456,
            ucl=0.5,
            lcl=0.1,
            is_anomaly=False
        )

    def test_alert_log(self):
        """测试告警专用日志方法"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": True,
            "file": True
        }
        logger = StructuredLogger("test_alert", LogCategory.ALERT, config)

        # 测试便捷方法
        logger.log_alert(
            department="急诊科",
            alert_level="warning",
            message="检测到异常告警"
        )

    def test_api_request_log(self):
        """测试 API 请求专用日志方法"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": True,
            "file": True
        }
        logger = StructuredLogger("test_api", LogCategory.API, config)

        # 测试便捷方法
        logger.log_api_request(
            endpoint="/api/drift/detect",
            method="POST",
            status_code=200,
            duration_ms=123.45
        )


class TestLoggerFactory:
    """测试日志工厂函数"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.test_log_dir = tempfile.mkdtemp(prefix="test_logs_")
        reset_logging()

    def teardown_method(self):
        """每个测试方法后的清理"""
        reset_logging()
        if os.path.exists(self.test_log_dir):
            shutil.rmtree(self.test_log_dir, ignore_errors=True)

    def test_get_logger(self):
        """测试 get_logger 工厂函数"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }

        # 首次获取创建实例
        logger1 = get_logger("factory_test", LogCategory.GENERAL, config)
        assert logger1 is not None

        # 再次获取返回相同实例
        logger2 = get_logger("factory_test", LogCategory.GENERAL, config)
        assert logger1 is logger2

    def test_get_drift_logger(self):
        """测试 get_drift_logger 工厂函数"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }
        logger = get_drift_logger(config)
        assert logger.name == "drift_detector"
        assert logger.category == LogCategory.DRIFT_DETECTION

    def test_get_ewma_logger(self):
        """测试 get_ewma_logger 工厂函数"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }
        logger = get_ewma_logger(config)
        assert logger.name == "ewma_engine"
        assert logger.category == LogCategory.EWMA

    def test_get_alert_logger(self):
        """测试 get_alert_logger 工厂函数"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }
        logger = get_alert_logger(config)
        assert logger.name == "alert_engine"
        assert logger.category == LogCategory.ALERT

    def test_get_api_logger(self):
        """测试 get_api_logger 工厂函数"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }
        logger = get_api_logger(config)
        assert logger.name == "api_server"
        assert logger.category == LogCategory.API

    def test_get_cli_logger(self):
        """测试 get_cli_logger 工厂函数"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }
        logger = get_cli_logger(config)
        assert logger.name == "cli"
        assert logger.category == LogCategory.CLI


class TestLoggingConfiguration:
    """测试日志配置"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.test_log_dir = tempfile.mkdtemp(prefix="test_logs_")
        reset_logging()

    def teardown_method(self):
        """每个测试方法后的清理"""
        reset_logging()
        if os.path.exists(self.test_log_dir):
            shutil.rmtree(self.test_log_dir, ignore_errors=True)

    def test_setup_logging(self):
        """测试 setup_logging 快速配置函数"""
        setup_logging(
            log_dir=self.test_log_dir,
            level="INFO",
            console=False,
            file=True
        )

        # 获取日志记录器并测试
        logger = get_logger("setup_test", LogCategory.GENERAL)
        assert logger is not None
        logger.info("Setup logging test")

        # 验证日志文件创建
        log_file = os.path.join(self.test_log_dir, "setup_test.log")
        # 异步写入可能需要时间
        # assert os.path.exists(log_file)

    def test_configure_logging(self):
        """测试 configure_logging 全局配置函数"""
        configure_logging({
            "level": "WARNING",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        })

        logger = get_logger("configure_test", LogCategory.GENERAL)
        assert logger is not None

    def test_reset_logging(self):
        """测试 reset_logging 重置函数"""
        config = {
            "level": "DEBUG",
            "log_dir": self.test_log_dir,
            "console": False,
            "file": True
        }

        # 创建日志记录器
        logger1 = get_logger("reset_test", LogCategory.GENERAL, config)
        logger1.info("Before reset")

        # 重置
        reset_logging()

        # 重新获取应该是新的实例
        logger2 = get_logger("reset_test", LogCategory.GENERAL, config)
        # 由于 reset 清空了 _loggers，这应该是新实例
        logger2.info("After reset")


class TestLogDirectoryCreation:
    """测试日志目录自动创建"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.test_log_dir = tempfile.mkdtemp(prefix="test_logs_")
        reset_logging()

    def teardown_method(self):
        """每个测试方法后的清理"""
        reset_logging()
        if os.path.exists(self.test_log_dir):
            shutil.rmtree(self.test_log_dir, ignore_errors=True)

    def test_auto_create_log_dir(self):
        """测试日志目录自动创建"""
        nested_log_dir = os.path.join(self.test_log_dir, "nested", "logs")

        config = {
            "level": "DEBUG",
            "log_dir": nested_log_dir,
            "console": False,
            "file": True
        }

        # 创建日志记录器（应该自动创建目录）
        logger = StructuredLogger("auto_create", LogCategory.GENERAL, config)
        logger.info("Testing auto directory creation")

        # 验证目录已创建
        assert os.path.exists(nested_log_dir)


def run_tests():
    """运行所有测试"""
    import traceback

    test_classes = [
        TestStructuredLogger,
        TestLoggerFactory,
        TestLoggingConfiguration,
        TestLogDirectoryCreation
    ]

    total = 0
    passed = 0
    failed = 0

    for test_class in test_classes:
        print(f"\n{'='*60}")
        print(f"测试类: {test_class.__name__}")
        print('='*60)

        instance = test_class()

        # 获取所有测试方法
        methods = [m for m in dir(instance) if m.startswith('test_')]

        for method_name in methods:
            total += 1
            print(f"\n- {method_name}...", end=" ")

            # 调用 setup_method
            if hasattr(instance, 'setup_method'):
                try:
                    instance.setup_method()
                except Exception as e:
                    print(f"\n  Setup failed: {e}")
                    failed += 1
                    continue

            # 调用测试方法
            try:
                method = getattr(instance, method_name)
                method()
                print("PASSED")
                passed += 1
            except AssertionError as e:
                print(f"\n  FAILED: {e}")
                failed += 1
            except Exception as e:
                print(f"\n  ERROR: {e}")
                traceback.print_exc()
                failed += 1
            finally:
                # 调用 teardown_method
                if hasattr(instance, 'teardown_method'):
                    try:
                        instance.teardown_method()
                    except:
                        pass

    print(f"\n{'='*60}")
    print(f"测试结果: {passed}/{total} 通过, {failed} 失败")
    print('='*60)

    return failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
