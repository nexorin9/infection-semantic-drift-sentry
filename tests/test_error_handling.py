"""
错误处理和降级策略测试
测试熔断器、重试机制、降级管理器的功能
"""

import pytest
import time
from datetime import datetime
from src.python.error_handling import (
    CircuitBreaker,
    CircuitState,
    RetryConfig,
    RetryStrategy,
    EngineComponentHealth,
    DegradationLevel,
    DegradationManager,
    FallbackResult,
    safe_execute,
    ErrorCategory,
    ErrorInfo,
    create_fallback_tokenizer,
    create_fallback_vectorizer,
)


class TestCircuitBreaker:
    """测试熔断器"""

    def test_initial_state(self):
        """测试初始状态"""
        cb = CircuitBreaker(name="test", failure_threshold=3, recovery_timeout=5.0)
        assert cb.state == CircuitState.CLOSED
        assert cb.can_execute() is True

    def test_failure_threshold_opens_circuit(self):
        """测试失败次数达到阈值时熔断器打开"""
        cb = CircuitBreaker(name="test", failure_threshold=3, recovery_timeout=5.0)

        for i in range(3):
            cb.record_failure(Exception("Test error"))

        assert cb.state == CircuitState.OPEN
        assert cb.can_execute() is False

    def test_success_closes_circuit_after_half_open(self):
        """测试半开状态后成功关闭熔断器"""
        cb = CircuitBreaker(name="test", failure_threshold=2, recovery_timeout=0.5, half_open_max_calls=2)

        # 打开熔断器
        for i in range(2):
            cb.record_failure(Exception("Test error"))

        assert cb.state == CircuitState.OPEN

        # 等待恢复超时
        time.sleep(0.6)

        # 状态应该变为 HALF_OPEN
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.can_execute() is True

        # 成功调用应该关闭熔断器
        cb.record_success()
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_failure_in_half_open_reopens_circuit(self):
        """测试半开状态下失败重新打开熔断器"""
        cb = CircuitBreaker(name="test", failure_threshold=2, recovery_timeout=0.5)

        # 打开熔断器
        for i in range(2):
            cb.record_failure(Exception("Test error"))

        time.sleep(0.6)
        assert cb.state == CircuitState.HALF_OPEN

        # 半开状态下失败应该重新打开
        cb.record_failure(Exception("Test error"))
        assert cb.state == CircuitState.OPEN

    def test_get_status(self):
        """测试获取熔断器状态"""
        cb = CircuitBreaker(name="test_status", failure_threshold=3, recovery_timeout=5.0)
        cb.record_failure(Exception("Error 1"))
        cb.record_failure(Exception("Error 2"))

        status = cb.get_status()
        assert status["name"] == "test_status"
        assert status["state"] == CircuitState.CLOSED.value  # state returns enum value (string)
        assert status["failure_count"] == 2
        assert status["last_failure_time"] is not None


class TestRetryConfig:
    """测试重试配置"""

    def test_fixed_delay(self):
        """测试固定间隔重试"""
        config = RetryConfig(
            max_attempts=3,
            initial_delay=1.0,
            strategy=RetryStrategy.FIXED
        )

        assert config.get_delay(1) == 1.0
        assert config.get_delay(2) == 1.0
        assert config.get_delay(3) == 1.0

    def test_exponential_backoff(self):
        """测试指数退避"""
        config = RetryConfig(
            max_attempts=4,
            initial_delay=1.0,
            max_delay=30.0,
            strategy=RetryStrategy.EXPONENTIAL_BACKOFF
        )

        assert config.get_delay(1) == 1.0
        assert config.get_delay(2) == 2.0
        assert config.get_delay(3) == 4.0
        assert config.get_delay(4) == 8.0

    def test_should_retry(self):
        """测试是否应该重试"""
        config = RetryConfig(
            retryable_categories=[ErrorCategory.TRANSIENT, ErrorCategory.EXTERNAL]
        )

        transient_error = ErrorInfo(
            error=Exception("timeout"),
            category=ErrorCategory.TRANSIENT,
            timestamp=datetime.now(),
            context="test",
            stack_trace=""
        )

        persistent_error = ErrorInfo(
            error=Exception("syntax error"),
            category=ErrorCategory.PERSISTENT,
            timestamp=datetime.now(),
            context="test",
            stack_trace=""
        )

        assert config.should_retry(transient_error) is True
        assert config.should_retry(persistent_error) is False


class TestEngineComponentHealth:
    """测试引擎组件健康状态"""

    def test_register_and_check_health(self):
        """测试注册和检查组件健康状态"""
        health = EngineComponentHealth()
        health.register_component("tokenizer")

        assert health.is_healthy("tokenizer") is True

        health.mark_unhealthy("tokenizer", Exception("Connection failed"))
        assert health.is_healthy("tokenizer") is False

        health.mark_healthy("tokenizer")
        assert health.is_healthy("tokenizer") is True

    def test_get_all_status(self):
        """测试获取所有组件状态"""
        health = EngineComponentHealth()
        health.register_component("tokenizer")
        health.register_component("vectorizer")
        health.mark_unhealthy("vectorizer", Exception("Error"))

        status = health.get_all_status()

        assert "tokenizer" in status["components"]
        assert "vectorizer" in status["components"]
        assert status["components"]["tokenizer"]["healthy"] is True
        assert status["components"]["vectorizer"]["healthy"] is False
        assert len(status["components"]["vectorizer"]["recent_errors"]) == 1


class TestDegradationManager:
    """测试降级管理器"""

    def test_get_degradation_status_full(self):
        """测试完全可用状态"""
        manager = DegradationManager()
        status = manager.get_degradation_status({
            "tokenizer": True,
            "vectorizer": True,
            "drift_detector": True
        })

        assert status.level == DegradationLevel.FULL
        assert len(status.unavailable_components) == 0

    def test_get_degradation_status_degraded(self):
        """测试降级状态"""
        manager = DegradationManager()
        status = manager.get_degradation_status({
            "tokenizer": True,
            "vectorizer": False,
            "drift_detector": True
        })

        assert status.level == DegradationLevel.DEGRADED
        assert "vectorizer" in status.unavailable_components

    def test_get_degradation_status_minimal(self):
        """测试最小功能状态 - 核心组件均不可用但非全部离线"""
        manager = DegradationManager()
        # Only some non-core components available
        status = manager.get_degradation_status({
            "tokenizer": False,       # core - unavailable
            "vectorizer": False,      # core - unavailable
            "drift_detector": False,   # core - unavailable
            "ewma": True               # non-core - available
        })

        # Since no core components (tokenizer, vectorizer, drift_detector) are available
        # but some non-core components are, it's MINIMAL
        assert status.level == DegradationLevel.MINIMAL
        assert "ewma" in status.available_components

    def test_get_degradation_status_offline(self):
        """测试完全离线状态"""
        manager = DegradationManager()
        status = manager.get_degradation_status({
            "tokenizer": False,
            "vectorizer": False,
            "drift_detector": False
        })

        assert status.level == DegradationLevel.OFFLINE


class TestSafeExecute:
    """测试安全执行"""

    def test_successful_execution(self):
        """测试成功执行"""
        def success_func():
            return "success"

        result = safe_execute(
            success_func,
            fallback_value="fallback",
            component_name="test_component"
        )

        assert result.is_fallback is False
        assert result.data == "success"

    def test_fallback_execution(self):
        """测试降级执行"""
        def fail_func():
            raise Exception("Original error")

        def fallback_func():
            return "fallback_result"

        result = safe_execute(
            fail_func,
            fallback_func=fallback_func,
            component_name="test_component"
        )

        assert result.is_fallback is True
        assert result.original_error == "Original error"
        assert result.data == "fallback_result"

    def test_static_fallback(self):
        """测试静态降级值"""
        def fail_func():
            raise Exception("Error")

        result = safe_execute(
            fail_func,
            fallback_value="static_fallback",
            component_name="test"
        )

        assert result.is_fallback is True
        assert result.data == "static_fallback"


class TestFallbackTokenizers:
    """测试降级分词器"""

    def test_simple_tokenize(self):
        """测试简单分词"""
        tokenizer = create_fallback_tokenizer()
        tokens = tokenizer("发热咳嗽3天")

        assert len(tokens) > 0
        assert all(len(t) >= 2 for t in tokens)

    def test_empty_text(self):
        """测试空文本"""
        tokenizer = create_fallback_tokenizer()
        tokens = tokenizer("")

        # 空文本应该返回空列表或至少一个标记
        assert isinstance(tokens, list)


class TestErrorInfo:
    """测试错误信息分类"""

    def test_categorize_timeout(self):
        """测试超时错误分类"""
        error = Exception("Connection timeout")
        info = ErrorInfo.from_exception(error, "test_context")

        assert info.category == ErrorCategory.TRANSIENT

    def test_categorize_import_error(self):
        """测试导入错误分类"""
        error = ImportError("Module not found")
        info = ErrorInfo.from_exception(error, "test_context")

        assert info.category == ErrorCategory.EXTERNAL

    def test_categorize_persistent_error(self):
        """测试持久错误分类"""
        error = ValueError("Invalid syntax")
        info = ErrorInfo.from_exception(error, "test_context")

        assert info.category == ErrorCategory.PERSISTENT


if __name__ == "__main__":
    pytest.main([__file__, "-v"])