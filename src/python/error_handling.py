"""
错误处理和降级策略模块
提供系统级错误处理、熔断器和重试机制
确保部分组件故障时系统仍能正常运行
"""

import time
import logging
import traceback
from enum import Enum
from typing import Callable, Any, Optional, Dict, List, TypeVar, Type
from dataclasses import dataclass, field
from functools import wraps
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("error_handling")


class ErrorCategory(Enum):
    """错误类别"""
    TRANSIENT = "transient"           # 临时性错误（网络超时、临时不可用）
    PERSISTENT = "persistent"          # 持久性错误（配置错误、语法错误）
    RESOURCE = "resource"              # 资源错误（内存不足、磁盘满）
    EXTERNAL = "external"              # 外部依赖错误（Python包导入失败）
    UNKNOWN = "unknown"                # 未知错误


class CircuitState(Enum):
    """熔断器状态"""
    CLOSED = "closed"      # 正常关闭，请求可以通过
    OPEN = "open"          # 打开状态，请求被拒绝
    HALF_OPEN = "half_open"  # 半开状态，允许部分请求通过


@dataclass
class ErrorInfo:
    """错误信息"""
    error: Exception
    category: ErrorCategory
    timestamp: datetime
    context: str
    stack_trace: str

    @staticmethod
    def from_exception(e: Exception, context: str = "") -> "ErrorInfo":
        """从异常创建错误信息"""
        return ErrorInfo(
            error=e,
            category=ErrorInfo.categorize_error(e),
            timestamp=datetime.now(),
            context=context,
            stack_trace=traceback.format_exc()
        )

    @staticmethod
    def categorize_error(e: Exception) -> ErrorCategory:
        """对错误进行分类"""
        error_str = str(e).lower()
        error_type = type(e).__name__

        # 瞬时错误
        if any(keyword in error_str for keyword in ["timeout", "timed out", "connection refused", "temporarily unavailable"]):
            return ErrorCategory.TRANSIENT

        # 资源错误
        if any(keyword in error_str for keyword in ["memory", "disk", "space", "quota", "limit"]):
            return ErrorCategory.RESOURCE

        # 导入错误
        if error_type in ("ImportError", "ModuleNotFoundError"):
            return ErrorCategory.EXTERNAL

        # 持久错误
        if any(keyword in error_str for keyword in ["syntax", "parse", "invalid", "not found", "does not exist"]):
            return ErrorCategory.PERSISTENT

        return ErrorCategory.UNKNOWN


class CircuitBreaker:
    """熔断器实现"""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        half_open_max_calls: int = 3,
        expected_exception: Type[Exception] = Exception
    ):
        """
        初始化熔断器

        Args:
            name: 熔断器名称
            failure_threshold: 失败次数阈值（达到后熔断打开）
            recovery_timeout: 恢复超时（秒），超时后进入半开状态
            half_open_max_calls: 半开状态下允许的最大调用次数
            expected_exception: 需要捕获的异常类型
        """
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.expected_exception = expected_exception

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[datetime] = None
        self._half_open_calls = 0
        self._opened_time: Optional[datetime] = None

    @property
    def state(self) -> CircuitState:
        """获取当前状态"""
        if self._state == CircuitState.OPEN:
            # 检查是否应该转换到半开状态
            if self._opened_time and (datetime.now() - self._opened_time).total_seconds() >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_calls = 0
                logger.info(f"CircuitBreaker [{self.name}]: OPEN -> HALF_OPEN (recovery timeout reached)")
        return self._state

    def can_execute(self) -> bool:
        """检查是否可以执行请求"""
        return self.state != CircuitState.OPEN

    def record_success(self) -> None:
        """记录成功调用"""
        if self._state == CircuitState.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.half_open_max_calls:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                self._success_count = 0
                logger.info(f"CircuitBreaker [{self.name}]: HALF_OPEN -> CLOSED (recovery successful)")
        elif self._state == CircuitState.CLOSED:
            # 成功时降低失败计数
            self._failure_count = max(0, self._failure_count - 1)

    def record_failure(self, error: Optional[Exception] = None) -> None:
        """记录失败调用"""
        self._failure_count += 1
        self._last_failure_time = datetime.now()

        if self._state == CircuitState.HALF_OPEN:
            # 半开状态下的失败直接打开熔断器
            self._state = CircuitState.OPEN
            self._opened_time = datetime.now()
            self._half_open_calls = 0
            logger.warning(f"CircuitBreaker [{self.name}]: HALF_OPEN -> OPEN (call failed)")
        elif self._state == CircuitState.CLOSED:
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_time = datetime.now()
                logger.warning(f"CircuitBreaker [{self.name}]: CLOSED -> OPEN (failure threshold reached: {self._failure_count})")

    def get_status(self) -> Dict:
        """获取熔断器状态"""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "last_failure_time": self._last_failure_time.isoformat() if self._last_failure_time else None,
            "opened_time": self._opened_time.isoformat() if self._opened_time else None,
        }


T = TypeVar('T')


def with_circuit_breaker(
    circuit_breaker: CircuitBreaker,
    fallback=None
):
    """
    装饰器：为函数添加熔断器支持

    Args:
        circuit_breaker: 熔断器实例
        fallback: 降级函数（可选）
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not circuit_breaker.can_execute():
                logger.warning(f"CircuitBreaker [{circuit_breaker.name}]: OPEN - rejecting call to {func.__name__}")
                if fallback:
                    logger.info(f"CircuitBreaker [{circuit_breaker.name}]: Calling fallback for {func.__name__}")
                    return fallback(*args, **kwargs)
                raise CircuitBreakerOpenError(f"Circuit breaker {circuit_breaker.name} is OPEN")

            try:
                result = func(*args, **kwargs)
                circuit_breaker.record_success()
                return result
            except circuit_breaker.expected_exception as e:
                circuit_breaker.record_failure(e)
                if fallback:
                    logger.info(f"CircuitBreaker [{circuit_breaker.name}]: Calling fallback after failure in {func.__name__}")
                    return fallback(*args, **kwargs)
                raise

        return wrapper
    return decorator


class CircuitBreakerOpenError(Exception):
    """熔断器打开错误"""
    pass


class RetryStrategy(Enum):
    """重试策略"""
    FIXED = "fixed"                    # 固定间隔
    LINEAR_BACKOFF = "linear"          # 线性退避
    EXPONENTIAL_BACKOFF = "exponential"  # 指数退避
    EXPONENTIAL_WITH_JITTER = "exponential_with_jitter"  # 带抖动的指数退避


@dataclass
class RetryConfig:
    """重试配置"""
    max_attempts: int = 3
    initial_delay: float = 1.0
    max_delay: float = 30.0
    strategy: RetryStrategy = RetryStrategy.EXPONENTIAL_WITH_JITTER
    retryable_categories: List[ErrorCategory] = field(default_factory=lambda: [
        ErrorCategory.TRANSIENT,
        ErrorCategory.EXTERNAL
    ])

    def should_retry(self, error_info: ErrorInfo) -> bool:
        """判断是否应该重试"""
        return error_info.category in self.retryable_categories

    def get_delay(self, attempt: int) -> float:
        """计算重试延迟"""
        import random

        if self.strategy == RetryStrategy.FIXED:
            return self.initial_delay

        elif self.strategy == RetryStrategy.LINEAR_BACKOFF:
            return min(self.initial_delay * attempt, self.max_delay)

        elif self.strategy == RetryStrategy.EXPONENTIAL_BACKOFF:
            delay = self.initial_delay * (2 ** (attempt - 1))
            return min(delay, self.max_delay)

        elif self.strategy == RetryStrategy.EXPONENTIAL_WITH_JITTER:
            delay = self.initial_delay * (2 ** (attempt - 1))
            jitter = delay * 0.1 * random.random()  # 10% jitter
            return min(delay + jitter, self.max_delay)

        return self.initial_delay


def with_retry(config: Optional[RetryConfig] = None, fallback=None):
    """
    装饰器：为函数添加重试支持

    Args:
        config: 重试配置
        fallback: 降级函数（可选）
    """
    _config = config or RetryConfig()

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception: Optional[Exception] = None

            for attempt in range(1, _config.max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    error_info = ErrorInfo.from_exception(e, context=func.__name__)

                    if attempt >= _config.max_attempts or not _config.should_retry(error_info):
                        logger.error(f"Retry [{func.__name__}]: All attempts failed, last error: {e}")
                        break

                    delay = _config.get_delay(attempt)
                    logger.warning(f"Retry [{func.__name__}]: Attempt {attempt}/{_config.max_attempts} failed: {e}. Retrying in {delay:.2f}s...")
                    time.sleep(delay)

            if fallback:
                logger.info(f"Retry [{func.__name__}]: Calling fallback after all retries failed")
                return fallback(*args, **kwargs)

            raise last_exception

        return wrapper
    return decorator


@dataclass
class FallbackResult:
    """降级结果"""
    is_fallback: bool
    original_error: Optional[str] = None
    fallback_method: str = ""
    data: Any = None


class EngineComponentHealth:
    """引擎组件健康状态"""

    def __init__(self):
        self._component_status: Dict[str, bool] = {}
        self._component_errors: Dict[str, List[ErrorInfo]] = {}
        self._circuit_breakers: Dict[str, CircuitBreaker] = {}

    def register_component(self, name: str, circuit_breaker: Optional[CircuitBreaker] = None) -> None:
        """注册组件"""
        self._component_status[name] = True
        if circuit_breaker:
            self._circuit_breakers[name] = circuit_breaker

    def mark_healthy(self, name: str) -> None:
        """标记组件健康"""
        self._component_status[name] = True
        logger.info(f"Component [{name}]: marked as healthy")

    def mark_unhealthy(self, name: str, error: Optional[Exception] = None) -> None:
        """标记组件不健康"""
        self._component_status[name] = False
        if error:
            error_info = ErrorInfo.from_exception(error, context=name)
            if name not in self._component_errors:
                self._component_errors[name] = []
            self._component_errors[name].append(error_info)
        logger.warning(f"Component [{name}]: marked as unhealthy" + (f" - {error}" if error else ""))

    def is_healthy(self, name: str) -> bool:
        """检查组件是否健康"""
        return self._component_status.get(name, False)

    def get_circuit_breaker(self, name: str) -> Optional[CircuitBreaker]:
        """获取组件的熔断器"""
        return self._circuit_breakers.get(name)

    def get_all_status(self) -> Dict:
        """获取所有组件状态"""
        result = {
            "timestamp": datetime.now().isoformat(),
            "components": {}
        }

        for name, healthy in self._component_status.items():
            cb = self._circuit_breakers.get(name)
            cb_status = cb.get_status() if cb else None
            recent_errors = [
                {"category": e.category.value, "timestamp": e.timestamp.isoformat(), "message": str(e.error)}
                for e in (self._component_errors.get(name, [])[-5:])
            ]

            result["components"][name] = {
                "healthy": healthy,
                "circuit_breaker": cb_status,
                "recent_errors": recent_errors
            }

        return result


# 全局健康状态管理器
_global_health_manager: Optional[EngineComponentHealth] = None


def get_health_manager() -> EngineComponentHealth:
    """获取全局健康状态管理器"""
    global _global_health_manager
    if _global_health_manager is None:
        _global_health_manager = EngineComponentHealth()
    return _global_health_manager


def safe_execute(
    func,
    fallback_value=None,
    fallback_func=None,
    component_name: str = "",
    log_errors: bool = True
):
    """
    安全执行函数，支持降级

    Args:
        func: 要执行的函数
        fallback_value: 降级返回值
        fallback_func: 降级函数
        component_name: 组件名称（用于日志和健康检查）
        log_errors: 是否记录错误

    Returns:
        FallbackResult 对象
    """
    try:
        result = func()
        if component_name:
            get_health_manager().mark_healthy(component_name)
        return FallbackResult(is_fallback=False, data=result)
    except Exception as e:
        if log_errors:
            logger.error(f"Safe execute [{component_name}]: {type(e).__name__}: {e}")

        if component_name:
            get_health_manager().mark_unhealthy(component_name, e)

        if fallback_func:
            try:
                result = fallback_func()
                return FallbackResult(
                    is_fallback=True,
                    original_error=str(e),
                    fallback_method=fallback_func.__name__,
                    data=result
                )
            except Exception as fallback_error:
                if log_errors:
                    logger.error(f"Safe execute [{component_name}]: Fallback also failed: {fallback_error}")

        return FallbackResult(
            is_fallback=True,
            original_error=str(e),
            fallback_method="static_value" if fallback_value is not None else "none",
            data=fallback_value
        )


class DegradationLevel(Enum):
    """降级级别"""
    FULL = "full"              # 完全可用
    DEGRADED = "degraded"      # 部分降级（某些功能不可用）
    MINIMAL = "minimal"        # 最小功能（仅核心功能）
    OFFLINE = "offline"        # 完全离线


@dataclass
class SystemDegradationStatus:
    """系统降级状态"""
    level: DegradationLevel
    available_components: List[str]
    unavailable_components: List[str]
    degradation_reason: str
    timestamp: datetime

    def to_dict(self) -> Dict:
        return {
            "level": self.level.value,
            "available_components": self.available_components,
            "unavailable_components": self.unavailable_components,
            "degradation_reason": self.degradation_reason,
            "timestamp": self.timestamp.isoformat()
        }


class DegradationManager:
    """降级管理器"""

    def __init__(self):
        self._degradation_level = DegradationLevel.FULL
        self._component_dependencies: Dict[str, List[str]] = {}
        self._last_update: Optional[datetime] = None

    def register_dependency(self, component: str, depends_on: List[str]) -> None:
        """注册组件依赖关系"""
        self._component_dependencies[component] = depends_on

    def update_degradation_level(self, level: DegradationLevel, reason: str = "") -> None:
        """更新降级级别"""
        self._degradation_level = level
        self._last_update = datetime.now()
        logger.info(f"Degradation level updated to: {level.value} - {reason}")

    def get_degradation_status(self, available_components: Dict[str, bool]) -> SystemDegradationStatus:
        """获取系统降级状态"""
        available = [name for name, is_avail in available_components.items() if is_avail]
        unavailable = [name for name, is_avail in available_components.items() if not is_avail]

        # 根据可用组件计算降级级别
        if len(unavailable) == 0:
            level = DegradationLevel.FULL
        elif len(available) > 0:
            # 检查核心组件是否可用
            core_components = {"tokenizer", "vectorizer", "drift_detector"}
            core_available = core_components.intersection(set(available))
            if core_available:
                level = DegradationLevel.DEGRADED
            else:
                level = DegradationLevel.MINIMAL
        else:
            level = DegradationLevel.OFFLINE

        reason = f"{len(unavailable)} component(s) unavailable: {', '.join(unavailable)}" if unavailable else "All components available"

        return SystemDegradationStatus(
            level=level,
            available_components=available,
            unavailable_components=unavailable,
            degradation_reason=reason,
            timestamp=datetime.now()
        )


# 全局降级管理器
_global_degradation_manager: Optional[DegradationManager] = None


def get_degradation_manager() -> DegradationManager:
    """获取全局降级管理器"""
    global _global_degradation_manager
    if _global_degradation_manager is None:
        _global_degradation_manager = DegradationManager()
    return _global_degradation_manager


def create_fallback_tokenizer():
    """创建降级版分词器（简单字符分割）"""
    def simple_tokenize(text: str) -> List[str]:
        import re
        # 简单的中文分词（按标点和空格分割）
        tokens = re.findall(r'[\u4e00-\u9fa5]+', text)
        result = []
        for token in tokens:
            # 进一步分割长词
            for i in range(0, len(token), 2):
                if i + 2 <= len(token):
                    result.append(token[i:i+2])
        return result if result else [text[:2]] if len(text) >= 2 else [text]

    return simple_tokenize


def create_fallback_vectorizer(vocabulary: List[str]):
    """创建降级版向量化器（基于词频）"""
    from collections import Counter

    def simple_vectorize(texts: List[str]) -> List[List[float]]:
        # 简单词频向量
        all_tokens = []
        for text in texts:
            tokens = create_fallback_tokenizer()(text)
            all_tokens.extend(tokens)

        counter = Counter(all_tokens)
        total = len(all_tokens) if all_tokens else 1

        # 使用固定的词汇表顺序
        vector = [counter.get(word, 0) / total for word in vocabulary[:500]] if vocabulary else []
        return [vector] if vector else [[0.0] * 500]

    return simple_vectorize


# 组件熔断器实例
TOKENIZER_CIRCUIT = CircuitBreaker(
    name="tokenizer",
    failure_threshold=3,
    recovery_timeout=30.0
)

VECTORIZER_CIRCUIT = CircuitBreaker(
    name="vectorizer",
    failure_threshold=3,
    recovery_timeout=30.0
)

DRIFT_DETECTOR_CIRCUIT = CircuitBreaker(
    name="drift_detector",
    failure_threshold=3,
    recovery_timeout=30.0
)

EWMA_CIRCUIT = CircuitBreaker(
    name="ewma",
    failure_threshold=3,
    recovery_timeout=30.0
)


if __name__ == "__main__":
    # 测试代码
    print("=== 错误处理模块测试 ===\n")

    # 测试熔断器
    print("1. 测试熔断器:")
    cb = CircuitBreaker(name="test", failure_threshold=3, recovery_timeout=5.0)

    for i in range(5):
        print(f"   Attempt {i+1}: state={cb.state.value}, can_execute={cb.can_execute()}")
        if cb.can_execute():
            try:
                if i < 2:
                    cb.record_failure(Exception("Test error"))
                else:
                    cb.record_success()
            except:
                pass

    print(f"   Final status: {cb.get_status()}")

    # 测试重试配置
    print("\n2. 测试重试策略:")
    config = RetryConfig(max_attempts=3, strategy=RetryStrategy.EXPONENTIAL_WITH_JITTER)
    for attempt in range(1, 4):
        delay = config.get_delay(attempt)
        print(f"   Attempt {attempt}: delay = {delay:.3f}s")

    # 测试健康状态管理
    print("\n3. 测试健康状态管理:")
    health = EngineComponentHealth()
    health.register_component("tokenizer", TOKENIZER_CIRCUIT)
    health.register_component("vectorizer", VECTORIZER_CIRCUIT)
    health.mark_healthy("tokenizer")
    health.mark_unhealthy("vectorizer", Exception("Connection failed"))
    print(f"   Status: {health.get_all_status()}")

    # 测试降级管理
    print("\n4. 测试降级管理:")
    deg_manager = DegradationManager()
    status = deg_manager.get_degradation_status({
        "tokenizer": True,
        "vectorizer": False,
        "drift_detector": True
    })
    print(f"   Degradation status: {status.to_dict()}")

    print("\n=== 错误处理模块测试完成 ===")