"""
统一日志系统模块
提供结构化日志记录、文件输出、日志轮转功能
用于记录检测过程、告警触发、API 调用等关键事件
"""

import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
from enum import Enum
import json


class LogLevel(Enum):
    """日志级别"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogCategory(Enum):
    """日志分类"""
    GENERAL = "general"           # 通用日志
    DRIFT_DETECTION = "drift"     # 漂移检测日志
    EWMA = "ewma"                 # EWMA 控制图日志
    ALERT = "alert"               # 告警日志
    API = "api"                   # API 调用日志
    CLI = "cli"                   # CLI 日志
    DATA = "data"                 # 数据处理日志
    SYSTEM = "system"             # 系统日志


# 默认配置
DEFAULT_CONFIG = {
    "level": LogLevel.INFO.value,
    "log_dir": "logs",
    "max_bytes": 10 * 1024 * 1024,  # 10MB
    "backup_count": 7,              # 保留7个备份
    "when": "midnight",             # 每天轮转
    "console": True,
    "file": True,
    "json_format": False
}


class StructuredLogger:
    """结构化日志记录器"""

    def __init__(
        self,
        name: str,
        category: LogCategory = LogCategory.GENERAL,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        初始化结构化日志记录器

        Args:
            name: 日志记录器名称
            category: 日志分类
            config: 日志配置
        """
        self.name = name
        self.category = category
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, self.config["level"]))
        self.logger.handlers = []  # 清空已有处理器

        self._setup_handlers()

    def _setup_handlers(self) -> None:
        """设置日志处理器"""
        # 清除已有的处理器
        self.logger.handlers = []

        # 设置格式
        if self.config.get("json_format", False):
            formatter = self._json_formatter
        else:
            formatter = self._standard_formatter

        # 控制台处理器
        if self.config.get("console", True):
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.DEBUG)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

        # 文件处理器
        if self.config.get("file", True):
            log_dir = self.config.get("log_dir", "logs")
            self._ensure_log_dir(log_dir)

            # 使用轮转文件处理器
            if self.config.get("when") == "midnight":
                # 时间轮转（每天）
                file_handler = TimedRotatingFileHandler(
                    filename=os.path.join(log_dir, f"{self.name}.log"),
                    when=self.config.get("when", "midnight"),
                    interval=1,
                    backupCount=self.config.get("backup_count", 7),
                    encoding="utf-8"
                )
            else:
                # 大小轮转
                file_handler = RotatingFileHandler(
                    filename=os.path.join(log_dir, f"{self.name}.log"),
                    maxBytes=self.config.get("max_bytes", 10 * 1024 * 1024),
                    backupCount=self.config.get("backup_count", 7),
                    encoding="utf-8"
                )

            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def _ensure_log_dir(self, log_dir: str) -> None:
        """确保日志目录存在"""
        Path(log_dir).mkdir(parents=True, exist_ok=True)

    @property
    def _standard_formatter(self) -> logging.Formatter:
        """标准格式器"""
        # 使用自定义格式，包含分类信息
        class CategoryFormatter(logging.Formatter):
            def __init__(self, datefmt="%Y-%m-%d %H:%M:%S"):
                super().__init__(datefmt=datefmt)

            def format(self, record):
                # 添加 category 属性（如果不存在）
                if not hasattr(record, 'category'):
                    record.category = 'general'
                # 使用父类格式化时间
                time_str = super().formatTime(record)
                levelname = record.levelname.ljust(8)
                return f"{time_str} | {levelname} | {record.name} | {record.category} | {record.getMessage()}"

        return CategoryFormatter()

    @property
    def _json_formatter(self) -> logging.Formatter:
        """JSON 格式器"""
        def format_json(record):
            log_obj = {
                "timestamp": datetime.now().isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "category": getattr(record, "category", "general"),
                "message": record.getMessage(),
                "module": record.module,
                "function": record.funcName,
                "line": record.lineno
            }
            if hasattr(record, "extra_data"):
                log_obj["extra"] = record.extra_data
            return json.dumps(log_obj, ensure_ascii=False)

        class JSONFormatter(logging.Formatter):
            def format(self, record):
                return format_json(record)

        return JSONFormatter()

    def _make_record(self, level: int, message: str, extra_data: Optional[Dict] = None) -> logging.LogRecord:
        """创建带额外数据的日志记录"""
        record = self.logger.makeRecord(
            self.logger.name,
            level,
            "(unknown)",
            0,
            message,
            (),
            None
        )
        record.category = self.category.value
        if extra_data:
            record.extra_data = extra_data
        return record

    def debug(self, message: str, extra_data: Optional[Dict] = None) -> None:
        """记录调试级别日志"""
        self.logger.debug(message, extra=({"category": self.category.value, "extra_data": extra_data} if extra_data else {}))

    def info(self, message: str, extra_data: Optional[Dict] = None) -> None:
        """记录信息级别日志"""
        self.logger.info(message, extra=({"category": self.category.value, "extra_data": extra_data} if extra_data else {}))

    def warning(self, message: str, extra_data: Optional[Dict] = None) -> None:
        """记录警告级别日志"""
        self.logger.warning(message, extra=({"category": self.category.value, "extra_data": extra_data} if extra_data else {}))

    def error(self, message: str, extra_data: Optional[Dict] = None) -> None:
        """记录错误级别日志"""
        self.logger.error(message, extra=({"category": self.category.value, "extra_data": extra_data} if extra_data else {}))

    def critical(self, message: str, extra_data: Optional[Dict] = None) -> None:
        """记录严重错误级别日志"""
        self.logger.critical(message, extra=({"category": self.category.value, "extra_data": extra_data} if extra_data else {}))

    # 特定场景的便捷方法

    def log_drift_detection(self, department: str, js_divergence: float, is_drift: bool, **kwargs) -> None:
        """记录漂移检测结果"""
        self.info(
            f"漂移检测 | 科室={department} | JS-divergence={js_divergence:.4f} | 是否漂移={is_drift}",
            extra_data={"department": department, "js_divergence": js_divergence, "is_drift": is_drift, **kwargs}
        )

    def log_ewma_update(self, department: str, ewma_value: float, ucl: float, lcl: float, is_anomaly: bool, **kwargs) -> None:
        """记录 EWMA 更新"""
        level = self.error if is_anomaly else self.info
        level(
            f"EWMA更新 | 科室={department} | EWMA={ewma_value:.4f} | UCL={ucl:.4f} | LCL={lcl:.4f} | 异常={is_anomaly}",
            extra_data={"department": department, "ewma_value": ewma_value, "ucl": ucl, "lcl": lcl, "is_anomaly": is_anomaly, **kwargs}
        )

    def log_alert(self, department: str, alert_level: str, message: str, **kwargs) -> None:
        """记录告警"""
        level_map = {
            "normal": self.info,
            "concern": self.warning,
            "warning": self.warning,
            "urgent": self.error,
            "critical": self.critical
        }
        level_fn = level_map.get(alert_level.lower(), self.info)
        level_fn(
            f"告警 | 科室={department} | 等级={alert_level} | 消息={message}",
            extra_data={"department": department, "alert_level": alert_level, "message": message, **kwargs}
        )

    def log_api_request(self, endpoint: str, method: str, status_code: int, duration_ms: float, **kwargs) -> None:
        """记录 API 请求"""
        level = self.info if status_code < 400 else self.warning
        level(
            f"API请求 | {method} {endpoint} | 状态码={status_code} | 耗时={duration_ms:.2f}ms",
            extra_data={"endpoint": endpoint, "method": method, "status_code": status_code, "duration_ms": duration_ms, **kwargs}
        )

    def log_cli_command(self, command: str, args: Dict, result: str, **kwargs) -> None:
        """记录 CLI 命令"""
        self.info(
            f"CLI命令 | {command} | 参数={args} | 结果={result}",
            extra_data={"command": command, "args": args, "result": result, **kwargs}
        )

    def log_data_processing(self, record_count: int, processed_count: int, duration_ms: float, **kwargs) -> None:
        """记录数据处理"""
        self.info(
            f"数据处理 | 总数={record_count} | 已处理={processed_count} | 耗时={duration_ms:.2f}ms",
            extra_data={"record_count": record_count, "processed_count": processed_count, "duration_ms": duration_ms, **kwargs}
        )


# 全局日志记录器实例
_loggers: Dict[str, StructuredLogger] = {}


def get_logger(
    name: str,
    category: LogCategory = LogCategory.GENERAL,
    config: Optional[Dict[str, Any]] = None
) -> StructuredLogger:
    """
    获取或创建日志记录器

    Args:
        name: 日志记录器名称
        category: 日志分类
        config: 日志配置

    Returns:
        结构化日志记录器实例
    """
    global _loggers

    # 如果已存在，直接返回
    if name in _loggers:
        return _loggers[name]

    # 创建新的日志记录器
    logger = StructuredLogger(name, category, config)
    _loggers[name] = logger
    return logger


def get_drift_logger(config: Optional[Dict[str, Any]] = None) -> StructuredLogger:
    """获取漂移检测专用日志记录器"""
    return get_logger("drift_detector", LogCategory.DRIFT_DETECTION, config)


def get_ewma_logger(config: Optional[Dict[str, Any]] = None) -> StructuredLogger:
    """获取 EWMA 专用日志记录器"""
    return get_logger("ewma_engine", LogCategory.EWMA, config)


def get_alert_logger(config: Optional[Dict[str, Any]] = None) -> StructuredLogger:
    """获取告警专用日志记录器"""
    return get_logger("alert_engine", LogCategory.ALERT, config)


def get_api_logger(config: Optional[Dict[str, Any]] = None) -> StructuredLogger:
    """获取 API 专用日志记录器"""
    return get_logger("api_server", LogCategory.API, config)


def get_cli_logger(config: Optional[Dict[str, Any]] = None) -> StructuredLogger:
    """获取 CLI 专用日志记录器"""
    return get_logger("cli", LogCategory.CLI, config)


def get_system_logger(config: Optional[Dict[str, Any]] = None) -> StructuredLogger:
    """获取系统专用日志记录器"""
    return get_logger("system", LogCategory.SYSTEM, config)


def configure_logging(config: Dict[str, Any]) -> None:
    """
    配置全局日志系统

    Args:
        config: 日志配置字典
    """
    global _loggers

    # 清空所有日志记录器
    _loggers.clear()

    # 配置根日志级别
    root_level = config.get("level", "INFO")
    logging.getLogger().setLevel(getattr(logging, root_level))

    # 如果配置了全局日志目录，设置默认配置
    if "log_dir" in config:
        DEFAULT_CONFIG["log_dir"] = config["log_dir"]

    if "max_bytes" in config:
        DEFAULT_CONFIG["max_bytes"] = config["max_bytes"]

    if "backup_count" in config:
        DEFAULT_CONFIG["backup_count"] = config["backup_count"]


def setup_logging(
    log_dir: str = "logs",
    level: str = "INFO",
    console: bool = True,
    file: bool = True,
    json_format: bool = False
) -> None:
    """
    快速设置日志系统

    Args:
        log_dir: 日志目录
        level: 日志级别
        console: 是否输出到控制台
        file: 是否输出到文件
        json_format: 是否使用 JSON 格式
    """
    configure_logging({
        "level": level,
        "log_dir": log_dir,
        "console": console,
        "file": file,
        "json_format": json_format
    })


def reset_logging() -> None:
    """重置日志系统"""
    global _loggers
    _loggers.clear()
    logging.getLogger().handlers = []


if __name__ == "__main__":
    # 测试代码
    print("=== 日志系统测试 ===\n")

    # 设置日志系统
    setup_logging(log_dir="logs", level="DEBUG", console=True, file=True)

    # 获取各类日志记录器
    drift_logger = get_drift_logger()
    ewma_logger = get_ewma_logger()
    alert_logger = get_alert_logger()
    api_logger = get_api_logger()
    cli_logger = get_cli_logger()

    # 测试基本日志
    drift_logger.info("这是漂移检测日志")
    ewma_logger.warning("这是 EWMA 警告日志")
    alert_logger.error("这是告警错误日志")
    api_logger.info("这是 API 日志")
    cli_logger.debug("这是 CLI 调试日志")

    # 测试带额外数据的日志
    drift_logger.log_drift_detection(
        department="内科",
        js_divergence=0.234,
        is_drift=True
    )

    ewma_logger.log_ewma_update(
        department="儿科",
        ewma_value=0.456,
        ucl=0.5,
        lcl=0.1,
        is_anomaly=False
    )

    alert_logger.log_alert(
        department="急诊科",
        alert_level="warning",
        message="检测到异常告警"
    )

    api_logger.log_api_request(
        endpoint="/api/drift/detect",
        method="POST",
        status_code=200,
        duration_ms=123.45
    )

    cli_logger.log_cli_command(
        command="detect",
        args={"--date": "2026-03-01", "--dept": "内科"},
        result="success"
    )

    print("\n=== 日志系统测试完成 ===")
    print(f"日志文件保存在: logs/ 目录")
