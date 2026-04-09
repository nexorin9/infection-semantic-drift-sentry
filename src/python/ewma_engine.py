"""
EWMA 控制图引擎
用于监控 JS-divergence 时序信号的异常波动，建立正常波动基线并检测异常点
支持多指标同时监控和动态控制限调整
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum


class AlertLevel(Enum):
    """告警等级"""
    NORMAL = "normal"
    CONCERN = "concern"  # 关注
    WARNING = "warning"
    URGENT = "urgent"

    def __str__(self):
        return self.value


@dataclass
class EWMAPoint:
    """EWMA 控制图单个数据点"""
    date: datetime
    value: float
    ewma: float
    ucl: float
    lcl: float
    is_anomaly: bool
    alert_level: str
    z_score: float = 0.0


@dataclass
class EWMAResult:
    """EWMA 控制图检测结果"""
    date: datetime
    value: float
    ewma: float
    ucl: float
    lcl: float
    is_anomaly: bool
    alert_level: str
    z_score: float
    message: str


class EWMAController:
    """EWMA 控制图控制器"""

    # 默认参数
    DEFAULT_LAMBDA = 0.3  # 平滑系数
    DEFAULT_L = 3.0  # 控制限系数（3-sigma）
    DEFAULT_TARGET = 0.0  # 目标值（JS-divergence 正常时接近 0）

    def __init__(
        self,
        name: str = "default",
        lambda_: float = DEFAULT_LAMBDA,
        L: float = DEFAULT_L,
        target: float = DEFAULT_TARGET,
        sigma0: Optional[float] = None,  # 已知标准差（可选）
        history_size: int = 100
    ):
        """
        初始化 EWMA 控制图

        Args:
            name: 指标名称
            lambda_: 平滑系数 (0 < lambda <= 1)，越小越重视历史数据
            L: 控制限系数（通常为 3）
            target: 目标值
            sigma0: 已知标准差（若为 None，则从数据中估计）
            history_size: 保存历史数据点数量
        """
        self.name = name
        self.lambda_ = lambda_
        self.L = L
        self.target = target
        self.sigma0 = sigma0
        self.history_size = history_size

        # EWMA 状态
        self.ewma_history: List[float] = []
        self.value_history: List[float] = []
        self.date_history: List[datetime] = []
        self.ucl_history: List[float] = []
        self.lcl_history: List[float] = []

        self._ewma: Optional[float] = None
        self._initialized = False

    def reset(self) -> None:
        """重置 EWMA 控制图"""
        self.ewma_history = []
        self.value_history = []
        self.date_history = []
        self.ucl_history = []
        self.lcl_history = []
        self._ewma = None
        self._initialized = False

    def _estimate_sigma(self, values: List[float]) -> float:
        """
        从历史数据估计标准差

        Args:
            values: 历史值列表

        Returns:
            估计的标准差
        """
        if len(values) < 2:
            return 1.0  # 默认值

        # 使用滚动标准差，最后N个值
        recent = values[-min(len(values), 30):]
        return np.std(recent, ddof=1) if len(recent) > 1 else 1.0

    def _compute_control_limits(self, sigma: float, n: int = None) -> Tuple[float, float]:
        """
        计算控制限

        UCL = target + L * sigma * sqrt(lambda / (2 - lambda))
        LCL = target - L * sigma * sqrt(lambda / (2 - lambda))

        Args:
            sigma: 标准差
            n: 样本数量（用于调整初期置信区间）

        Returns:
            (UCL, LCL)
        """
        # 调整因子（初期数据控制限更宽）
        adjustment = 1.0
        if n is not None and n < 10:
            adjustment = np.sqrt(n / 10)

        factor = np.sqrt(self.lambda_ / (2 - self.lambda_))
        limit = self.L * sigma * factor * adjustment

        ucl = self.target + limit
        lcl = self.target - limit

        return ucl, lcl

    def _compute_ewma(self, value: float, prev_ewma: Optional[float] = None) -> float:
        """
        计算 EWMA

        EWMA_t = lambda * x_t + (1 - lambda) * EWMA_{t-1}

        Args:
            value: 当前值
            prev_ewma: 前一个 EWMA 值

        Returns:
            新的 EWMA 值
        """
        if prev_ewma is None:
            return value  # 第一个值

        return self.lambda_ * value + (1 - self.lambda_) * prev_ewma

    def _classify_alert(self, value: float, ewma: float, ucl: float, lcl: float) -> Tuple[bool, str]:
        """
        分类告警等级

        Args:
            value: 当前值
            ewma: EWMA 值
            ucl: 上控制限
            lcl: 下控制限

        Returns:
            (是否异常, 告警等级)
        """
        # 计算到控制限的距离
        if ucl > lcl:
            limit_range = ucl - lcl
            dist_to_ucl = (ucl - ewma) / limit_range if limit_range > 0 else 0
            dist_to_lcl = (ewma - lcl) / limit_range if limit_range > 0 else 0
            max_dist = max(dist_to_ucl, dist_to_lcl)
        else:
            max_dist = 0

        # 判断是否超出控制限
        if ewma > ucl or ewma < lcl:
            # 超出控制限
            if abs(ewma - ucl) > abs(ewma - lcl) * 2:
                return True, AlertLevel.URGENT.value
            elif ewma > ucl * 1.5 or ewma < lcl * 0.5:
                return True, AlertLevel.WARNING.value
            else:
                return True, AlertLevel.WARNING.value
        elif max_dist > 0.7:
            # 接近控制限
            return False, AlertLevel.CONCERN.value
        elif max_dist > 0.5:
            # 接近警戒线
            return False, AlertLevel.CONCERN.value
        else:
            return False, AlertLevel.NORMAL.value

    def _compute_z_score(self, value: float, ewma: float, sigma: float) -> float:
        """
        计算 Z-score

        Args:
            value: 当前值
            ewma: EWMA 值
            sigma: 标准差

        Returns:
            Z-score
        """
        if sigma <= 0:
            return 0.0
        return (value - ewma) / sigma

    def add(self, date: datetime, value: float) -> EWMAResult:
        """
        添加新数据点

        Args:
            date: 日期
            value: JS-divergence 值

        Returns:
            检测结果
        """
        # 计算或估计 sigma
        if self.sigma0 is not None:
            sigma = self.sigma0
        elif len(self.value_history) >= 5:
            sigma = self._estimate_sigma(self.value_history)
        else:
            sigma = max(value, 0.1) if value > 0 else 0.1

        # 计算控制限
        n = len(self.value_history) + 1
        ucl, lcl = self._compute_control_limits(sigma, n)

        # 计算 EWMA
        self._ewma = self._compute_ewma(value, self._ewma)

        # 判断异常
        is_anomaly, alert_level = self._classify_alert(value, self._ewma, ucl, lcl)

        # 计算 Z-score
        z_score = self._compute_z_score(value, self._ewma, sigma)

        # 生成消息
        if is_anomaly:
            if self._ewma > ucl:
                message = f"【{self.name}】EWMA={self._ewma:.4f} > UCL={ucl:.4f}，超出上控制限，请关注！"
            else:
                message = f"【{self.name}】EWMA={self._ewma:.4f} < LCL={lcl:.4f}，超出下控制限，请关注！"
        elif alert_level == AlertLevel.CONCERN.value:
            message = f"【{self.name}】EWMA={self._ewma:.4f} 接近控制限，建议关注"
        else:
            message = f"【{self.name}】EWMA={self._ewma:.4f} 在控制限内，运行正常"

        # 保存历史
        self.date_history.append(date)
        self.value_history.append(value)
        self.ewma_history.append(self._ewma)
        self.ucl_history.append(ucl)
        self.lcl_history.append(lcl)

        # 限制历史长度
        if len(self.date_history) > self.history_size:
            self.date_history = self.date_history[-self.history_size:]
            self.value_history = self.value_history[-self.history_size:]
            self.ewma_history = self.ewma_history[-self.history_size:]
            self.ucl_history = self.ucl_history[-self.history_size:]
            self.lcl_history = self.lcl_history[-self.history_size:]

        self._initialized = True

        return EWMAResult(
            date=date,
            value=value,
            ewma=self._ewma,
            ucl=ucl,
            lcl=lcl,
            is_anomaly=is_anomaly,
            alert_level=alert_level,
            z_score=z_score,
            message=message
        )

    def get_status(self) -> Dict:
        """
        获取当前控制图状态

        Returns:
            状态字典
        """
        if not self._initialized:
            return {
                "initialized": False,
                "name": self.name,
                "ewma": None,
                "ucl": None,
                "lcl": None,
                "recent_anomalies": 0
            }

        recent_anomalies = sum(1 for p in zip(self.ewma_history, self.ucl_history, self.lcl_history)
                              if len(p) == 3 and (p[0] > p[1] or p[0] < p[2]))

        return {
            "initialized": True,
            "name": self.name,
            "ewma": self._ewma,
            "ucl": self.ucl_history[-1] if self.ucl_history else None,
            "lcl": self.lcl_history[-1] if self.lcl_history else None,
            "value": self.value_history[-1] if self.value_history else None,
            "recent_anomalies": recent_anomalies,
            "total_points": len(self.value_history)
        }

    def get_history(self) -> List[EWMAPoint]:
        """
        获取历史数据点

        Returns:
            历史数据点列表
        """
        points = []
        for i in range(len(self.date_history)):
            is_anomaly, alert_level = self._classify_alert(
                self.value_history[i],
                self.ewma_history[i],
                self.ucl_history[i],
                self.lcl_history[i]
            )

            sigma = self.sigma0 if self.sigma0 else (self._estimate_sigma(self.value_history) if len(self.value_history) >= 5 else 0.1)
            z_score = self._compute_z_score(self.value_history[i], self.ewma_history[i], sigma)

            points.append(EWMAPoint(
                date=self.date_history[i],
                value=self.value_history[i],
                ewma=self.ewma_history[i],
                ucl=self.ucl_history[i],
                lcl=self.lcl_history[i],
                is_anomaly=is_anomaly,
                alert_level=alert_level,
                z_score=z_score
            ))
        return points


class MultiMetricEWMAController:
    """多指标 EWMA 控制图控制器"""

    def __init__(self, default_lambda: float = 0.3, default_L: float = 3.0):
        """
        初始化多指标控制器

        Args:
            default_lambda: 默认平滑系数
            default_L: 默认控制限系数
        """
        self.default_lambda = default_lambda
        self.default_L = default_L
        self.controllers: Dict[str, EWMAController] = {}
        self.alert_history: List[Dict] = []

    def add_metric(
        self,
        name: str,
        lambda_: Optional[float] = None,
        L: Optional[float] = None,
        target: float = 0.0,
        sigma0: Optional[float] = None
    ) -> EWMAController:
        """
        添加监控指标

        Args:
            name: 指标名称
            lambda_: 平滑系数
            L: 控制限系数
            target: 目标值
            sigma0: 已知标准差

        Returns:
            创建的控制器
        """
        controller = EWMAController(
            name=name,
            lambda_=lambda_ if lambda_ is not None else self.default_lambda,
            L=L if L is not None else self.default_L,
            target=target,
            sigma0=sigma0
        )
        self.controllers[name] = controller
        return controller

    def add(self, metric_name: str, date: datetime, value: float) -> EWMAResult:
        """
        添加数据点

        Args:
            metric_name: 指标名称
            date: 日期
            value: 值

        Returns:
            检测结果
        """
        if metric_name not in self.controllers:
            self.add_metric(metric_name)

        result = self.controllers[metric_name].add(date, value)

        # 记录告警
        if result.is_anomaly or result.alert_level != AlertLevel.NORMAL.value:
            self.alert_history.append({
                "metric": metric_name,
                "date": date,
                "value": value,
                "ewma": result.ewma,
                "alert_level": result.alert_level,
                "message": result.message
            })

        return result

    def get_metric_status(self, metric_name: str) -> Dict:
        """获取指定指标状态"""
        if metric_name not in self.controllers:
            return {"initialized": False, "name": metric_name}
        return self.controllers[metric_name].get_status()

    def get_all_status(self) -> Dict[str, Dict]:
        """获取所有指标状态"""
        return {name: ctrl.get_status() for name, ctrl in self.controllers.items()}

    def get_anomalies(self, metric_name: Optional[str] = None) -> List[Dict]:
        """
        获取异常记录

        Args:
            metric_name: 指标名称（可选，为 None 则返回所有指标）

        Returns:
            异常记录列表
        """
        if metric_name is not None:
            return [a for a in self.alert_history if a["metric"] == metric_name]
        return self.alert_history

    def get_recent_anomalies(self, n: int = 10) -> List[Dict]:
        """获取最近 N 条异常记录"""
        return self.alert_history[-n:]


class EWMAControlChartBuilder:
    """EWMA 控制图数据构建器（用于可视化）"""

    @staticmethod
    def build_chart_data(controller: EWMAController) -> Dict:
        """
        构建 ECharts 图表数据

        Args:
            controller: EWMA 控制器

        Returns:
            图表数据字典
        """
        history = controller.get_history()

        dates = [p.date.strftime("%Y-%m-%d") for p in history]
        values = [p.value for p in history]
        ewmas = [p.ewma for p in history]
        ucls = [p.ucl for p in history]
        lcls = [p.lcl for p in history]

        # 标记异常点
        anomaly_indices = [i for i, p in enumerate(history) if p.is_anomaly]

        return {
            "dates": dates,
            "values": values,
            "ewmas": ewmas,
            "ucls": ucls,
            "lcls": lcls,
            "anomaly_indices": anomaly_indices,
            "name": controller.name
        }

    @staticmethod
    def build_multi_chart_data(multi_controller: MultiMetricEWMAController) -> Dict[str, Dict]:
        """
        构建多指标图表数据

        Args:
            multi_controller: 多指标控制器

        Returns:
            各指标图表数据字典
        """
        return {
            name: EWMAControlChartBuilder.build_chart_data(ctrl)
            for name, ctrl in multi_controller.controllers.items()
        }


if __name__ == "__main__":
    # 测试代码
    print("=== EWMA 控制图引擎测试 ===\n")

    # 创建控制器
    controller = EWMAController(name="JS-divergence", lambda_=0.3, L=3.0, target=0.0)

    # 模拟正常基线数据
    print("【场景1】正常波动：")
    np.random.seed(42)
    for i in range(10):
        date = datetime(2024, 1, 1 + i)
        # 正常值围绕 0.1 波动
        value = 0.1 + np.random.randn() * 0.02
        result = controller.add(date, value)
        status = "异常!" if result.is_anomaly else "正常"
        print(f"  Day {i+1}: value={value:.4f}, EWMA={result.ewma:.4f}, UCL={result.ucl:.4f}, LCL={result.lcl:.4f}, {status}")

    print("\n【场景2】漂移信号出现：")
    for i in range(5):
        date = datetime(2024, 1, 11 + i)
        # 漂移值明显升高
        value = 0.25 + np.random.randn() * 0.02
        result = controller.add(date, value)
        status = "异常!" if result.is_anomaly else "正常"
        print(f"  Day {i+1}: value={value:.4f}, EWMA={result.ewma:.4f}, UCL={result.ucl:.4f}, LCL={result.lcl:.4f}, {status}")

    print("\n【场景3】多指标监控：")
    multi = MultiMetricEWMAController(default_lambda=0.3)
    multi.add_metric("JS-divergence", target=0.0)
    multi.add_metric("咳嗽症状占比", target=0.2, sigma0=0.05)

    for i in range(8):
        date = datetime(2024, 1, 1 + i)
        js_value = 0.1 + np.random.randn() * 0.02 if i < 5 else 0.2 + np.random.randn() * 0.02
        cough_ratio = 0.2 + np.random.randn() * 0.01 if i < 5 else 0.25 + np.random.randn() * 0.01

        r1 = multi.add("JS-divergence", date, js_value)
        r2 = multi.add("咳嗽症状占比", date, cough_ratio)

        print(f"  Day {i+1}: JS={r1.ewma:.4f}(异常={r1.is_anomaly}), 咳嗽={r2.ewma:.4f}(异常={r2.is_anomaly})")

    print("\n状态摘要：")
    for name, status in multi.get_all_status().items():
        print(f"  {name}: {status}")

    print("\n异常历史：")
    for a in multi.get_recent_anomalies(5):
        print(f"  {a['date']} - {a['metric']}: {a['alert_level']} - {a['message']}")