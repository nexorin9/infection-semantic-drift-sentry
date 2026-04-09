"""
CLI 主程序
命令行接口，支持彩色输出、批量检测和报告导出
"""

import argparse
import json
import csv
import sys
import os
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path

# 添加父目录到 path 以便导入模块
sys.path.insert(0, str(Path(__file__).parent))

from data_simulator import ClinicRecord, ClinicDataSimulator
from tokenizer import get_default_tokenizer
from vectorizer import BagOfWordsVectorizer
from drift_detector import DriftDetector, normalize_to_probability
from ewma_engine import EWMAController, AlertLevel as EWMAAlertLevel
from alert_engine import AlertRuleEngine, AlertLevel, DepartmentWhitelist, SeasonalBaseline

# 尝试导入 colorama（Windows 彩色输出）
try:
    from colorama import init as colorama_init, Fore, Back, Style
    colorama_init(autoreset=True)
    COLOR_AVAILABLE = True
except ImportError:
    COLOR_AVAILABLE = False
    # 提供 no-op 颜色类
    class _NoColor:
        def __getattr__(self, name):
            return ""
    Fore = _NoColor()
    Back = _NoColor()
    Style = _NoColor()


# ─────────────────────────────────────────────────────────────
# 颜色配置
# ─────────────────────────────────────────────────────────────

ALERT_COLORS = {
    "normal": Fore.GREEN,
    "concern": Fore.YELLOW,
    "warning": Fore.MAGENTA + Style.BRIGHT,   # 紫色/品红表示警告
    "urgent": Fore.RED + Style.BRIGHT,         # 亮红色表示紧急
    "header": Fore.CYAN + Style.BRIGHT,
    "info": Fore.BLUE,
    "dim": Fore.WHITE + Style.DIM,
}


def colorize(text: str, color: str) -> str:
    """为文本添加颜色"""
    if COLOR_AVAILABLE:
        return f"{color}{text}{Style.RESET_ALL}"
    return text


def print_banner():
    """打印横幅"""
    banner = f"""
{colorize('═' * 60, ALERT_COLORS['header'])}
{colorize('  门诊主诉语义漂移院感先行预警系统', ALERT_COLORS['header'])}
{colorize('  infection-semantic-drift-sentry CLI', ALERT_COLORS['dim'])}
{colorize('═' * 60, ALERT_COLORS['header'])}"""
    print(banner)


# ─────────────────────────────────────────────────────────────
# 数据加载
# ─────────────────────────────────────────────────────────────

def load_clinic_records(filepath: str) -> List[ClinicRecord]:
    """
    从 CSV 或 JSON 文件加载门诊记录

    Args:
        filepath: 文件路径

    Returns:
        门诊记录列表
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    if suffix == '.json':
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return [ClinicRecord(**item) for item in data]

    elif suffix == '.csv':
        records = []
        with open(filepath, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(ClinicRecord(
                    date=row['date'],
                    department=row['department'],
                    chief_complaint=row['chief_complaint'],
                    visit_type=row['visit_type'],
                    patient_id=row['patient_id']
                ))
        return records

    else:
        raise ValueError(f"不支持的文件格式: {suffix}，仅支持 .json 和 .csv")


def group_records_by_date(records: List[ClinicRecord]) -> Dict[str, List[ClinicRecord]]:
    """按日期分组记录"""
    groups: Dict[str, List[ClinicRecord]] = {}
    for record in records:
        if record.date not in groups:
            groups[record.date] = []
        groups[record.date].append(record)
    return groups


def group_records_by_department_and_date(records: List[ClinicRecord]) -> Dict[str, Dict[str, List[ClinicRecord]]]:
    """按科室和日期分组记录"""
    groups: Dict[str, Dict[str, List[ClinicRecord]]] = {}
    for record in records:
        if record.department not in groups:
            groups[record.department] = {}
        if record.date not in groups[record.department]:
            groups[record.department][record.date] = []
        groups[record.department][record.date].append(record)
    return groups


# ─────────────────────────────────────────────────────────────
# 核心分析引擎
# ─────────────────────────────────────────────────────────────

class DriftAnalysisEngine:
    """漂移分析引擎（整合所有组件）"""

    def __init__(
        self,
        baseline_days: int = 30,
        alert_threshold: float = 0.15,
        window_size: int = 30,
        lambda_: float = 0.3,
    ):
        self.baseline_days = baseline_days
        self.tokenizer = get_default_tokenizer()
        self.vectorizer = BagOfWordsVectorizer(max_features=500, min_df=2)
        self.drift_detector = DriftDetector(window_size=window_size, threshold=alert_threshold)
        self.ewma_controller = EWMAController(name="JS-div", lambda_=lambda_, target=0.0)
        self.alert_engine = AlertRuleEngine()
        self._vocabulary: List[str] = []
        self._baseline_initialized = False

    def _compute_daily_distribution(self, complaints: List[str]) -> tuple:
        """
        计算每日主诉分布

        Returns:
            (distribution, top_terms) 元组
        """
        if not complaints:
            return None, []

        # 分词
        all_tokens = []
        for complaint in complaints:
            tokens = self.tokenizer.tokenize(complaint)
            all_tokens.extend(tokens)

        if not all_tokens:
            return None, []

        # 词频统计
        from collections import Counter
        token_counts = Counter(all_tokens)
        top_terms = [term for term, _ in token_counts.most_common(10)]

        # 向量化
        vectors = self.vectorizer.fit_transform(complaints)

        # 聚合（按行平均）
        import numpy as np
        daily_dist = np.mean(vectors, axis=0)

        # 确保长度一致
        if len(daily_dist) < len(self._vocabulary):
            daily_dist = np.pad(daily_dist, (0, len(self._vocabulary) - len(daily_dist)))
        elif len(daily_dist) > len(self._vocabulary):
            daily_dist = daily_dist[:len(self._vocabulary)]

        # 归一化为概率分布
        return normalize_to_probability(daily_dist), top_terms

    def analyze(
        self,
        records: List[ClinicRecord],
        department: Optional[str] = None,
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        执行完整分析流程

        Args:
            records: 门诊记录列表
            department: 可选的科室过滤
            show_progress: 是否显示进度

        Returns:
            分析结果字典
        """
        # 过滤科室
        if department:
            records = [r for r in records if r.department == department]

        # 按日期分组
        daily_groups = group_records_by_date(records)
        sorted_dates = sorted(daily_groups.keys())

        if show_progress:
            print(f"\n{colorize('▶ 数据加载完成', ALERT_COLORS['info'])}")
            print(f"  {colorize('总记录数:', ALERT_COLORS['dim'])} {len(records)}")
            print(f"  {colorize('日期范围:', ALERT_COLORS['dim'])} {sorted_dates[0]} ~ {sorted_dates[-1]}")
            print(f"  {colorize('总天数:', ALERT_COLORS['dim'])} {len(sorted_dates)}")

        # ─── 阶段1: 初始化词汇表和基线 ───
        if show_progress:
            print(f"\n{colorize('▶ 构建词汇表和基线...', ALERT_COLORS['header'])}")

        # 使用前 baseline_days 天数据初始化
        baseline_records = []
        init_dates = sorted_dates[:self.baseline_days]
        for d in init_dates:
            baseline_records.extend(daily_groups[d])

        if len(baseline_records) < 50:
            # 数据不足，使用全部可用数据
            init_dates = sorted_dates
            baseline_records = records

        # 提取所有主诉文本
        init_complaints = [r.chief_complaint for r in baseline_records]
        self.vectorizer.fit(init_complaints)
        self._vocabulary = self.vectorizer.get_vocabulary()

        # 初始化基线
        init_dists = []
        for d in init_dates:
            complaints = [r.chief_complaint for r in daily_groups[d]]
            dist, _ = self._compute_daily_distribution(complaints)
            if dist is not None:
                init_dists.append(dist)

        if init_dists:
            self.drift_detector.initialize(init_dists)
            self._baseline_initialized = True

        if show_progress:
            print(f"  {colorize('词汇表大小:', ALERT_COLORS['dim'])} {len(self._vocabulary)}")
            print(f"  {colorize('基线天数:', ALERT_COLORS['dim'])} {len(init_dates)}")

        # ─── 阶段2: 漂移检测和告警评估 ───
        if show_progress:
            print(f"\n{colorize('▶ 执行漂移检测和 EWMA 分析...', ALERT_COLORS['header'])}")

        results = []
        for i, date_str in enumerate(sorted_dates):
            complaints = [r.chief_complaint for r in daily_groups[date_str]]
            dist, top_terms = self._compute_daily_distribution(complaints)

            if dist is None:
                continue

            date = datetime.strptime(date_str, "%Y-%m-%d")

            # JS-divergence 检测
            drift_result = self.drift_detector.detect(dist, date)

            # EWMA 控制图
            js_div = drift_result.get("js_divergence", 0.0)
            ewma_result = self.ewma_controller.add(date, js_div)

            # 告警评估
            alert = self.alert_engine.evaluate_ewma_result(ewma_result, department or "全院", drift_result)

            results.append({
                "date": date_str,
                "department": department or "全院",
                "js_divergence": js_div,
                "ewma_value": ewma_result.ewma,
                "ewma_ucl": ewma_result.ucl,
                "ewma_lcl": ewma_result.lcl,
                "is_anomaly": ewma_result.is_anomaly,
                "alert_level": alert.alert_level.value,
                "alert_message": alert.message,
                "drift_level": drift_result.get("drift_level", "none"),
                "top_terms": top_terms,
                "record_count": len(complaints),
            })

            if show_progress and (i + 1) % 10 == 0:
                print(f"  已处理 {i + 1}/{len(sorted_dates)} 天...")

        if show_progress:
            print(f"  {colorize('检测完成', ALERT_COLORS['info'])} 共 {len(results)} 天")

        return {
            "results": results,
            "statistics": self.alert_engine.get_statistics(),
            "vocabulary_size": len(self._vocabulary),
            "baseline_days": len(init_dates),
        }


# ─────────────────────────────────────────────────────────────
# 报告格式化
# ─────────────────────────────────────────────────────────────

def format_alert_row(result: Dict) -> str:
    """格式化单条告警结果为彩色表格行"""
    date = result["date"]
    js_div = result["js_divergence"]
    ewma = result["ewma_value"]
    level = result["alert_level"]
    dept = result["department"]
    record_count = result["record_count"]

    color = ALERT_COLORS.get(level, "")
    dim_color = ALERT_COLORS["dim"]

    # 等级标签
    level_labels = {
        "normal": "  正常  ",
        "concern": "  关注  ",
        "warning": "  警告  ",
        "urgent": "  紧急  ",
    }
    level_label = colorize(level_labels.get(level, level), color)

    # JS-divergence 着色
    if js_div > 0.35:
        js_str = colorize(f"{js_div:.4f}", ALERT_COLORS["urgent"])
    elif js_div > 0.25:
        js_str = colorize(f"{js_div:.4f}", ALERT_COLORS["warning"])
    elif js_div > 0.15:
        js_str = colorize(f"{js_div:.4f}", ALERT_COLORS["concern"])
    else:
        js_str = colorize(f"{js_div:.4f}", ALERT_COLORS["normal"])

    # EWMA 值
    ucl = result.get("ewma_ucl", 0)
    lcl = result.get("ewma_lcl", 0)
    ewma_str = f"{ewma:.4f} [{lcl:.3f},{ucl:.3f}]"

    row = (
        f"  {colorize(date, dim_color):<12} "
        f"{level_label} "
        f"JS={js_str}  "
        f"EWMA={ewma_str:<20} "
        f"{colorize(dept, dim_color):<8} "
        f"(N={record_count})"
    )
    return row


def print_alert_report(results: List[Dict], statistics: Dict):
    """打印告警报告（彩色）"""
    print(f"\n{colorize('─' * 70, ALERT_COLORS['header'])}")
    print(f"{colorize('  告警报告', ALERT_COLORS['header'])}")
    print(f"{colorize('─' * 70, ALERT_COLORS['header'])}")

    # 表头
    header = (
        f"  {colorize('日期', ALERT_COLORS['header']):<12} "
        f"{colorize('等级', ALERT_COLORS['header']):<10} "
        f"{colorize('JS-Div', ALERT_COLORS['header']):<10} "
        f"{colorize('EWMA [LCL,UCL]', ALERT_COLORS['header']):<24} "
        f"{colorize('科室', ALERT_COLORS['header']):<10} "
        f"{colorize('记录数', ALERT_COLORS['header'])}"
    )
    print(header)
    print(colorize("─" * 70, ALERT_COLORS["dim"]))

    # 告警行（只显示非正常）
    alert_rows = [r for r in results if r["alert_level"] != "normal"]
    normal_rows = [r for r in results if r["alert_level"] == "normal"]

    if alert_rows:
        for r in alert_rows:
            print(format_alert_row(r))
    else:
        print(f"  {colorize('（无异常告警）', ALERT_COLORS['dim'])}")

    print(colorize("─" * 70, ALERT_COLORS["dim"]))

    # 统计摘要
    by_level = statistics.get("by_level", {})
    total = statistics.get("total_alerts", 0)

    print(f"\n{colorize('  统计摘要', ALERT_COLORS['header'])}")
    print(f"  {colorize('总告警数:', ALERT_COLORS['dim'])} {total}")
    print(
        f"  {colorize('正常:', ALERT_COLORS['normal'])} {by_level.get('normal', 0)}  "
        f"{colorize('关注:', ALERT_COLORS['concern'])} {by_level.get('concern', 0)}  "
        f"{colorize('警告:', ALERT_COLORS['warning'])} {by_level.get('warning', 0)}  "
        f"{colorize('紧急:', ALERT_COLORS['urgent'])} {by_level.get('urgent', 0)}"
    )

    season = statistics.get("current_season", "unknown")
    print(f"  {colorize('当前季节:', ALERT_COLORS['dim'])} {'流感季' if season == 'flu_season' else '非流感季'}")
    print(f"  {colorize('白名单科室:', ALERT_COLORS['dim'])} {statistics.get('whitelisted_departments', 0)}")


def print_summary(analysis_result: Dict):
    """打印分析摘要"""
    stats = analysis_result.get("statistics", {})
    results = analysis_result.get("results", [])

    # 计算关键指标
    urgent_count = sum(1 for r in results if r["alert_level"] == "urgent")
    warning_count = sum(1 for r in results if r["alert_level"] == "warning")
    concern_count = sum(1 for r in results if r["alert_level"] == "concern")

    max_js = max((r["js_divergence"] for r in results), default=0)
    max_js_date = next((r["date"] for r in results if r["js_divergence"] == max_js), "")

    avg_js = sum(r["js_divergence"] for r in results) / len(results) if results else 0

    print(f"\n{colorize('─' * 70, ALERT_COLORS['header'])}")
    print(f"{colorize('  漂移检测摘要', ALERT_COLORS['header'])}")
    print(f"{colorize('─' * 70, ALERT_COLORS['header'])}")
    print(f"  {colorize('分析天数:', ALERT_COLORS['dim'])} {len(results)}")
    print(f"  {colorize('词汇表大小:', ALERT_COLORS['dim'])} {analysis_result.get('vocabulary_size', 0)}")
    print(f"  {colorize('基线天数:', ALERT_COLORS['dim'])} {analysis_result.get('baseline_days', 0)}")
    print()
    print(f"  {colorize('JS-Divergence:', ALERT_COLORS['header'])}")
    print(f"    最大值: {max_js:.4f} ({max_js_date})")
    print(f"    平均值: {avg_js:.4f}")
    print()
    print(f"  {colorize('告警汇总:', ALERT_COLORS['header'])}")
    print(f"    紧急: {colorize(str(urgent_count), ALERT_COLORS['urgent'])}")
    print(f"    警告: {colorize(str(warning_count), ALERT_COLORS['warning'])}")
    print(f"    关注: {colorize(str(concern_count), ALERT_COLORS['concern'])}")


# ─────────────────────────────────────────────────────────────
# 导出功能
# ─────────────────────────────────────────────────────────────

def export_to_json(results: List[Dict], filepath: str):
    """导出结果为 JSON"""
    output = {
        "generated_at": datetime.now().isoformat(),
        "total_records": len(results),
        "results": results,
    }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n{colorize('✓ JSON 导出成功:', ALERT_COLORS['normal'])} {filepath}")


def export_to_csv(results: List[Dict], filepath: str):
    """导出结果为 CSV"""
    if not results:
        return
    fieldnames = ["date", "department", "js_divergence", "ewma_value",
                  "ewma_ucl", "ewma_lcl", "is_anomaly", "alert_level",
                  "drift_level", "record_count"]
    with open(filepath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    print(f"\n{colorize('✓ CSV 导出成功:', ALERT_COLORS['normal'])} {filepath}")


# ─────────────────────────────────────────────────────────────
# CLI 主程序
# ─────────────────────────────────────────────────────────────

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        prog="python -m src.python.cli",
        description="门诊主诉语义漂移院感先行预警系统 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.python.cli --data data/sample_clinic_data.json
  python -m src.python.cli --data data/sample_clinic_data.csv --baseline-days 30 --alert-threshold 0.15
  python -m src.python.cli --data data/sample_clinic_data.csv --department 儿科 --output report.csv
        """
    )

    parser.add_argument(
        "--data", "-d",
        required=True,
        help="门诊数据文件路径（JSON 或 CSV 格式）"
    )
    parser.add_argument(
        "--baseline-days",
        type=int,
        default=30,
        help="基线窗口天数（默认: 30）"
    )
    parser.add_argument(
        "--alert-threshold",
        type=float,
        default=0.15,
        help="JS-divergence 告警阈值（默认: 0.15）"
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="滑动窗口大小（默认: 30）"
    )
    parser.add_argument(
        "--lambda",
        dest="lambda_",
        type=float,
        default=0.3,
        help="EWMA 平滑系数 λ（默认: 0.3）"
    )
    parser.add_argument(
        "--department", "-dept",
        help="仅分析指定科室"
    )
    parser.add_argument(
        "--output", "-o",
        help="导出结果文件路径（自动选择格式：.json 或 .csv）"
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="禁用彩色输出"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="静默模式（仅输出报告）"
    )

    return parser.parse_args()


def main():
    """主入口"""
    args = parse_args()

    # 禁用颜色（如请求）
    global COLOR_AVAILABLE
    if args.no_color:
        COLOR_AVAILABLE = False

    # 打印横幅
    if not args.quiet:
        print_banner()

    # ─── 加载数据 ───
    if not args.quiet:
        print(f"\n{colorize('▶ 加载数据...', ALERT_COLORS['info'])} {args.data}")

    try:
        records = load_clinic_records(args.data)
    except FileNotFoundError:
        print(f"{colorize('✗ 文件未找到:', ALERT_COLORS['urgent'])} {args.data}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"{colorize('✗ 数据加载失败:', ALERT_COLORS['urgent'])} {e}", file=sys.stderr)
        sys.exit(1)

    # ─── 执行分析 ───
    engine = DriftAnalysisEngine(
        baseline_days=args.baseline_days,
        alert_threshold=args.alert_threshold,
        window_size=args.window_size,
        lambda_=args.lambda_,
    )

    result = engine.analyze(
        records,
        department=args.department,
        show_progress=not args.quiet
    )

    # ─── 输出报告 ───
    if not args.quiet:
        print_summary(result)
        print_alert_report(result["results"], result["statistics"])

    # ─── 导出 ───
    if args.output:
        output_path = Path(args.output)
        if output_path.suffix.lower() == '.json':
            export_to_json(result["results"], args.output)
        else:
            export_to_csv(result["results"], args.output)

    if not args.quiet:
        print(f"\n{colorize('✓ 分析完成', ALERT_COLORS['normal'])}")


if __name__ == "__main__":
    main()
