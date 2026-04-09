"""
CLI 功能测试
"""

import sys
import os
import json
import tempfile
from pathlib import Path

# 添加 src/python 到 path
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "python"))

from cli import (
    load_clinic_records,
    group_records_by_date,
    group_records_by_department_and_date,
    DriftAnalysisEngine,
    format_alert_row,
    COLOR_AVAILABLE,
)


def test_load_clinic_records_json():
    """测试 JSON 数据加载"""
    # 使用项目内置的示例数据
    project_root = Path(__file__).parent.parent
    sample_data = project_root / "data" / "sample_clinic_data.json"

    if not sample_data.exists():
        print("  [SKIP] 示例数据不存在")
        return

    records = load_clinic_records(str(sample_data))
    assert len(records) > 0, "应加载到记录"
    assert records[0].date is not None
    assert records[0].department is not None
    assert records[0].chief_complaint is not None
    print(f"  [PASS] JSON 加载: {len(records)} 条记录")


def test_load_clinic_records_csv():
    """测试 CSV 数据导出和加载"""
    project_root = Path(__file__).parent.parent
    sample_data = project_root / "data" / "sample_clinic_data.json"

    if not sample_data.exists():
        print("  [SKIP] 示例数据不存在")
        return

    records = load_clinic_records(str(sample_data))

    # 导出为 CSV
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
        csv_path = f.name

    try:
        import csv
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['date', 'department', 'chief_complaint', 'visit_type', 'patient_id'])
            writer.writeheader()
            for r in records:
                writer.writerow({
                    'date': r.date,
                    'department': r.department,
                    'chief_complaint': r.chief_complaint,
                    'visit_type': r.visit_type,
                    'patient_id': r.patient_id,
                })

        csv_records = load_clinic_records(csv_path)
        assert len(csv_records) == len(records)
        assert csv_records[0].date == records[0].date
        print(f"  [PASS] CSV 加载: {len(csv_records)} 条记录")
    finally:
        os.unlink(csv_path)


def test_group_records_by_date():
    """测试按日期分组"""
    from data_simulator import ClinicRecord

    records = [
        ClinicRecord("2026-03-01", "内科", "发热", "门诊", "P1"),
        ClinicRecord("2026-03-01", "内科", "咳嗽", "门诊", "P2"),
        ClinicRecord("2026-03-02", "内科", "腹泻", "门诊", "P3"),
    ]

    groups = group_records_by_date(records)
    assert len(groups) == 2
    assert len(groups["2026-03-01"]) == 2
    assert len(groups["2026-03-02"]) == 1
    print("  [PASS] 按日期分组")


def test_group_records_by_department_and_date():
    """测试按科室和日期分组"""
    from data_simulator import ClinicRecord

    records = [
        ClinicRecord("2026-03-01", "内科", "发热", "门诊", "P1"),
        ClinicRecord("2026-03-01", "儿科", "咳嗽", "门诊", "P2"),
        ClinicRecord("2026-03-02", "内科", "腹泻", "门诊", "P3"),
    ]

    groups = group_records_by_department_and_date(records)
    assert "内科" in groups
    assert "儿科" in groups
    assert len(groups["内科"]["2026-03-01"]) == 1
    assert len(groups["儿科"]["2026-03-01"]) == 1
    print("  [PASS] 按科室+日期分组")


def test_analysis_engine():
    """测试完整分析流程"""
    project_root = Path(__file__).parent.parent
    sample_data = project_root / "data" / "sample_clinic_data.json"

    if not sample_data.exists():
        print("  [SKIP] 示例数据不存在")
        return

    records = load_clinic_records(str(sample_data))

    # 只取前 100 条加速测试
    test_records = records[:100]

    engine = DriftAnalysisEngine(
        baseline_days=5,
        alert_threshold=0.15,
        window_size=5,
        lambda_=0.3,
    )

    result = engine.analyze(test_records, show_progress=False)

    assert "results" in result
    assert "statistics" in result
    assert len(result["results"]) > 0
    print(f"  [PASS] 分析引擎: {len(result['results'])} 天数据, {result['statistics']['total_alerts']} 条告警")


def test_format_alert_row():
    """测试告警行格式化"""
    result = {
        "date": "2026-03-15",
        "department": "内科",
        "js_divergence": 0.25,
        "ewma_value": 0.12,
        "ewma_ucl": 0.3,
        "ewma_lcl": 0.0,
        "is_anomaly": False,
        "alert_level": "warning",
        "drift_level": "medium",
        "record_count": 150,
    }

    row = format_alert_row(result)
    assert "2026-03-15" in row
    assert "warning" in row.lower() or "警告" in row
    print(f"  [PASS] 告警行格式化（color={COLOR_AVAILABLE}）")


def test_color_disabled():
    """测试无颜色模式"""
    # 模拟 --no-color
    import cli as cli_module
    orig = cli_module.COLOR_AVAILABLE
    cli_module.COLOR_AVAILABLE = False

    result = {
        "date": "2026-03-15",
        "department": "内科",
        "js_divergence": 0.25,
        "ewma_value": 0.12,
        "ewma_ucl": 0.3,
        "ewma_lcl": 0.0,
        "is_anomaly": False,
        "alert_level": "warning",
        "drift_level": "medium",
        "record_count": 150,
    }

    row = cli_module.format_alert_row(result)
    # 无颜色时不应包含 ANSI 转义序列（\x1b[）
    import re
    has_ansi = bool(re.search(r'\x1b\[[0-9;]*m', row))
    assert not has_ansi, f"row should not contain ANSI codes but got: {repr(row)}"
    cli_module.COLOR_AVAILABLE = orig
    print("  [PASS] 无颜色模式")


def main():
    print("\n=== CLI 测试 ===\n")

    test_load_clinic_records_json()
    test_load_clinic_records_csv()
    test_group_records_by_date()
    test_group_records_by_department_and_date()
    test_analysis_engine()
    test_format_alert_row()
    test_color_disabled()

    print("\n=== 全部测试通过 ===\n")


if __name__ == "__main__":
    main()
