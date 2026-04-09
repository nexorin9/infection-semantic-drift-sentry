"""
科室粒度漂移检测测试
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 重置全局引擎以确保测试隔离
import api_wrapper
api_wrapper._global_engine = None

from api_wrapper import SemanticDriftEngine, EngineConfig
import numpy as np


def test_department_level_detection():
    """测试科室粒度漂移检测"""
    # 创建新的引擎实例
    config = EngineConfig(
        vectorizer_type='bow',
        max_features=50,
        drift_window_size=7,
        drift_threshold=0.2
    )
    engine = SemanticDriftEngine(config)

    # 测试数据 - 多科室
    complaints = [
        '发热、咳嗽、咽痛3天',
        '腹泻、呕吐、腹痛2天',
        '发热、咳嗽',
        '腹泻、呕吐',
    ] * 5

    dates = ['2026-03-01'] * 10 + ['2026-03-02'] * 10
    departments = ['内科', '儿科', '内科', '儿科'] * 5 + ['内科', '儿科', '内科', '儿科'] * 5

    result = engine.process_complaints(complaints, dates, departments, department_level=True)

    print("=" * 60)
    print("科室粒度漂移检测测试")
    print("=" * 60)

    assert result.status == "success", f"Expected success, got {result.status}"
    print(f"✓ 处理成功: {result.message}")

    data = result.data
    assert 'department_results' in data, "Missing department_results"
    print(f"✓ 科室结果返回: {list(data['department_results'].keys())}")

    # 验证每个科室都有独立的结果
    for dept in ['内科', '儿科']:
        assert dept in data['department_results'], f"Missing results for {dept}"
        dept_results = data['department_results'][dept]
        print(f"  {dept}: {len(dept_results)} 条记录")

    # 验证单条结果包含科室粒度额外字段
    sample = data['results'][0]
    assert 'aggregate_js_divergence' in sample, "Missing aggregate_js_divergence"
    assert 'dept_ewma_value' in sample, "Missing dept_ewma_value"
    print(f"✓ 科室粒度字段完整")

    print("\n科室粒度检测状态:")
    status = engine.get_department_drift_status('内科')
    print(f"  内科: {status}")

    print("\n所有科室状态:")
    all_status = engine.get_all_department_drift_status()
    for dept, dept_status in all_status.items():
        print(f"  {dept}: {dept_status}")

    print("\n" + "=" * 60)
    print("科室粒度漂移检测测试通过!")
    print("=" * 60)


def test_department_baseline():
    """测试科室基线独立性"""
    # 创建新的引擎实例
    config = EngineConfig(
        vectorizer_type='bow',
        max_features=50,
        drift_window_size=3,
        drift_threshold=0.2
    )
    engine = SemanticDriftEngine(config)

    # 不同科室的数据
    dept1_complaints = ['发热', '咳嗽', '咽痛'] * 10
    dept2_complaints = ['腹泻', '呕吐', '皮疹'] * 10

    dates1 = ['2026-03-01'] * 10 + ['2026-03-02'] * 10
    dates2 = ['2026-03-01'] * 10 + ['2026-03-02'] * 10
    departments1 = ['科室A'] * 20
    departments2 = ['科室B'] * 20

    all_complaints = dept1_complaints + dept2_complaints
    all_dates = dates1 + dates2
    all_departments = departments1 + departments2

    result = engine.process_complaints(all_complaints, all_dates, all_departments, department_level=True)

    print("\n" + "=" * 60)
    print("科室基线独立性测试")
    print("=" * 60)

    assert result.status == "success"
    print(f"✓ 处理成功")

    # 验证科室基线存在
    baseline_a = engine.drift_detector.get_department_baseline('科室A')
    baseline_b = engine.drift_detector.get_department_baseline('科室B')

    assert baseline_a is not None, "科室A baseline should exist"
    assert baseline_b is not None, "科室B baseline should exist"
    print(f"✓ 两个科室均有基线")

    # 验证基线不同
    if not np.allclose(baseline_a, baseline_b):
        print(f"✓ 科室基线不同（正常，因为症状分布不同）")

    print("\n" + "=" * 60)
    print("科室基线独立性测试通过!")
    print("=" * 60)


def test_statistics_include_departments():
    """测试统计信息包含科室信息"""
    # 创建新的引擎实例
    config = EngineConfig(
        vectorizer_type='bow',
        max_features=50,
        drift_window_size=7,
        drift_threshold=0.2
    )
    engine = SemanticDriftEngine(config)

    complaints = ['发热'] * 20
    dates = ['2026-03-01'] * 20
    departments = ['测试科室'] * 20

    engine.process_complaints(complaints, dates, departments, department_level=True)

    stats = engine.get_statistics()

    print("\n" + "=" * 60)
    print("统计信息包含科室测试")
    print("=" * 60)

    assert 'department_count' in stats, "Missing department_count"
    assert stats['department_count'] == 1, f"Expected 1 department, got {stats['department_count']}"
    print(f"✓ 科室数量: {stats['department_count']}")

    assert 'departments' in stats, "Missing departments list"
    assert '测试科室' in stats['departments'], "Missing test department"
    print(f"✓ 科室列表: {stats['departments']}")

    assert 'department_baselines' in stats, "Missing department_baselines"
    print(f"✓ 科室基线信息: {stats['department_baselines']}")

    print("\n" + "=" * 60)
    print("统计信息测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    test_department_level_detection()
    test_department_baseline()
    test_statistics_include_departments()
    print("\n\n所有科室粒度测试通过!")