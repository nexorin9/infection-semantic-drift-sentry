"""
科室粒度漂移检测并行计算测试
"""

import pytest
import numpy as np
import sys
import os
import time

# 添加 src/python 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from drift_detector import (
    DepartmentalDriftDetector,
    normalize_to_probability
)


class TestParallelDriftDetector:
    """测试并行漂移检测"""

    def test_parallel_detector_initialization(self):
        """测试并行检测器初始化"""
        detector = DepartmentalDriftDetector(window_size=7, threshold=0.2)
        info = detector.get_parallel_info()

        assert "cpu_count" in info
        assert "recommended_workers" in info
        assert info["cpu_count"] >= 1
        assert info["recommended_workers"] >= 1

    def test_parallel_results_match_sequential(self):
        """测试并行计算结果与顺序计算结果一致"""
        np.random.seed(42)

        # 创建检测器
        detector_seq = DepartmentalDriftDetector(window_size=7, threshold=0.2)
        detector_par = DepartmentalDriftDetector(window_size=7, threshold=0.2)

        # 词汇表
        vocab = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹", "头痛", "咽痛", "乏力"]
        vocab_len = len(vocab)

        # 初始化基线（相同数据）
        initial_distributions = {
            "内科": np.random.rand(vocab_len) + 0.1,
            "儿科": np.random.rand(vocab_len) + 0.1,
            "皮肤科": np.random.rand(vocab_len) + 0.1,
            "急诊科": np.random.rand(vocab_len) + 0.1,
        }

        for dept, dist in initial_distributions.items():
            dist = normalize_to_probability(dist)
            detector_seq.detect(dept, dist)
            detector_par.detect(dept, dist)

        # 测试数据
        test_distributions = {
            "内科": np.random.rand(vocab_len) + 0.1,
            "儿科": np.random.rand(vocab_len) + 0.1,
            "皮肤科": np.random.rand(vocab_len) + 0.1,
            "急诊科": np.random.rand(vocab_len) + 0.1,
        }

        for dept, dist in test_distributions.items():
            dist = normalize_to_probability(dist)

        # 顺序计算
        seq_results = detector_seq.detect_batch(test_distributions)

        # 并行计算
        par_results = detector_par.detect_batch_parallel(test_distributions)

        # 比较结果（排除 _summary 字段）
        for dept in test_distributions.keys():
            seq_result = seq_results[dept]
            par_result = par_results[dept]

            assert abs(seq_result["js_divergence"] - par_result["js_divergence"]) < 1e-6, \
                f"科室 {dept} JS散度不匹配: seq={seq_result['js_divergence']}, par={par_result['js_divergence']}"
            assert seq_result["is_drift"] == par_result["is_drift"], \
                f"科室 {dept} 漂移判定不匹配"
            assert seq_result["drift_level"] == par_result["drift_level"], \
                f"科室 {dept} 漂移等级不匹配"

        # 比较汇总信息
        assert seq_results["_summary"]["any_drift"] == par_results["_summary"]["any_drift"]
        assert abs(seq_results["_summary"]["max_js_divergence"] - par_results["_summary"]["max_js_divergence"]) < 1e-6

    def test_parallel_with_single_department(self):
        """测试单科室情况（应该回退到顺序执行）"""
        detector = DepartmentalDriftDetector(window_size=7, threshold=0.2)

        vocab_len = 8
        distributions = {
            "内科": np.random.rand(vocab_len) + 0.1
        }

        result = detector.detect_batch_parallel(distributions)

        assert "内科" in result
        assert "_summary" in result
        assert result["_summary"]["total_departments"] == 1

    def test_parallel_performance(self):
        """测试并行计算性能"""
        np.random.seed(42)

        # 创建检测器
        detector = DepartmentalDriftDetector(window_size=7, threshold=0.2)

        vocab_len = 500  # 较大词汇表
        num_departments = 10

        # 初始化
        for i in range(num_departments):
            dept = f"科室{i}"
            dist = normalize_to_probability(np.random.rand(vocab_len) + 0.1)
            detector.detect(dept, dist)

        # 测试数据
        test_distributions = {
            f"科室{i}": normalize_to_probability(np.random.rand(vocab_len) + 0.1)
            for i in range(num_departments)
        }

        # 并行计算
        start = time.time()
        par_results = detector.detect_batch_parallel(test_distributions)
        par_time = time.time() - start

    def test_parallel_error_handling(self):
        """测试并行计算错误处理"""
        detector = DepartmentalDriftDetector(window_size=7, threshold=0.2)

        vocab_len = 8
        distributions = {
            "内科": np.random.rand(vocab_len),
            "儿科": np.random.rand(vocab_len),
        }

        # 正常执行
        result = detector.detect_batch_parallel(distributions)

        assert "内科" in result
        assert "儿科" in result
        assert "_summary" in result

    def test_parallel_empty_distribution(self):
        """测试空分布处理"""
        detector = DepartmentalDriftDetector(window_size=7, threshold=0.2)

        vocab_len = 8
        distributions = {
            "内科": np.zeros(vocab_len),  # 全零分布
            "儿科": np.random.rand(vocab_len),
        }

        result = detector.detect_batch_parallel(distributions)

        # 全零分布应该返回零分布（均匀分布）
        assert "内科" in result
        assert "儿科" in result


class TestParallelDriftDetectorEdgeCases:
    """测试并行漂移检测边界情况"""

    def test_many_departments(self):
        """测试多科室情况"""
        np.random.seed(42)

        detector = DepartmentalDriftDetector(window_size=7, threshold=0.2)

        vocab_len = 100
        num_departments = 20

        # 初始化
        for i in range(num_departments):
            dept = f"科室{i}"
            dist = normalize_to_probability(np.random.rand(vocab_len) + 0.1)
            detector.detect(dept, dist)

        # 测试数据
        test_distributions = {
            f"科室{i}": normalize_to_probability(np.random.rand(vocab_len) + 0.1)
            for i in range(num_departments)
        }

        result = detector.detect_batch_parallel(test_distributions)

        assert result["_summary"]["total_departments"] == num_departments
        assert len(result) == num_departments + 1  # +1 for _summary

    def test_large_vocabulary(self):
        """测试大词汇表情况"""
        np.random.seed(42)

        detector = DepartmentalDriftDetector(window_size=7, threshold=0.2)

        vocab_len = 1000
        departments = ["内科", "儿科", "皮肤科"]

        # 初始化
        for dept in departments:
            dist = normalize_to_probability(np.random.rand(vocab_len) + 0.1)
            detector.detect(dept, dist)

        # 测试数据
        test_distributions = {
            dept: normalize_to_probability(np.random.rand(vocab_len) + 0.1)
            for dept in departments
        }

        result = detector.detect_batch_parallel(test_distributions)

        assert result["_summary"]["total_departments"] == len(departments)
        for dept in departments:
            assert dept in result
            assert result[dept]["js_divergence"] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])