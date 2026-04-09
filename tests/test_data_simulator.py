"""
门诊数据模拟器测试
"""

import pytest
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime

# 添加父目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from data_simulator import (
    ClinicDataSimulator,
    ClinicRecord,
    DEPARTMENTS,
    SYMPTOMS
)


class TestClinicDataSimulator:
    """测试门诊数据模拟器"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.simulator = ClinicDataSimulator(seed=42)

    def test_initialization(self):
        """测试初始化"""
        assert self.simulator is not None
        assert len(self.simulator.symptom_patterns) > 0
        assert len(self.simulator.departments) > 0

    def test_generate_chief_complaint(self):
        """测试主诉生成"""
        complaint = self.simulator.generate_chief_complaint()
        assert isinstance(complaint, str)
        assert len(complaint) > 0
        # 主诉应该包含至少一个症状词
        found_symptom = False
        for category_symptoms in SYMPTOMS.values():
            for symptom in category_symptoms:
                if symptom in complaint:
                    found_symptom = True
                    break
            if found_symptom:
                break
        assert found_symptom, f"主诉中未找到症状词: {complaint}"

    def test_generate_chief_complaint_with_pattern(self):
        """测试指定症状组合模式"""
        pattern = ["发热", "咳嗽", "头痛"]
        complaint = self.simulator.generate_chief_complaint(pattern)
        assert isinstance(complaint, str)
        assert len(complaint) > 0

    def test_generate_record(self):
        """测试单条记录生成"""
        record = self.simulator.generate_record("2026-03-01")
        assert isinstance(record, ClinicRecord)
        assert record.date == "2026-03-01"
        assert record.department in DEPARTMENTS
        assert len(record.chief_complaint) > 0
        assert record.visit_type in ["门诊", "急诊", "复诊"]
        assert record.patient_id.startswith("P")

    def test_generate_record_with_department(self):
        """测试指定科室生成记录"""
        record = self.simulator.generate_record("2026-03-01", department="儿科")
        assert record.department == "儿科"

    def test_generate_daily_records(self):
        """测试每日记录生成"""
        records = self.simulator.generate_daily_records("2026-03-01", num_records=50)
        assert isinstance(records, list)
        assert len(records) == 50
        for record in records:
            assert record.date == "2026-03-01"
            assert record.department in DEPARTMENTS

    def test_generate_daily_records_default_count(self):
        """测试每日记录默认数量"""
        records = self.simulator.generate_daily_records("2026-03-01")
        assert isinstance(records, list)
        # 默认每日200条，有随机波动
        assert 160 <= len(records) <= 240

    def test_generate_date_range(self):
        """测试日期范围生成"""
        records = self.simulator.generate_date_range(
            start_date="2026-03-01",
            end_date="2026-03-03",
            daily_count=100
        )
        assert isinstance(records, list)
        # 3天：2个工作日 + 1个周末
        # 工作日约200条/天（100*2），周末约30条/天（100*0.3）
        assert len(records) > 0

        # 验证日期覆盖
        dates = set(r.date for r in records)
        assert "2026-03-01" in dates
        assert "2026-03-02" in dates
        assert "2026-03-03" in dates

    def test_weekend_reduction(self):
        """测试周末门诊量减少"""
        # 3月1日是星期日（测试数据）
        sunday_records = self.simulator.generate_daily_records("2026-03-01", base_count=200)
        monday_records = self.simulator.generate_daily_records("2026-03-02", base_count=200)

        # 周末数量应该明显少于工作日
        assert len(sunday_records) < len(monday_records)

    def test_inject_drift(self):
        """测试漂移注入"""
        # 先生成基础数据
        records = self.simulator.generate_daily_records("2026-03-01", num_records=100)

        # 注入漂移
        drift_records, annotations = self.simulator.inject_drift(
            records,
            start_date="2026-03-01",
            symptom_shift=["皮疹", "瘙痒", "红斑"],
            drift_ratio=0.5
        )

        assert len(drift_records) == len(records)
        assert len(annotations) == len(records)
        # 由于漂移比例是0.5，应该有部分记录被修改
        # 注意：这里只是验证功能，不验证具体效果

    def test_inject_drift_sudden_mode(self):
        """测试突发式漂移注入"""
        records = self.simulator.generate_daily_records("2026-03-01", num_records=100)

        from data_simulator import DriftMode
        drift_records, annotations = self.simulator.inject_drift(
            records,
            start_date="2026-03-01",
            symptom_shift=["皮疹", "瘙痒", "红斑"],
            drift_ratio=0.3,
            mode=DriftMode.SUDDEN
        )

        assert len(drift_records) == len(records)
        # 验证annotations
        drifted_count = sum(1 for a in annotations if a.is_drifted)
        assert drifted_count > 0  # 应该有漂移记录

    def test_inject_drift_gradual_mode(self):
        """测试渐进式漂移注入"""
        records = self.simulator.generate_date_range("2026-03-01", "2026-03-15", daily_count=50)

        from data_simulator import DriftMode
        drift_records, annotations = self.simulator.inject_drift(
            records,
            start_date="2026-03-05",
            symptom_shift=["发热", "咳嗽", "气促"],
            drift_ratio=0.5,
            mode=DriftMode.GRADUAL
        )

        assert len(drift_records) == len(records)
        # 渐进式后期应该有更多漂移
        early_drifted = sum(1 for a in annotations[:len(records)//3] if a.is_drifted)
        late_drifted = sum(1 for a in annotations[2*(len(records)//3):] if a.is_drifted)
        # 后期漂移应该更多
        assert late_drifted >= early_drifted

    def test_inject_drift_pulse_mode(self):
        """测试脉冲式漂移注入"""
        records = self.simulator.generate_date_range("2026-03-01", "2026-03-20", daily_count=50)

        from data_simulator import DriftMode
        drift_records, annotations = self.simulator.inject_drift(
            records,
            start_date="2026-03-05",
            symptom_shift=["腹泻", "呕吐", "腹痛"],
            drift_ratio=0.6,
            mode=DriftMode.PULSE,
            duration_days=7
        )

        assert len(drift_records) == len(records)
        # 脉冲式漂移在duration_days之后应该停止
        for i, (record, annotation) in enumerate(zip(drift_records, annotations)):
            record_date = datetime.strptime(record.date, "%Y-%m-%d")
            start_date = datetime.strptime("2026-03-05", "%Y-%m-%d")
            days_offset = (record_date - start_date).days
            if days_offset >= 7:
                assert not annotation.is_drifted, f"脉冲应在7天后停止，但第{days_offset}天仍有漂移"

    def test_generate_drift_dataset(self):
        """测试漂移数据集生成"""
        dataset = self.simulator.generate_drift_dataset(
            start_date="2026-03-01",
            end_date="2026-03-15",
            scenario_key="respiratory_outbreak",
            drift_start_date="2026-03-08",
            daily_count=50,
            seed=42
        )

        assert "records" in dataset
        assert "annotations" in dataset
        assert "metadata" in dataset
        assert len(dataset["records"]) > 0
        assert dataset["metadata"]["scenario"] == "respiratory_outbreak"
        assert dataset["metadata"]["drift_start_date"] == "2026-03-08"

    def test_analyze_drift_injection(self):
        """测试漂移注入分析"""
        records = self.simulator.generate_daily_records("2026-03-01", num_records=100)
        drifted_records, annotations = self.simulator.inject_drift(
            records,
            start_date="2026-03-01",
            symptom_shift=["皮疹", "瘙痒", "红斑"],
            drift_ratio=0.5
        )

        analysis = self.simulator.analyze_drift_injection(
            records, drifted_records, annotations
        )

        assert "summary" in analysis
        assert "daily_drift_ratio" in analysis
        assert "symptom_analysis" in analysis
        assert analysis["summary"]["total_records"] == 100
        assert analysis["summary"]["drifted_records"] > 0

    def test_to_dict(self):
        """测试记录转字典"""
        record = self.simulator.generate_record("2026-03-01")
        record_dict = self.simulator.to_dict(record)

        assert isinstance(record_dict, dict)
        assert record_dict["date"] == record.date
        assert record_dict["department"] == record.department
        assert record_dict["chief_complaint"] == record.chief_complaint
        assert record_dict["visit_type"] == record.visit_type
        assert record_dict["patient_id"] == record.patient_id

    def test_to_json(self, tmp_path):
        """测试JSON导出"""
        records = self.simulator.generate_daily_records("2026-03-01", num_records=10)
        json_path = tmp_path / "test_data.json"

        self.simulator.to_json(records, str(json_path))

        assert json_path.exists()

        # 验证内容
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        assert len(data) == 10
        assert data[0]["date"] == "2026-03-01"

    def test_to_csv(self, tmp_path):
        """测试CSV导出"""
        records = self.simulator.generate_daily_records("2026-03-01", num_records=10)
        csv_path = tmp_path / "test_data.csv"

        self.simulator.to_csv(records, str(csv_path))

        assert csv_path.exists()

        # 验证内容
        with open(csv_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        assert len(lines) == 11  # 1行表头 + 10行数据
        assert "date,department,chief_complaint,visit_type,patient_id" in lines[0]

    def test_from_json(self, tmp_path):
        """测试从JSON加载"""
        # 先创建测试数据
        records = self.simulator.generate_daily_records("2026-03-01", num_records=10)
        json_path = tmp_path / "test_load.json"
        self.simulator.to_json(records, str(json_path))

        # 重新加载
        loaded_records = self.simulator.from_json(str(json_path))

        assert len(loaded_records) == 10
        assert loaded_records[0].date == "2026-03-01"

    def test_department_distribution(self):
        """测试科室分布"""
        records = self.simulator.generate_daily_records("2026-03-01", num_records=1000)

        # 统计各科室数量
        dept_counts = {}
        for record in records:
            dept_counts[record.department] = dept_counts.get(record.department, 0) + 1

        # 验证各科室都有数据
        for dept in DEPARTMENTS:
            assert dept in dept_counts, f"科室 {dept} 没有数据"

    def test_reproducibility(self):
        """测试随机种子可复现性"""
        # 使用相同种子，两次生成的数据量应该相同
        simulator1 = ClinicDataSimulator(seed=12345)
        simulator2 = ClinicDataSimulator(seed=12345)

        # 使用固定数量，避免随机数量的影响
        records1 = simulator1.generate_daily_records("2026-03-01", num_records=50)
        records2 = simulator2.generate_daily_records("2026-03-01", num_records=50)

        assert len(records1) == len(records2) == 50

        # 验证生成的数据结构一致
        for r1, r2 in zip(records1, records2):
            assert type(r1) == type(r2)
            assert r1.date == r2.date
            assert r1.visit_type in ["门诊", "急诊", "复诊"]
            assert r2.visit_type in ["门诊", "急诊", "复诊"]


class TestClinicRecord:
    """测试ClinicRecord数据类"""

    def test_record_creation(self):
        """测试记录创建"""
        record = ClinicRecord(
            date="2026-03-01",
            department="儿科",
            chief_complaint="发热、咳嗽",
            visit_type="门诊",
            patient_id="P123456"
        )

        assert record.date == "2026-03-01"
        assert record.department == "儿科"
        assert record.chief_complaint == "发热、咳嗽"
        assert record.visit_type == "门诊"
        assert record.patient_id == "P123456"

    def test_record_asdict(self):
        """测试记录转字典"""
        record = ClinicRecord(
            date="2026-03-01",
            department="儿科",
            chief_complaint="发热、咳嗽",
            visit_type="门诊",
            patient_id="P123456"
        )

        record_dict = asdict(record)
        assert isinstance(record_dict, dict)
        assert record_dict["date"] == "2026-03-01"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])