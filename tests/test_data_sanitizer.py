"""
数据脱敏模块测试
"""

import pytest
import json
import os
import sys
from datetime import datetime

# 添加父目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from data_sanitizer import (
    DataSanitizer,
    SanitizationConfig,
    SanitizationReport,
    DateGeneralizationMode,
    sanitize_dataset,
    sanitize_json_file,
    verify_data_compliance,
    PII_PATTERNS
)
from data_simulator import ClinicDataSimulator


class TestDataSanitizer:
    """测试数据脱敏器"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.config = SanitizationConfig(
            patient_id_prefix="S",
            date_shift_max_days=7,
            enable_pii_check=True,
            date_mode=DateGeneralizationMode.SHIFT
        )
        self.sanitizer = DataSanitizer(config=self.config, seed=42)

    def test_initialization(self):
        """测试初始化"""
        assert self.sanitizer is not None
        assert self.sanitizer.config.patient_id_prefix == "S"

    def test_sanitize_patient_id_random(self):
        """测试患者ID脱敏（随机模式）"""
        sanitizer = DataSanitizer(config=self.config, seed=None)
        original_id = "P123456"
        sanitized = sanitizer.sanitize_patient_id(original_id)

        # 验证格式
        assert sanitized.startswith("S")
        assert sanitized[1:].isdigit()
        assert len(sanitized) == 7

        # 验证不同ID产生不同结果
        sanitized2 = sanitizer.sanitize_patient_id("P654321")
        assert sanitized != sanitized2

    def test_sanitize_patient_id_deterministic(self):
        """测试患者ID脱敏（确定性模式）"""
        sanitizer = DataSanitizer(config=self.config, seed=12345)

        # 相同ID应该产生相同结果
        result1 = sanitizer.sanitize_patient_id("P123456")
        result2 = sanitizer.sanitize_patient_id("P123456")
        assert result1 == result2

        # 不同ID应该产生不同结果
        result3 = sanitizer.sanitize_patient_id("P654321")
        assert result1 != result3

    def test_sanitize_patient_id_consistency(self):
        """测试同一记录多次脱敏ID一致性"""
        sanitizer = DataSanitizer(config=self.config, seed=42)

        id1 = sanitizer.sanitize_patient_id("P111111")
        id2 = sanitizer.sanitize_patient_id("P111111")
        assert id1 == id2

    def test_sanitize_date_shift(self):
        """测试日期偏移"""
        config = SanitizationConfig(date_mode=DateGeneralizationMode.SHIFT, date_shift_max_days=3)
        sanitizer = DataSanitizer(config=config, seed=42)

        original_date = "2026-03-15"
        sanitized = sanitizer.sanitize_date(original_date)

        # 验证仍是有效日期
        sanitized_obj = datetime.strptime(sanitized, "%Y-%m-%d")
        original_obj = datetime.strptime(original_date, "%Y-%m-%d")

        # 偏移不超过配置天数
        diff = abs((sanitized_obj - original_obj).days)
        assert diff <= 3

    def test_sanitize_date_month_start(self):
        """测试日期泛化为月初"""
        config = SanitizationConfig(date_mode=DateGeneralizationMode.MONTH_START)
        sanitizer = DataSanitizer(config=config)

        dates = ["2026-03-15", "2026-03-28", "2026-03-01"]
        for original_date in dates:
            sanitized = sanitizer.sanitize_date(original_date)
            assert sanitized == "2026-03-01"

    def test_sanitize_date_week_start(self):
        """测试日期泛化为周初"""
        config = SanitizationConfig(date_mode=DateGeneralizationMode.WEEK_START)
        sanitizer = DataSanitizer(config=config)

        # 2026-03-15 是星期日，周初应该是 2026-03-09（周一）
        original_date = "2026-03-15"
        sanitized = sanitizer.sanitize_date(original_date)
        assert sanitized == "2026-03-09"

        # 2026-03-16 是星期一
        original_date = "2026-03-16"
        sanitized = sanitizer.sanitize_date(original_date)
        assert sanitized == "2026-03-16"

    def test_sanitize_date_none(self):
        """测试日期不处理"""
        config = SanitizationConfig(date_mode=DateGeneralizationMode.NONE)
        sanitizer = DataSanitizer(config=config)

        original_date = "2026-03-15"
        sanitized = sanitizer.sanitize_date(original_date)
        assert sanitized == original_date

    def test_check_pii_phone(self):
        """测试手机号检测"""
        sanitizer = DataSanitizer()

        # 有效手机号
        findings = sanitizer.check_pii("联系电话：13812345678")
        assert len(findings) > 0
        assert any(f[0] == "手机号" for f in findings)

        # 无手机号
        findings = sanitizer.check_pii("患者主诉：发热咳嗽")
        assert not any(f[0] == "手机号" for f in findings)

    def test_check_pii_id_card(self):
        """测试身份证号检测"""
        sanitizer = DataSanitizer()

        findings = sanitizer.check_pii("身份证号：110101199001011234")
        assert len(findings) > 0
        assert any(f[0] == "身份证号" for f in findings)

    def test_check_pii_email(self):
        """测试邮箱检测"""
        sanitizer = DataSanitizer()

        findings = sanitizer.check_pii("邮箱：test@example.com")
        assert len(findings) > 0
        assert any(f[0] == "邮箱" for f in findings)

    def test_validate_chief_complaint_clean(self):
        """测试合规主诉校验"""
        sanitizer = DataSanitizer(config=self.config)

        # 正常症状主诉
        is_compliant, warnings = sanitizer.validate_chief_complaint("发热、咳嗽、咽痛3天")
        assert is_compliant
        assert len(warnings) == 0

    def test_validate_chief_complaint_with_pii(self):
        """测试含PII主诉校验"""
        config = SanitizationConfig(enable_pii_check=True)
        sanitizer = DataSanitizer(config=config)

        # 含手机号的主诉
        is_compliant, warnings = sanitizer.validate_chief_complaint(
            "发热13812345678，咳嗽"
        )
        assert not is_compliant
        assert len(warnings) > 0

    def test_sanitize_record(self):
        """测试单条记录脱敏"""
        record = {
            "date": "2026-03-15",
            "department": "内科",
            "chief_complaint": "发热、咳嗽3天",
            "visit_type": "门诊",
            "patient_id": "P123456"
        }

        sanitized = self.sanitizer.sanitize_record(record)

        # ID应该被替换
        assert sanitized["patient_id"] != "P123456"
        assert sanitized["patient_id"].startswith("S")

        # 日期应该被偏移
        assert sanitized["date"] != "2026-03-15" or self.config.date_mode == DateGeneralizationMode.NONE

        # 其他字段保持不变
        assert sanitized["department"] == "内科"
        assert sanitized["chief_complaint"] == "发热、咳嗽3天"
        assert sanitized["visit_type"] == "门诊"

    def test_sanitize_records_batch(self):
        """测试批量记录脱敏"""
        records = [
            {"date": "2026-03-01", "patient_id": "P111111", "chief_complaint": "发热"},
            {"date": "2026-03-02", "patient_id": "P222222", "chief_complaint": "咳嗽"},
        ]

        sanitized = self.sanitizer.sanitize_records(records)

        assert len(sanitized) == 2
        # 同一ID应该被映射到同一新ID
        id1 = sanitized[0]["patient_id"]
        id2 = sanitized[1]["patient_id"]
        assert id1 != id2  # 不同的原始ID

    def test_generate_report(self):
        """测试报告生成"""
        records = [
            {"date": "2026-03-01", "patient_id": "P111111", "chief_complaint": "发热"},
        ]
        self.sanitizer.sanitize_records(records)
        report = self.sanitizer.generate_report(len(records))

        assert isinstance(report, SanitizationReport)
        assert report.total_records == len(records)
        assert report.patient_ids_sanitized == 1

    def test_reset(self):
        """测试重置"""
        record = {"patient_id": "P123456"}
        self.sanitizer.sanitize_record(record)
        assert len(self.sanitizer._id_mapping) == 1

        self.sanitizer.reset()
        assert len(self.sanitizer._id_mapping) == 0


class TestSanitizeDataset:
    """测试数据集脱敏"""

    def setup_method(self):
        """每个测试方法前设置"""
        self.simulator = ClinicDataSimulator(seed=42)
        self.config = SanitizationConfig(
            patient_id_prefix="S",
            date_shift_max_days=3,
            date_mode=DateGeneralizationMode.SHIFT
        )

    def test_sanitize_dataset_with_records(self):
        """测试带records的数据集脱敏"""
        # 生成数据集
        dataset = self.simulator.generate_drift_dataset(
            start_date="2026-03-01",
            end_date="2026-03-05",
            scenario_key="respiratory_outbreak",
            drift_start_date="2026-03-03",
            daily_count=20,
            seed=42
        )

        sanitized_dataset, report = sanitize_dataset(dataset, self.config, seed=42)

        # 验证记录数不变
        assert len(sanitized_dataset["records"]) == len(dataset["records"])

        # 验证ID已脱敏
        for record in sanitized_dataset["records"]:
            assert record["patient_id"].startswith("S")

        # 验证元数据
        assert sanitized_dataset["metadata"]["sanitized"] is True

    def test_sanitize_dataset_preserves_annotations(self):
        """测试数据集脱敏保留annotations"""
        dataset = self.simulator.generate_drift_dataset(
            start_date="2026-03-01",
            end_date="2026-03-05",
            scenario_key="respiratory_outbreak",
            daily_count=10,
            seed=42
        )

        sanitized_dataset, report = sanitize_dataset(dataset, self.config, seed=42)

        # annotations应该保留
        assert "annotations" in sanitized_dataset
        assert len(sanitized_dataset["annotations"]) == len(dataset["annotations"])

        # metadata应该保留
        assert "metadata" in sanitized_dataset
        assert "scenario" in sanitized_dataset["metadata"]


class TestVerifyCompliance:
    """测试合规性验证"""

    def test_verify_clean_records(self):
        """测试验证合规记录"""
        records = [
            {
                "date": "2026-03-01",
                "department": "内科",
                "chief_complaint": "发热、咳嗽3天",
                "visit_type": "门诊",
                "patient_id": "P123456"
            }
        ]

        is_compliant, issues = verify_data_compliance(records)
        assert is_compliant
        assert len(issues) == 0

    def test_verify_records_with_pii(self):
        """测试验证含PII记录"""
        records = [
            {
                "date": "2026-03-01",
                "department": "内科",
                "chief_complaint": "发热，联系电话13812345678",
                "visit_type": "门诊",
                "patient_id": "P123456"
            }
        ]

        is_compliant, issues = verify_data_compliance(records, check_pii=True)
        assert not is_compliant
        assert len(issues) > 0

    def test_verify_missing_fields(self):
        """测试验证缺失字段"""
        records = [
            {
                "date": "2026-03-01",
                "chief_complaint": "发热"
                # 缺少 patient_id
            }
        ]

        is_compliant, issues = verify_data_compliance(records)
        assert not is_compliant
        assert any("patient_id" in issue for issue in issues)

    def test_verify_patient_id_real_marker(self):
        """测试检测真实ID标记"""
        records = [
            {
                "date": "2026-03-01",
                "department": "内科",
                "chief_complaint": "发热",
                "visit_type": "门诊",
                "patient_id": "REAL_123456"
            }
        ]

        is_compliant, issues = verify_data_compliance(records, check_patient_ids=True)
        assert not is_compliant


class TestIntegration:
    """集成测试"""

    def test_end_to_end_sanitization(self):
        """端到端脱敏测试"""
        # 生成数据
        simulator = ClinicDataSimulator(seed=42)
        records = simulator.generate_daily_records("2026-03-01", num_records=50)

        # 脱敏
        config = SanitizationConfig(
            patient_id_prefix="SAN",
            date_shift_max_days=5,
            date_mode=DateGeneralizationMode.SHIFT
        )
        sanitizer = DataSanitizer(config=config, seed=42)
        records_dict = [simulator.to_dict(r) for r in records]
        sanitized = sanitizer.sanitize_records(records_dict)

        # 验证合规性
        is_compliant, issues = verify_data_compliance(sanitized)
        assert is_compliant, f"合规性验证失败: {issues}"

        # 验证ID格式
        for record in sanitized:
            assert record["patient_id"].startswith("SAN")

    def test_pii_detection_coverage(self):
        """测试PII检测覆盖"""
        sanitizer = DataSanitizer()

        test_cases = [
            ("手机号检测", "联系13912345678", "手机号"),
            ("身份证检测", "证件号110101199001011234", "身份证号"),
            ("邮箱检测", "邮箱test@hospital.com", "邮箱"),
            ("固定电话检测", "电话010-12345678", "固定电话"),
        ]

        for name, text, expected_pii_type in test_cases:
            findings = sanitizer.check_pii(text)
            found_types = [f[0] for f in findings]
            assert expected_pii_type in found_types, f"{name}失败"


class TestDateGeneralizationModes:
    """日期泛化模式测试"""

    def test_all_modes(self):
        """测试所有日期泛化模式"""
        test_date = "2026-03-15"

        modes = [
            (DateGeneralizationMode.NONE, test_date),
            (DateGeneralizationMode.SHIFT, None),  # 随机偏移
            (DateGeneralizationMode.MONTH_START, "2026-03-01"),
            (DateGeneralizationMode.WEEK_START, "2026-03-09"),
        ]

        for mode, expected in modes:
            config = SanitizationConfig(date_mode=mode)
            sanitizer = DataSanitizer(config=config, seed=42)
            result = sanitizer.sanitize_date(test_date)

            if expected:
                assert result == expected, f"模式{mode}失败: 期望{expected}, 得到{result}"

            if mode == DateGeneralizationMode.SHIFT:
                # 验证是有效日期
                datetime.strptime(result, "%Y-%m-%d")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])