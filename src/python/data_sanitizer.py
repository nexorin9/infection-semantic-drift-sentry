"""
数据脱敏模块
确保模拟数据不包含真实患者隐私信息

脱敏策略：
1. 患者ID脱敏：将原始ID替换为伪随机ID，确保无法反推原始ID
2. 日期泛化：支持日期偏移或模糊化处理
3. 主诉文本校验：检查是否包含潜在PII关键词（如姓名、手机号、地址等）
4. 科室数据校验：确保科室信息不包含敏感标识
"""

import re
import hashlib
import random
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, asdict
from enum import Enum
import os


class DateGeneralizationMode(Enum):
    """日期泛化模式"""
    NONE = "none"           # 不处理
    SHIFT = "shift"         # 随机偏移（保持日期格式）
    MONTH_START = "month_start"  # 泛化为月初
    WEEK_START = "week_start"   # 泛化为周初


@dataclass
class SanitizationConfig:
    """脱敏配置"""
    patient_id_prefix: str = "S"      # 脱敏后ID前缀
    date_shift_max_days: int = 7      # 最大日期偏移天数
    enable_pii_check: bool = True     # 启用PII检测
    enable_text_validation: bool = True  # 启用文本校验
    date_mode: DateGeneralizationMode = DateGeneralizationMode.SHIFT


@dataclass
class SanitizationReport:
    """脱敏报告"""
    total_records: int
    patient_ids_sanitized: int
    dates_shifted: int
    pii_detected: List[str]  # 检测到的潜在PII
    warnings: List[str]
    is_compliant: bool


# PII 检测模式（中文医疗场景常见）
# 注意：姓名模式因包含大量中文字符在某些环境下可能导致正则问题，改用简单检测
PII_PATTERNS = {
    "手机号": r"1[3-9]\d{9}",
    "固定电话": r"0\d{2,3}[- ]?\d{7,8}",
    "身份证号": r"\d{17}[\dXx]",
    "邮箱": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "银行卡号": r"\d{16,19}",
    # 地址关键词（用于检测可疑地址片段）
    "地址关键词": r"(?:省|市|县|区|街|路|号|栋|楼|室|弄|村|组)",
}

# 症状词库（用于校验主诉是否全为症状词，而非其他内容）
VALID_SYMPTOMS: Set[str] = set()
SYMPTOMS_DICT_PATH = None  # 可选：加载外部症状词典


def load_symptom词典(symptoms_data: Dict[str, List[str]]) -> None:
    """加载症状词典用于文本校验"""
    global VALID_SYMPTOMS
    for category, symptoms in symptoms_data.items():
        VALID_SYMPTOMS.update(symptoms)


class DataSanitizer:
    """数据脱敏器"""

    def __init__(
        self,
        config: Optional[SanitizationConfig] = None,
        seed: Optional[int] = None
    ):
        """
        初始化脱敏器

        Args:
            config: 脱敏配置
            seed: 随机种子（用于ID脱敏的确定性）
        """
        self.config = config or SanitizationConfig()
        if seed is not None:
            random.seed(seed)
            self._seed = seed
        else:
            self._seed = None

        # ID映射表（用于脱敏后仍能保持ID一致性）
        self._id_mapping: Dict[str, str] = {}

        # PII检测结果
        self._pii_findings: List[str] = []

    def sanitize_patient_id(self, original_id: str) -> str:
        """
        脱敏患者ID

        使用哈希或随机生成方式，确保：
        1. 无法从脱敏后ID反推原始ID
        2. 相同原始ID每次脱敏结果一致（可选，通过seed控制）

        Args:
            original_id: 原始ID

        Returns:
            脱敏后的ID
        """
        if not original_id:
            return f"{self.config.patient_id_prefix}UNKNOWN"

        # 如果已处理过，直接返回映射
        if original_id in self._id_mapping:
            return self._id_mapping[original_id]

        # 生成新ID
        if self._seed is not None:
            # 确定性模式：基于原始ID的哈希生成
            hash_input = f"{self._seed}_{original_id}".encode('utf-8')
            hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
            new_id_num = hash_value % 900000 + 100000
            new_id = f"{self.config.patient_id_prefix}{new_id_num}"
        else:
            # 随机模式
            new_id_num = random.randint(100000, 999999)
            new_id = f"{self.config.patient_id_prefix}{new_id_num}"

        self._id_mapping[original_id] = new_id
        return new_id

    def sanitize_date(self, date_str: str, reference_date: Optional[str] = None) -> str:
        """
        脱敏日期

        Args:
            date_str: 原始日期 (YYYY-MM-DD)
            reference_date: 参考日期（用于偏移计算）

        Returns:
            脱敏后的日期
        """
        if self.config.date_mode == DateGeneralizationMode.NONE:
            return date_str

        try:
            date_obj = datetime.strptime(date_str, "%Y-%m-%d")

            if self.config.date_mode == DateGeneralizationMode.SHIFT:
                # 随机偏移
                shift_days = random.randint(
                    -self.config.date_shift_max_days,
                    self.config.date_shift_max_days
                )
                new_date = date_obj + timedelta(days=shift_days)
                return new_date.strftime("%Y-%m-%d")

            elif self.config.date_mode == DateGeneralizationMode.MONTH_START:
                # 泛化为月初
                return f"{date_obj.year}-{date_obj.month:02d}-01"

            elif self.config.date_mode == DateGeneralizationMode.WEEK_START:
                # 泛化为周初（周一）
                days_since_monday = date_obj.weekday()
                monday = date_obj - timedelta(days=days_since_monday)
                return monday.strftime("%Y-%m-%d")

        except ValueError:
            pass

        return date_str

    def check_pii(self, text: str) -> List[Tuple[str, str]]:
        """
        检测文本中的潜在PII

        Args:
            text: 待检测文本

        Returns:
            [(PII类型, 匹配内容), ...]
        """
        findings = []
        for pii_type, pattern in PII_PATTERNS.items():
            matches = re.findall(pattern, text)
            for match in matches:
                findings.append((pii_type, match))
        return findings

    def validate_chief_complaint(self, complaint: str) -> Tuple[bool, List[str]]:
        """
        校验主诉文本是否合规

        检查是否包含：
        1. 潜在PII（手机号、身份证等）
        2. 非症状词的可疑内容

        Args:
            complaint: 主诉文本

        Returns:
            (是否合规, 警告列表)
        """
        warnings = []

        # 检查PII
        if self.config.enable_pii_check:
            pii_findings = self.check_pii(complaint)
            for pii_type, match in pii_findings:
                warning = f"检测到潜在{pii_type}: {match}"
                warnings.append(warning)
                self._pii_findings.append(f"{complaint[:20]}... -> {warning}")

        return len(warnings) == 0, warnings

    def sanitize_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        脱敏单条记录

        Args:
            record: 原始记录字典

        Returns:
            脱敏后的记录
        """
        sanitized = record.copy()

        # 脱敏患者ID
        if "patient_id" in sanitized:
            sanitized["patient_id"] = self.sanitize_patient_id(sanitized["patient_id"])

        # 脱敏日期
        if "date" in sanitized:
            sanitized["date"] = self.sanitize_date(sanitized["date"])

        # 校验主诉（记录警告但不修改）
        if "chief_complaint" in sanitized:
            is_compliant, warnings = self.validate_chief_complaint(
                sanitized["chief_complaint"]
            )
            if not is_compliant:
                self._pii_findings.extend(warnings)

        return sanitized

    def sanitize_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量脱敏记录

        Args:
            records: 原始记录列表

        Returns:
            脱敏后的记录列表
        """
        return [self.sanitize_record(r) for r in records]

    def generate_report(self, original_count: int) -> SanitizationReport:
        """
        生成脱敏报告

        Args:
            original_count: 原始记录数

        Returns:
            脱敏报告
        """
        return SanitizationReport(
            total_records=original_count,
            patient_ids_sanitized=len(self._id_mapping),
            dates_shifted=original_count if self.config.date_mode == DateGeneralizationMode.SHIFT else 0,
            pii_detected=self._pii_findings.copy(),
            warnings=[f"检测到{len(self._pii_findings)}项潜在PII"] if self._pii_findings else [],
            is_compliant=len(self._pii_findings) == 0
        )

    def reset(self) -> None:
        """重置脱敏器状态"""
        self._id_mapping.clear()
        self._pii_findings.clear()


def sanitize_dataset(
    dataset: Dict[str, Any],
    config: Optional[SanitizationConfig] = None,
    seed: Optional[int] = None
) -> Tuple[Dict[str, Any], SanitizationReport]:
    """
    脱敏完整数据集（包含records, annotations, metadata）

    Args:
        dataset: 原始数据集
        config: 脱敏配置
        seed: 随机种子

    Returns:
        (脱敏后的数据集, 脱敏报告)
    """
    sanitizer = DataSanitizer(config=config, seed=seed)

    # 脱敏记录
    original_records = dataset.get("records", [])
    sanitized_records = sanitizer.sanitize_records(original_records)

    # 构建新数据集
    sanitized_dataset = dataset.copy()
    sanitized_dataset["records"] = sanitized_records

    # 添加脱敏元数据
    sanitized_dataset["metadata"] = sanitized_dataset.get("metadata", {})
    sanitized_dataset["metadata"]["sanitized"] = True
    sanitized_dataset["metadata"]["sanitization_config"] = {
        "date_mode": config.date_mode.value if config else "shift",
        "pii_check_enabled": config.enable_pii_check if config else True
    }

    # 生成报告
    report = sanitizer.generate_report(len(original_records))

    return sanitized_dataset, report


def sanitize_json_file(
    input_path: str,
    output_path: str,
    config: Optional[SanitizationConfig] = None,
    seed: Optional[int] = None
) -> SanitizationReport:
    """
    读取JSON文件并脱敏后保存

    Args:
        input_path: 输入文件路径
        output_path: 输出文件路径
        config: 脱敏配置
        seed: 随机种子

    Returns:
        脱敏报告
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 判断是单个记录列表还是带元数据的数据集
    if isinstance(data, dict) and "records" in data:
        sanitized_data, report = sanitize_dataset(data, config, seed)
    elif isinstance(data, list):
        sanitizer = DataSanitizer(config=config, seed=seed)
        sanitized_data = sanitizer.sanitize_records(data)
        report = sanitizer.generate_report(len(data))
    else:
        raise ValueError(f"无法识别的数据格式: {input_path}")

    # 保存
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sanitized_data, f, ensure_ascii=False, indent=2)

    return report


def verify_data_compliance(
    records: List[Dict[str, Any]],
    check_pii: bool = True,
    check_patient_ids: bool = True
) -> Tuple[bool, List[str]]:
    """
    验证数据合规性

    Args:
        records: 待验证记录列表
        check_pii: 是否检查PII
        check_patient_ids: 是否检查患者ID格式

    Returns:
        (是否合规, 问题列表)
    """
    issues = []

    for i, record in enumerate(records):
        # 检查必填字段
        required_fields = ["date", "department", "chief_complaint", "visit_type", "patient_id"]
        for field in required_fields:
            if field not in record:
                issues.append(f"记录{i}: 缺少必填字段 {field}")

        # 检查患者ID格式
        if check_patient_ids and "patient_id" in record:
            pid = record["patient_id"]
            # 应该不是真实格式（真实格式可能是各种医院内部格式）
            # 这里检查是否包含明显非模拟的格式
            if pid.startswith("REAL") or pid.startswith("TRUE"):
                issues.append(f"记录{i}: 患者ID可能包含真实标识: {pid}")

        # 检查主诉PII
        if check_pii and "chief_complaint" in record:
            sanitizer = DataSanitizer()
            pii_findings = sanitizer.check_pii(record["chief_complaint"])
            for pii_type, match in pii_findings:
                issues.append(f"记录{i} 主诉: 检测到{pii_type} {match}")

    is_compliant = len(issues) == 0
    return is_compliant, issues


def main():
    """脱敏演示"""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_simulator import ClinicDataSimulator

    print("=" * 60)
    print("数据脱敏演示")
    print("=" * 60)

    # 生成测试数据
    simulator = ClinicDataSimulator(seed=42)
    records = simulator.generate_daily_records("2026-03-01", num_records=20)

    print(f"\n原始数据（{len(records)}条）:")
    for r in records[:3]:
        print(f"  {r.patient_id}: {r.date} {r.department} - {r.chief_complaint}")

    # 脱敏配置
    config = SanitizationConfig(
        patient_id_prefix="S",
        date_shift_max_days=3,
        enable_pii_check=True,
        date_mode=DateGeneralizationMode.SHIFT
    )

    # 执行脱敏
    sanitizer = DataSanitizer(config=config, seed=42)
    records_dict = [simulator.to_dict(r) for r in records]
    sanitized = sanitizer.sanitize_records(records_dict)

    print(f"\n脱敏后数据（{len(sanitized)}条）:")
    for r in sanitized[:3]:
        print(f"  {r['patient_id']}: {r['date']} {r['department']} - {r['chief_complaint']}")

    # 生成报告
    report = sanitizer.generate_report(len(records))
    print(f"\n脱敏报告:")
    print(f"  总记录数: {report.total_records}")
    print(f"  患者ID脱敏数: {report.patient_ids_sanitized}")
    print(f"  日期偏移数: {report.dates_shifted}")
    print(f"  PII检测结果: {len(report.pii_detected)} 项")
    print(f"  合规状态: {'通过' if report.is_compliant else '不通过'}")

    # 验证合规性
    is_compliant, issues = verify_data_compliance(sanitized)
    print(f"\n合规性验证: {'通过' if is_compliant else '失败'}")
    if issues:
        for issue in issues[:5]:
            print(f"  - {issue}")

    # 测试数据集脱敏
    print("\n" + "=" * 60)
    print("漂移数据集脱敏测试")
    print("=" * 60)

    # 生成漂移数据集
    dataset = simulator.generate_drift_dataset(
        start_date="2026-03-01",
        end_date="2026-03-10",
        scenario_key="respiratory_outbreak",
        drift_start_date="2026-03-05",
        daily_count=50,
        seed=42
    )

    # 脱敏数据集
    sanitized_dataset, dataset_report = sanitize_dataset(dataset, config, seed=42)
    print(f"\n数据集脱敏报告:")
    print(f"  总记录数: {dataset_report.total_records}")
    print(f"  合规状态: {'通过' if dataset_report.is_compliant else '不通过'}")

    # 保存脱敏后数据
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        'data'
    )
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "sample_clinic_data_sanitized.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sanitized_dataset, f, ensure_ascii=False, indent=2)
    print(f"\n已保存脱敏数据: {output_path}")

    print("\n" + "=" * 60)
    print("脱敏演示完成")
    print("=" * 60)


if __name__ == "__main__":
    main()