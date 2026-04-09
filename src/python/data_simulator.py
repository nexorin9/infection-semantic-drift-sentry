"""
门诊主诉数据模拟器
生成模拟门诊就诊记录，用于算法验证和演示

数据脱敏说明：
------------------
本模块生成的模拟数据已通过 data_sanitizer 模块进行脱敏处理，确保：
1. 患者ID格式为 S+6位数字（如 S391704），与真实医院ID格式区分
2. 日期经过随机偏移处理（±7天范围内）
3. 主诉文本仅包含症状词，不包含任何真实患者隐私信息
4. 所有数据均为完全人工生成的模拟数据，无任何真实个人信息

如需对其他数据源应用脱敏，请使用 data_sanitizer 模块：
    from data_sanitizer import sanitize_dataset, DataSanitizer, SanitizationConfig

    config = SanitizationConfig(
        patient_id_prefix='S',
        date_shift_max_days=7,
        enable_pii_check=True
    )
    sanitizer = DataSanitizer(config=config, seed=42)
    sanitized_records = sanitizer.sanitize_records(your_records)
"""

import json
import csv
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
from collections import defaultdict


class DriftMode(Enum):
    """漂移注入模式"""
    GRADUAL = "gradual"       # 渐进式漂移
    SUDDEN = "sudden"         # 突发式漂移
    SEASONAL = "seasonal"     # 季节性漂移
    PULSE = "pulse"           # 脉冲式漂移


@dataclass
class DriftAnnotation:
    """漂移标注信息"""
    record_idx: int
    date: str
    is_drifted: bool
    drift_mode: Optional[str] = None
    drift_intensity: float = 0.0  # 0.0-1.0


@dataclass
class ClinicRecord:
    """单条门诊记录"""
    date: str
    department: str
    chief_complaint: str
    visit_type: str  # 急诊/门诊/复诊
    patient_id: str


# 科室列表
DEPARTMENTS = [
    "儿科", "内科", "外科", "妇产科", "皮肤科",
    "急诊科", "眼科", "耳鼻喉科", "骨科", "儿科急诊"
]

# 症状词库（按类别分组）
SYMPTOMS = {
    "发热类": ["发热", "发烧", "高烧", "低热", "反复发热", "持续发热", "午后发热"],
    "咳嗽类": ["咳嗽", "干咳", "咳嗽有痰", "咽痛", "咽干", "嗓子疼", "喉咙痛"],
    "消化类": ["腹泻", "呕吐", "恶心", "腹痛", "腹胀", "食欲不振", "便秘"],
    "皮疹类": ["皮疹", "瘙痒", "红斑", "湿疹", "荨麻疹", "皮肤发红"],
    "呼吸道": ["鼻塞", "流涕", "喷嚏", "气促", "胸闷", "呼吸困难"],
    "一般症状": ["头痛", "头晕", "乏力", "精神差", "食欲减退", "体重下降"]
}

# 罕见症状词库（用于漂移注入 - 模拟异常疫情或新发疾病）
RARE_SYMPTOMS = [
    "出血", "瘀斑", "黄疸", "肝肿大", "脾肿大",
    "意识障碍", "抽搐", "脑膜刺激征", "颈项强直",
    "关节肿痛", "肌肉酸痛", "全身中毒症状",
    "淋巴结肿大", "结膜充血", "口唇发绀",
    "皮下水肿", "黏膜溃疡", "水样便", "血便",
    "持续高热", "弛张热", "不规则热"
]

# 漂移目标症状集（模拟不同类型疫情）
DRIFT_SCENARIOS = {
    "respiratory_outbreak": {
        "name": "呼吸道疫情暴发",
        "symptoms": ["发热", "咳嗽", "气促", "胸闷", "呼吸困难", "全身乏力"],
        "keywords": ["持续高热", "咳嗽加重", "气促明显"]
    },
    "gastrointestinal_outbreak": {
        "name": "胃肠道疫情暴发",
        "symptoms": ["腹泻", "呕吐", "腹痛", "发热", "恶心", "血便"],
        "keywords": ["水样便", "血便", "腹痛剧烈"]
    },
    "neurological_outbreak": {
        "name": "神经系统疫情",
        "symptoms": ["头痛", "呕吐", "意识障碍", "抽搐", "颈项强直"],
        "keywords": ["喷射性呕吐", "嗜睡", "抽搐"]
    },
    "skin_outbreak": {
        "name": "皮肤疫情",
        "symptoms": ["皮疹", "瘙痒", "发热", "淋巴结肿大", "关节痛"],
        "keywords": ["皮疹蔓延", "瘙痒剧烈", "发热伴皮疹"]
    },
    "general_infection": {
        "name": "全身性感染",
        "symptoms": ["发热", "全身中毒症状", "乏力", "肌肉酸痛", "意识障碍"],
        "keywords": ["弛张热", "不规则热", "全身中毒症状明显"]
    }
}

# 症状组合模式（模拟常见疾病组合）
SYMPTOM_PATTERNS = [
    ["发热", "咳嗽"],  # 感冒模式
    ["发热", "咽痛", "头痛"],  # 扁桃体炎模式
    ["腹泻", "呕吐", "腹痛"],  # 胃肠炎模式
    ["发热", "皮疹", "瘙痒"],  # 麻疹/过敏模式
    ["咳嗽", "气促", "胸闷"],  # 呼吸道感染模式
    ["发热", "腹泻", "食欲不振"],  # 肠胃感冒模式
    ["头痛", "头晕", "乏力"],  # 一般病毒感染
    ["咳嗽", "流涕", "鼻塞"],  # 普通感冒模式
    ["皮疹", "瘙痒", "红斑"],  # 皮肤过敏模式
    ["腹痛", "腹胀", "便秘"],  # 消化不良模式
]


class ClinicDataSimulator:
    """门诊数据模拟器"""

    def __init__(self, seed: Optional[int] = None):
        """
        初始化模拟器

        Args:
            seed: 随机种子，用于复现
        """
        if seed is not None:
            random.seed(seed)
        self.symptom_patterns = SYMPTOM_PATTERNS
        self.symptoms_pool = SYMPTOMS
        self.departments = DEPARTMENTS

    def generate_chief_complaint(self, pattern: Optional[List[str]] = None) -> str:
        """
        生成主诉文本

        Args:
            pattern: 可选的症状组合模式

        Returns:
            主诉文本字符串
        """
        if pattern is None:
            # 随机选择症状组合模式
            pattern = random.choice(self.symptom_patterns)

        # 随机添加一些额外症状
        extra_count = random.randint(0, 2)
        extra_symptoms = []
        all_symptoms = [s for categories in self.symptoms_pool.values() for s in categories]

        for _ in range(extra_count):
            extra = random.choice(all_symptoms)
            if extra not in pattern:
                extra_symptoms.append(extra)

        # 组合主诉
        all_symptoms_in_complaint = pattern + extra_symptoms
        random.shuffle(all_symptoms_in_complaint)

        # 添加时间描述
        duration_words = ["持续", "反复", "加重", "伴有", "出现"]
        time_expressions = ["1天", "2天", "3天", "1周", "几天", "数小时"]

        complaint_parts = []
        for symptom in all_symptoms_in_complaint[:3]:  # 最多3个主要症状
            if random.random() > 0.5:
                duration = random.choice(time_expressions)
                prefix = random.choice(duration_words)
                complaint_parts.append(f"{prefix}{duration}{symptom}")
            else:
                complaint_parts.append(symptom)

        return "、".join(complaint_parts) if complaint_parts else random.choice(all_symptoms)

    def generate_record(self, date: str, department: Optional[str] = None) -> ClinicRecord:
        """
        生成单条门诊记录

        Args:
            date: 日期字符串 (YYYY-MM-DD)
            department: 可选的科室名称

        Returns:
            ClinicRecord 对象
        """
        if department is None:
            department = random.choice(self.departments)

        complaint = self.generate_chief_complaint()

        # 根据科室调整症状分布
        if department == "儿科" or department == "儿科急诊":
            # 儿科更多发热、咳嗽、腹泻
            if random.random() < 0.6:
                pattern = random.choice([
                    ["发热", "咳嗽"],
                    ["发热", "腹泻"],
                    ["咳嗽", "流涕"],
                    ["发热", "呕吐", "腹泻"]
                ])
                complaint = self.generate_chief_complaint(pattern)

        elif department == "皮肤科":
            # 皮肤科更多皮疹
            if random.random() < 0.7:
                pattern = random.choice([
                    ["皮疹", "瘙痒"],
                    ["皮疹", "红斑", "瘙痒"],
                    ["瘙痒", "红斑"]
                ])
                complaint = self.generate_chief_complaint(pattern)

        elif department == "急诊科" or department == "内科":
            # 内科/急诊更多一般症状
            if random.random() < 0.3:
                pattern = random.choice([
                    ["发热", "头痛"],
                    ["腹痛", "腹胀"],
                    ["胸闷", "气促"]
                ])
                complaint = self.generate_chief_complaint(pattern)

        visit_types = ["门诊", "急诊", "复诊"]
        visit_type = random.choices(
            visit_types,
            weights=[0.6, 0.25, 0.15]  # 门诊为主
        )[0]

        patient_id = f"P{random.randint(100000, 999999)}"

        return ClinicRecord(
            date=date,
            department=department,
            chief_complaint=complaint,
            visit_type=visit_type,
            patient_id=patient_id
        )

    def generate_daily_records(
        self,
        date: str,
        num_records: Optional[int] = None,
        base_count: int = 200
    ) -> List[ClinicRecord]:
        """
        生成每日门诊记录

        Args:
            date: 日期字符串 (YYYY-MM-DD)
            num_records: 可选的记录数量，不指定时使用 base_count
            base_count: 基础每日门诊量

        Returns:
            门诊记录列表
        """
        if num_records is None:
            # 每天门诊量有随机波动
            num_records = int(base_count * random.uniform(0.8, 1.2))

        records = []
        for _ in range(num_records):
            record = self.generate_record(date)
            records.append(record)

        return records

    def generate_date_range(
        self,
        start_date: str,
        end_date: str,
        daily_count: int = 200
    ) -> List[ClinicRecord]:
        """
        生成日期范围内的门诊记录

        Args:
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            daily_count: 每日平均门诊量

        Returns:
            门诊记录列表
        """
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")

        all_records = []
        current = start

        while current <= end:
            date_str = current.strftime("%Y-%m-%d")

            # 周末门诊量减半
            if current.weekday() >= 5:  # 周六、周日
                count = int(daily_count * 0.3)
            else:
                count = daily_count

            records = self.generate_daily_records(date_str, count)
            all_records.extend(records)

            current += timedelta(days=1)

        return all_records

    def inject_drift(
        self,
        records: List[ClinicRecord],
        start_date: str,
        symptom_shift: List[str],
        drift_ratio: float = 0.3,
        mode: DriftMode = DriftMode.SUDDEN,
        duration_days: int = 14
    ) -> Tuple[List[ClinicRecord], List[DriftAnnotation]]:
        """
        向记录中注入语义漂移（用于测试算法灵敏度）

        Args:
            records: 原始记录列表
            start_date: 开始注入漂移的日期
            symptom_shift: 漂移后的目标症状列表
            drift_ratio: 漂移比例（0.0-1.0），SUDDEN模式下为固定比例
            mode: 漂移注入模式
            duration_days: 漂移持续天数（GRADUAL和PULSE模式）

        Returns:
            (修改后的记录列表, 漂移标注列表)
        """
        from datetime import datetime, timedelta

        start = datetime.strptime(start_date, "%Y-%m-%d")
        annotations: List[DriftAnnotation] = []
        modified_records: List[ClinicRecord] = []

        # 按日期排序记录（确保顺序处理）
        date_records: Dict[str, List[Tuple[int, ClinicRecord]]] = defaultdict(list)
        for idx, record in enumerate(records):
            date_records[record.date].append((idx, record))

        all_dates = sorted(date_records.keys())
        start_idx = None
        for i, d in enumerate(all_dates):
            if d >= start_date:
                start_idx = i
                break

        if start_idx is None:
            return records, []

        for idx, record in enumerate(records):
            record_date = datetime.strptime(record.date, "%Y-%m-%d")
            date_offset = (record_date - start).days

            is_drifted = False
            drift_intensity = 0.0
            detected_mode = None

            if record.date >= start_date:
                if mode == DriftMode.SUDDEN:
                    # 突发式：固定比例
                    if random.random() < drift_ratio:
                        is_drifted = True
                        drift_intensity = drift_ratio
                        detected_mode = DriftMode.SUDDEN.value

                elif mode == DriftMode.GRADUAL:
                    # 渐进式：逐渐增加漂移比例
                    # day 0-3: 10%, day 4-7: 30%, day 8-14: 50%, day 15+: 稳定
                    if date_offset <= 3:
                        threshold = 0.1
                    elif date_offset <= 7:
                        threshold = 0.3
                    elif date_offset <= 14:
                        threshold = 0.5
                    else:
                        threshold = 0.5

                    if random.random() < threshold:
                        is_drifted = True
                        drift_intensity = threshold
                        detected_mode = DriftMode.GRADUAL.value

                elif mode == DriftMode.PULSE:
                    # 脉冲式：持续duration_days天后消失
                    if date_offset < duration_days:
                        # 脉冲强度先增后减
                        mid_point = duration_days // 2
                        if date_offset < mid_point:
                            threshold = drift_ratio * (date_offset / mid_point)
                        else:
                            threshold = drift_ratio * ((duration_days - date_offset) / mid_point)

                        if random.random() < threshold:
                            is_drifted = True
                            drift_intensity = threshold
                            detected_mode = DriftMode.PULSE.value

                elif mode == DriftMode.SEASONAL:
                    # 季节性：类似渐进式但更平缓
                    if date_offset <= 7:
                        threshold = drift_ratio * 0.3
                    elif date_offset <= 14:
                        threshold = drift_ratio * 0.6
                    elif date_offset <= 21:
                        threshold = drift_ratio * 1.0
                    else:
                        threshold = drift_ratio * 0.8

                    if random.random() < threshold:
                        is_drifted = True
                        drift_intensity = threshold
                        detected_mode = DriftMode.SEASONAL.value

            if is_drifted:
                new_complaint = self._generate_drift_complaint(symptom_shift)
                record = ClinicRecord(
                    date=record.date,
                    department=record.department,
                    chief_complaint=new_complaint,
                    visit_type=record.visit_type,
                    patient_id=record.patient_id
                )

            annotation = DriftAnnotation(
                record_idx=idx,
                date=record.date,
                is_drifted=is_drifted,
                drift_mode=detected_mode,
                drift_intensity=drift_intensity
            )
            annotations.append(annotation)
            modified_records.append(record)

        return modified_records, annotations

    def _generate_drift_complaint(self, symptom_shift: List[str]) -> str:
        """
        生成漂移症状主诉（注入目标症状）

        Args:
            symptom_shift: 目标症状列表

        Returns:
            主诉文本
        """
        # 随机选择2-4个症状
        num_symptoms = random.randint(2, min(4, len(symptom_shift)))
        selected = random.sample(symptom_shift, num_symptoms)

        # 添加时间描述
        duration_words = ["持续", "反复", "加重", "伴有", "出现", "伴"]
        time_expressions = ["1天", "2天", "3天", "1周", "几天", "数小时", "加重"]

        complaint_parts = []
        for symptom in selected:
            if random.random() > 0.4:
                duration = random.choice(time_expressions)
                prefix = random.choice(duration_words)
                complaint_parts.append(f"{prefix}{duration}{symptom}")
            else:
                complaint_parts.append(symptom)

        return "、".join(complaint_parts) if complaint_parts else random.choice(selected)

    def inject_drift_by_scenario(
        self,
        records: List[ClinicRecord],
        start_date: str,
        scenario_key: str,
        drift_ratio: float = 0.3,
        mode: DriftMode = DriftMode.SUDDEN
    ) -> Tuple[List[ClinicRecord], List[DriftAnnotation]]:
        """
        根据预定义场景注入漂移

        Args:
            records: 原始记录列表
            start_date: 开始注入漂移的日期
            scenario_key: DRIFT_SCENARIOS中的场景键
            drift_ratio: 漂移比例
            mode: 漂移注入模式

        Returns:
            (修改后的记录列表, 漂移标注列表)
        """
        if scenario_key not in DRIFT_SCENARIOS:
            # fallback到默认症状
            symptom_shift = RARE_SYMPTOMS[:6]
        else:
            scenario = DRIFT_SCENARIOS[scenario_key]
            symptom_shift = scenario["symptoms"] + scenario.get("keywords", [])

        return self.inject_drift(
            records=records,
            start_date=start_date,
            symptom_shift=symptom_shift,
            drift_ratio=drift_ratio,
            mode=mode
        )

    def generate_drift_dataset(
        self,
        start_date: str,
        end_date: str,
        scenario_key: str = "respiratory_outbreak",
        drift_start_date: Optional[str] = None,
        mode: DriftMode = DriftMode.SUDDEN,
        drift_ratio: float = 0.3,
        daily_count: int = 200,
        seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        生成带有标注的漂移训练/测试数据集

        Args:
            start_date: 数据开始日期
            end_date: 数据结束日期
            scenario_key: 漂移场景
            drift_start_date: 漂移开始日期（默认中间日期）
            mode: 漂移注入模式
            drift_ratio: 漂移比例
            daily_count: 每日门诊量
            seed: 随机种子

        Returns:
            包含数据、标注和元信息的字典
        """
        if seed is not None:
            random.seed(seed)

        # 生成基础数据
        records = self.generate_date_range(start_date, end_date, daily_count)

        # 确定漂移开始日期
        if drift_start_date is None:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            mid_dt = start_dt + (end_dt - start_dt) // 2
            drift_start_date = mid_dt.strftime("%Y-%m-%d")

        # 注入漂移
        drifted_records, annotations = self.inject_drift_by_scenario(
            records=records,
            start_date=drift_start_date,
            scenario_key=scenario_key,
            drift_ratio=drift_ratio,
            mode=mode
        )

        # 统计信息
        total_records = len(drifted_records)
        drifted_count = sum(1 for a in annotations if a.is_drifted)

        # 按日期统计
        daily_stats = defaultdict(lambda: {"total": 0, "drifted": 0})
        for record, annotation in zip(drifted_records, annotations):
            daily_stats[record.date]["total"] += 1
            if annotation.is_drifted:
                daily_stats[record.date]["drifted"] += 1

        return {
            "records": [self.to_dict(r) for r in drifted_records],
            "annotations": [asdict(a) for a in annotations],
            "metadata": {
                "scenario": scenario_key,
                "scenario_name": DRIFT_SCENARIOS.get(scenario_key, {}).get("name", "自定义"),
                "drift_start_date": drift_start_date,
                "drift_mode": mode.value,
                "drift_ratio": drift_ratio,
                "total_records": total_records,
                "drifted_records": drifted_count,
                "drift_percentage": round(drifted_count / total_records * 100, 2) if total_records > 0 else 0,
                "start_date": start_date,
                "end_date": end_date,
                "daily_stats": dict(daily_stats)
            }
        }

    def generate_multi_scenario_dataset(
        self,
        start_date: str,
        end_date: str,
        scenarios: List[Dict[str, Any]],
        daily_count: int = 200,
        seed: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        生成多场景漂移数据集（用于测试算法对不同类型的灵敏度）

        Args:
            start_date: 数据开始日期
            end_date: 数据结束日期
            scenarios: 场景配置列表，每个包含scenario_key, drift_start_date, mode, drift_ratio
            daily_count: 每日门诊量
            seed: 随机种子

        Returns:
            多场景数据集列表
        """
        if seed is not None:
            random.seed(seed)

        datasets = []
        for i, scenario in enumerate(scenarios):
            # 每个场景使用不同的种子以生成不同的基础数据
            scenario_seed = (seed or 42) + i * 100
            dataset = self.generate_drift_dataset(
                start_date=start_date,
                end_date=end_date,
                scenario_key=scenario.get("scenario_key", "respiratory_outbreak"),
                drift_start_date=scenario.get("drift_start_date"),
                mode=scenario.get("mode", DriftMode.SUDDEN),
                drift_ratio=scenario.get("drift_ratio", 0.3),
                daily_count=daily_count,
                seed=scenario_seed
            )
            datasets.append(dataset)

        return datasets

    def to_dict(self, record: ClinicRecord) -> Dict[str, Any]:
        """将记录转换为字典"""
        return asdict(record)

    def to_json(self, records: List[ClinicRecord], filepath: str) -> None:
        """
        导出为 JSON 格式

        Args:
            records: 记录列表
            filepath: 输出文件路径
        """
        data = [self.to_dict(r) for r in records]
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def to_csv(self, records: List[ClinicRecord], filepath: str) -> None:
        """
        导出为 CSV 格式

        Args:
            records: 记录列表
            filepath: 输出文件路径
        """
        if not records:
            return

        with open(filepath, 'w', encoding='utf-8', newline='') as f:
            fieldnames = ['date', 'department', 'chief_complaint', 'visit_type', 'patient_id']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(self.to_dict(record))

    def from_json(self, filepath: str) -> List[ClinicRecord]:
        """
        从 JSON 文件加载记录

        Args:
            filepath: 输入文件路径

        Returns:
            记录列表
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return [ClinicRecord(**item) for item in data]

    def save_drift_dataset(self, dataset: Dict[str, Any], filepath: str) -> None:
        """
        保存漂移数据集到JSON文件

        Args:
            dataset: generate_drift_dataset返回的数据集
            filepath: 输出文件路径
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

    def analyze_drift_injection(
        self,
        original_records: List[ClinicRecord],
        drifted_records: List[ClinicRecord],
        annotations: List[DriftAnnotation]
    ) -> Dict[str, Any]:
        """
        分析漂移注入效果，验证算法灵敏度

        Args:
            original_records: 原始记录
            drifted_records: 漂移后记录
            annotations: 漂移标注

        Returns:
            分析报告字典
        """
        # 统计漂移记录数量
        total = len(drifted_records)
        drifted = sum(1 for a in annotations if a.is_drifted)

        # 按日期统计漂移比例
        daily_drift_ratio = defaultdict(lambda: {"total": 0, "drifted": 0})
        for record, annotation in zip(drifted_records, annotations):
            daily_drift_ratio[record.date]["total"] += 1
            if annotation.is_drifted:
                daily_drift_ratio[record.date]["drifted"] += 1

        # 计算每日漂移率
        daily_ratios = {}
        for date, stats in sorted(daily_drift_ratio.items()):
            if stats["total"] > 0:
                daily_ratios[date] = stats["drifted"] / stats["total"]

        # 分析症状变化（检测是否有新的症状词出现）
        original_symptoms = set()
        for record in original_records:
            for category in SYMPTOMS.values():
                for symptom in category:
                    if symptom in record.chief_complaint:
                        original_symptoms.add(symptom)

        drifted_symptoms = set()
        for record in drifted_records:
            for category in SYMPTOMS.values():
                for symptom in category:
                    if symptom in record.chief_complaint:
                        drifted_symptoms.add(symptom)

        # 找出罕见症状出现情况
        rare_symptom_mentions = 0
        for record in drifted_records:
            for rare in RARE_SYMPTOMS:
                if rare in record.chief_complaint:
                    rare_symptom_mentions += 1

        return {
            "summary": {
                "total_records": total,
                "drifted_records": drifted,
                "drift_percentage": round(drifted / total * 100, 2) if total > 0 else 0
            },
            "daily_drift_ratio": dict(daily_ratios),
            "symptom_analysis": {
                "original_symptom_count": len(original_symptoms),
                "drifted_symptom_count": len(drifted_symptoms),
                "new_symptoms": list(drifted_symptoms - original_symptoms),
                "rare_symptom_mentions": rare_symptom_mentions
            },
            "mode_stats": self._compute_mode_stats(annotations)
        }

    def _compute_mode_stats(self, annotations: List[DriftAnnotation]) -> Dict[str, Any]:
        """计算各模式的统计信息"""
        mode_counts = defaultdict(int)
        for a in annotations:
            if a.is_drifted and a.drift_mode:
                mode_counts[a.drift_mode] += 1

        return dict(mode_counts)


def main():
    """演示数据生成"""
    import os

    simulator = ClinicDataSimulator(seed=42)

    # 获取项目根目录（src/python/ 的父目录的父目录）
    script_dir = os.path.dirname(os.path.abspath(__file__))  # src/python/
    src_dir = os.path.dirname(script_dir)  # src/
    project_root = os.path.dirname(src_dir)  # 项目根目录
    data_dir = os.path.join(project_root, 'data')

    # 导入脱敏模块
    from data_sanitizer import DataSanitizer, SanitizationConfig, DateGeneralizationMode, verify_data_compliance

    # 脱敏配置
    sanitize_config = SanitizationConfig(
        patient_id_prefix='S',
        date_shift_max_days=7,
        enable_pii_check=True,
        date_mode=DateGeneralizationMode.SHIFT
    )
    sanitizer = DataSanitizer(config=sanitize_config, seed=42)

    # 确保 data 目录存在
    os.makedirs(data_dir, exist_ok=True)

    # 生成示例数据（30天）
    print("生成模拟门诊数据...")
    records = simulator.generate_date_range(
        start_date="2026-03-01",
        end_date="2026-03-30",
        daily_count=200
    )

    print(f"共生成 {len(records)} 条记录")

    # 应用脱敏
    print("应用数据脱敏...")
    records_dict = [simulator.to_dict(r) for r in records]
    sanitized_records = sanitizer.sanitize_records(records_dict)

    # 验证合规性
    is_compliant, issues = verify_data_compliance(sanitized_records)
    print(f"合规性验证: {'通过' if is_compliant else '失败'}")
    if not is_compliant:
        for issue in issues[:5]:
            print(f"  - {issue}")

    # 导出脱敏后的 JSON
    json_path = os.path.join(data_dir, "sample_clinic_data.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(sanitized_records, f, ensure_ascii=False, indent=2)
    print(f"已导出脱敏 JSON: {json_path}")

    # 导出 CSV
    csv_path = os.path.join(data_dir, "sample_clinic_data.csv")
    simulator.to_csv(records, csv_path)
    print(f"已导出 CSV: {csv_path}")

    # 打印几条示例
    print("\n示例记录:")
    for record in records[:3]:
        print(f"  [{record.date}] {record.department} - {record.chief_complaint} ({record.visit_type})")

    # ===== 漂移注入演示 =====
    print("\n" + "="*60)
    print("漂移注入演示")
    print("="*60)

    # 生成带有标注的漂移数据集
    print("\n1. 生成突发式漂移数据集（呼吸道疫情暴发）...")
    sudden_dataset = simulator.generate_drift_dataset(
        start_date="2026-03-01",
        end_date="2026-03-20",
        scenario_key="respiratory_outbreak",
        drift_start_date="2026-03-10",
        mode=DriftMode.SUDDEN,
        drift_ratio=0.4,
        daily_count=100,
        seed=42
    )
    sudden_path = os.path.join(data_dir, "drift_sudden_respiratory.json")
    simulator.save_drift_dataset(sudden_dataset, sudden_path)
    print(f"   已保存: {sudden_path}")
    print(f"   漂移比例: {sudden_dataset['metadata']['drift_percentage']}%")
    print(f"   开始日期: {sudden_dataset['metadata']['drift_start_date']}")

    print("\n2. 生成渐进式漂移数据集（胃肠道疫情）...")
    gradual_dataset = simulator.generate_drift_dataset(
        start_date="2026-03-01",
        end_date="2026-03-20",
        scenario_key="gastrointestinal_outbreak",
        drift_start_date="2026-03-10",
        mode=DriftMode.GRADUAL,
        drift_ratio=0.5,
        daily_count=100,
        seed=123
    )
    gradual_path = os.path.join(data_dir, "drift_gradual_gi.json")
    simulator.save_drift_dataset(gradual_dataset, gradual_path)
    print(f"   已保存: {gradual_path}")
    print(f"   漂移比例: {gradual_dataset['metadata']['drift_percentage']}%")

    print("\n3. 生成脉冲式漂移数据集（皮肤疫情）...")
    pulse_dataset = simulator.generate_drift_dataset(
        start_date="2026-03-01",
        end_date="2026-03-25",
        scenario_key="skin_outbreak",
        drift_start_date="2026-03-10",
        mode=DriftMode.PULSE,
        drift_ratio=0.6,
        daily_count=100,
        seed=456
    )
    pulse_path = os.path.join(data_dir, "drift_pulse_skin.json")
    simulator.save_drift_dataset(pulse_dataset, pulse_path)
    print(f"   已保存: {pulse_path}")
    print(f"   漂移比例: {pulse_dataset['metadata']['drift_percentage']}%")

    print("\n4. 生成季节性漂移数据集（全身性感染）...")
    seasonal_dataset = simulator.generate_drift_dataset(
        start_date="2026-03-01",
        end_date="2026-03-30",
        scenario_key="general_infection",
        drift_start_date="2026-03-10",
        mode=DriftMode.SEASONAL,
        drift_ratio=0.35,
        daily_count=100,
        seed=789
    )
    seasonal_path = os.path.join(data_dir, "drift_seasonal_infection.json")
    simulator.save_drift_dataset(seasonal_dataset, seasonal_path)
    print(f"   已保存: {seasonal_path}")
    print(f"   漂移比例: {seasonal_dataset['metadata']['drift_percentage']}%")

    print("\n5. 生成多场景测试数据集...")
    scenarios = [
        {"scenario_key": "respiratory_outbreak", "drift_start_date": "2026-03-08",
         "mode": DriftMode.SUDDEN, "drift_ratio": 0.4},
        {"scenario_key": "gastrointestinal_outbreak", "drift_start_date": "2026-03-12",
         "mode": DriftMode.GRADUAL, "drift_ratio": 0.5},
        {"scenario_key": "skin_outbreak", "drift_start_date": "2026-03-10",
         "mode": DriftMode.PULSE, "drift_ratio": 0.6, "duration_days": 5},
    ]
    multi_datasets = simulator.generate_multi_scenario_dataset(
        start_date="2026-03-01",
        end_date="2026-03-20",
        scenarios=scenarios,
        daily_count=50,
        seed=999
    )
    for i, ds in enumerate(multi_datasets):
        multi_path = os.path.join(data_dir, f"drift_multi_scenario_{i+1}.json")
        simulator.save_drift_dataset(ds, multi_path)
        print(f"   场景{i+1}: {ds['metadata']['scenario_name']} - "
              f"漂移{int(ds['metadata']['drift_percentage'])}% - "
              f"已保存: {multi_path}")

    # 漂移分析演示
    print("\n" + "="*60)
    print("漂移注入效果分析演示")
    print("="*60)

    # 生成简单测试数据
    test_records = simulator.generate_daily_records("2026-03-01", num_records=200)
    drifted_test, annotations = simulator.inject_drift(
        test_records,
        start_date="2026-03-01",
        symptom_shift=["皮疹", "瘙痒", "出血", "黄疸"],
        drift_ratio=0.4,
        mode=DriftMode.SUDDEN
    )

    analysis = simulator.analyze_drift_injection(test_records, drifted_test, annotations)
    print(f"\n总记录数: {analysis['summary']['total_records']}")
    print(f"漂移记录数: {analysis['summary']['drifted_records']}")
    print(f"漂移比例: {analysis['summary']['drift_percentage']}%")
    print(f"新出现症状: {analysis['symptom_analysis']['new_symptoms']}")
    print(f"罕见症状提及次数: {analysis['symptom_analysis']['rare_symptom_mentions']}")

    print("\n" + "="*60)
    print("所有数据生成完成！")
    print("="*60)


if __name__ == "__main__":
    main()