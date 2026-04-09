"""
中文分词模块
使用 jieba 进行中文分词，支持自定义词典、停用词过滤、医疗用语缩写扩展和方言表达归一化
"""

import jieba
import os
import re
from typing import List, Set, Optional, Dict, Tuple
from pathlib import Path


# 默认停用词表（常见无意义词）
DEFAULT_STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "我", "他", "她", "它",
    "这", "那", "就", "也", "都", "而", "与", "及", "或", "等",
    "以", "为", "上", "下", "中", "内", "外", "后", "前", "来",
    "去", "到", "从", "被", "把", "将", "让", "给", "向", "对",
    "着", "过", "起", "会", "能", "可", "要", "但", "却", "如果",
    "因为", "所以", "虽然", "但是", "并且", "而且", "或者", "还是",
    "已经", "曾经", "正在", "将要", "一下", "一点", "一些", "一共",
    "一起", "一直", "一样", "一边", "一面", "忽然", "突然", "突然地",
    "然后", "接着", "再", "又", "还", "也", "只", "才", "就",
    "年", "月", "日", "时", "分", "秒", "号", "期", "周", "天",
    "次", "个", "例", "种", "类", "些", "点", "些", "把", "次"
}

# 医疗用语缩写扩展映射表（缩写 → 标准术语）
MEDICAL_ABBREVIATIONS: Dict[str, str] = {
    # 发热相关
    "高烧": "发热",
    "低烧": "发热",
    "低热": "发热",
    "高热": "发热",
    "发烧": "发热",
    "发低烧": "发热",
    "发高烧": "发热",
    "体温度数": "发热",

    # 消化系统
    "拉肚子": "腹泻",
    "拉肚": "腹泻",
    "肚子疼": "腹痛",
    "肚子痛": "腹痛",
    "胃疼": "腹痛",
    "胃痛": "腹痛",
    "反胃": "恶心",
    "想吐": "恶心",
    "干呕": "恶心",

    # 呼吸系统
    "咳嗽": "咳嗽",
    "咳": "咳嗽",
    "嗓子疼": "咽痛",
    "嗓子痛": "咽痛",
    "喉咙疼": "咽痛",
    "喉咙痛": "咽痛",
    "嗓子干": "咽干",
    "流鼻涕": "鼻塞",
    "鼻涕": "鼻塞",
    "打喷嚏": "喷嚏",
    "气喘": "喘息",
    "喘": "喘息",

    # 皮肤
    "痒": "瘙痒",
    "发痒": "瘙痒",
    "皮肤痒": "瘙痒",

    # 疼痛相关
    "头疼": "头痛",
    "头痛": "头痛",
    "头晕": "头晕",
    "全身疼": "全身酸痛",
    "浑身疼": "全身酸痛",
    "背疼": "背痛",
    "腰痛": "腰痛",
    "关节疼": "关节痛",

    # 全身症状
    "没劲": "乏力",
    "无力": "乏力",
    "疲倦": "乏力",
    "疲劳": "乏力",
    "累": "乏力",
    "虚": "虚弱",
    "身体虚": "虚弱",

    # 眼部
    "眼疼": "眼痛",
    "眼痛": "眼痛",
    "眼干": "眼干燥",
    "眼花": "视力模糊",

    # 儿科特有
    "不爱吃": "纳差",
    "不想吃": "纳差",
    "吃不下": "纳差",
}

# 方言表达归一化映射表（方言 → 标准普通话）
DIALECT_NORMALIZATIONS: Dict[str, str] = {
    # 南方方言常见表达
    "着凉": "受凉",
    "受寒": "受凉",
    "凉了": "受凉",
    "冻着": "受凉",
    "冻感冒": "感冒",

    # 北方方言常见表达
    "闹肚子": "腹泻",
    "跑肚": "腹泻",
    "泄肚": "腹泻",

    # 中部/西南方言
    "冒汗": "出汗",
    "流汗": "出汗",
    "淌汗": "出汗",

    # 其他地区方言
    "不好受": "不适",
    "难受": "不适",
    "不爽": "不适",
    "不舒坦": "不适",

    # 俗语归一化
    "中暑": "发热",
    "上火": "发热",
    "火气大": "发热",
}

# 医疗用语自定义词典（术语 → 词频权重，用于优先识别）
MEDICAL_TERMS: Dict[str, int] = {
    # 常见症状
    "发热": 10,
    "咳嗽": 10,
    "腹泻": 10,
    "呕吐": 10,
    "恶心": 10,
    "腹痛": 10,
    "头痛": 10,
    "头晕": 10,
    "乏力": 10,
    "咽痛": 10,
    "鼻塞": 10,
    "皮疹": 10,
    "瘙痒": 10,
    "呕吐物": 8,
    "血便": 8,
    "水样便": 8,
    "绿色便": 8,
    "陶土色便": 8,

    # 疾病名称
    "流感": 10,
    "感冒": 10,
    "肺炎": 10,
    "支气管炎": 10,
    "胃炎": 10,
    "肠炎": 10,
    "扁桃体炎": 10,
    "咽炎": 10,

    # 检查相关
    "白细胞": 8,
    "红细胞": 8,
    "血红蛋白": 8,
    "血小板": 8,
    "C反应蛋白": 8,
    "CRP": 8,

    # 药物相关
    "抗生素": 8,
    "退烧药": 8,
    "止痛药": 8,
}


class ChineseTokenizer:
    """中文分词器，支持医疗缩写扩展和方言归一化"""

    def __init__(
        self,
        custom_dict_path: Optional[str] = None,
        stopwords: Optional[Set[str]] = None,
        enable_abbreviation_expansion: bool = True,
        enable_dialect_normalization: bool = True,
        load_medical_terms: bool = True
    ):
        """
        初始化分词器

        Args:
            custom_dict_path: 自定义词典路径（可选）
            stopwords: 停用词集合（可选），默认使用 DEFAULT_STOPWORDS
            enable_abbreviation_expansion: 是否启用缩写扩展（默认 True）
            enable_dialect_normalization: 是否启用方言归一化（默认 True）
            load_medical_terms: 是否加载医疗术语（默认 True）
        """
        # 加载自定义词典（如果提供）
        if custom_dict_path and os.path.exists(custom_dict_path):
            jieba.load_userdict(custom_dict_path)

        self.stopwords = stopwords if stopwords is not None else DEFAULT_STOPWORDS.copy()
        self.enable_abbreviation_expansion = enable_abbreviation_expansion
        self.enable_dialect_normalization = enable_dialect_normalization
        self.load_medical_terms = load_medical_terms

        # 加载医疗术语到 jieba
        if self.load_medical_terms:
            self._load_medical_terms_to_jieba()

    def _load_medical_terms_to_jieba(self) -> None:
        """将医疗术语加载到 jieba 分词器"""
        for term, freq in MEDICAL_TERMS.items():
            jieba.add_word(term, freq)

    def _expand_abbreviations(self, text: str) -> str:
        """
        扩展医疗缩写词

        Args:
            text: 输入文本

        Returns:
            扩展后的文本
        """
        if not self.enable_abbreviation_expansion:
            return text

        result = text
        # 按长度降序排列key，确保优先匹配更长的缩写
        sorted_abbrevs = sorted(MEDICAL_ABBREVIATIONS.keys(), key=len, reverse=True)
        for abbrev in sorted_abbrevs:
            if abbrev in result:
                result = result.replace(abbrev, MEDICAL_ABBREVIATIONS[abbrev])
        return result

    def _normalize_dialects(self, text: str) -> str:
        """
        归一化方言表达

        Args:
            text: 输入文本

        Returns:
            归一化后的文本
        """
        if not self.enable_dialect_normalization:
            return text

        result = text
        # 按长度降序排列key，确保优先匹配更长的方言表达
        sorted_dialects = sorted(DIALECT_NORMALIZATIONS.keys(), key=len, reverse=True)
        for dialect in sorted_dialects:
            if dialect in result:
                result = result.replace(dialect, DIALECT_NORMALIZATIONS[dialect])
        return result

    def preprocess(self, text: str) -> str:
        """
        预处理文本：扩展缩写和归一化方言

        Args:
            text: 输入文本

        Returns:
            预处理后的文本
        """
        text = self._expand_abbreviations(text)
        text = self._normalize_dialects(text)
        return text

    def tokenize(self, text: str) -> List[str]:
        """
        对文本进行分词

        Args:
            text: 输入文本

        Returns:
            分词结果列表
        """
        if not text or not isinstance(text, str):
            return []

        # 预处理：扩展缩写和归一化方言
        processed_text = self.preprocess(text)

        # 使用 jieba 分词
        words = jieba.lcut(processed_text)

        # 过滤停用词和空白字符
        filtered_words = [
            w.strip() for w in words
            if w.strip() and w.strip() not in self.stopwords
        ]

        return filtered_words

    def tokenize_with_preprocess_info(self, text: str) -> Tuple[List[str], Dict[str, str]]:
        """
        对文本进行分词，并返回预处理信息

        Args:
            text: 输入文本

        Returns:
            (分词结果列表, 预处理信息字典)
        """
        if not text or not isinstance(text, str):
            return [], {}

        original = text
        preprocessed = self.preprocess(text)
        words = self.tokenize(text)

        info = {
            "original": original,
            "preprocessed": preprocessed,
            "abbreviation_expansions": [],
            "dialect_normalizations": []
        }

        if self.enable_abbreviation_expansion:
            for abbrev, standard in MEDICAL_ABBREVIATIONS.items():
                if abbrev in original:
                    info["abbreviation_expansions"].append(f"{abbrev}→{standard}")

        if self.enable_dialect_normalization:
            for dialect, standard in DIALECT_NORMALIZATIONS.items():
                if dialect in original:
                    info["dialect_normalizations"].append(f"{dialect}→{standard}")

        return words, info

    def tokenize_batch(self, texts: List[str]) -> List[List[str]]:
        """
        批量分词

        Args:
            texts: 文本列表

        Returns:
            分词结果列表的列表
        """
        return [self.tokenize(text) for text in texts]

    def add_stopwords(self, words: List[str]) -> None:
        """
        添加停用词

        Args:
            words: 要添加的停用词列表
        """
        self.stopwords.update(words)

    def remove_stopwords(self, words: List[str]) -> None:
        """
        移除停用词

        Args:
            words: 要移除的停用词列表
        """
        self.stopwords.difference_update(words)


def get_default_tokenizer(
    enable_abbreviation_expansion: bool = True,
    enable_dialect_normalization: bool = True
) -> ChineseTokenizer:
    """
    获取默认分词器

    Args:
        enable_abbreviation_expansion: 是否启用缩写扩展
        enable_dialect_normalization: 是否启用方言归一化

    Returns:
        配置了默认停用词的分词器
    """
    return ChineseTokenizer(
        enable_abbreviation_expansion=enable_abbreviation_expansion,
        enable_dialect_normalization=enable_dialect_normalization
    )


def tokenize_complaint(complaint: str) -> List[str]:
    """
    便捷函数：对主诉文本进行分词（支持缩写扩展和方言归一化）

    Args:
        complaint: 主诉文本

    Returns:
        分词结果列表
    """
    tokenizer = get_default_tokenizer()
    return tokenizer.tokenize(complaint)


def get_medical_abbreviation_mapping() -> Dict[str, str]:
    """获取医疗缩写映射表"""
    return MEDICAL_ABBREVIATIONS.copy()


def get_dialect_normalization_mapping() -> Dict[str, str]:
    """获取方言归一化映射表"""
    return DIALECT_NORMALIZATIONS.copy()


if __name__ == "__main__":
    # 测试代码
    print("=== 中文分词器测试（多语言主诉支持）===\n")

    tokenizer = get_default_tokenizer()

    # 测试用例（包含缩写和方言表达）
    test_texts = [
        "发热、咳嗽、咽痛3天",
        "反复腹泻伴呕吐2天",
        "皮疹瘙痒3天，加重1天",
        "头痛头晕乏力1周",
        "咳嗽有痰伴发热2天",
        # 缩写测试
        "高烧拉肚子",
        "嗓子疼流鼻涕",
        "孩子发低烧不想吃",
        # 方言测试
        "着凉了有点拉肚子",
        "南方人受寒闹肚子",
    ]

    print("分词测试结果（启用缩写扩展和方言归一化）：")
    for text in test_texts:
        words, info = tokenizer.tokenize_with_preprocess_info(text)
        print(f"  原文: {text}")
        print(f"  预处理: {info['preprocessed']}")
        print(f"  分词: {words}")
        if info['abbreviation_expansions']:
            print(f"  缩写扩展: {info['abbreviation_expansions']}")
        if info['dialect_normalizations']:
            print(f"  方言归一化: {info['dialect_normalizations']}")
        print()

    # 批量分词测试
    print("\n批量分词测试：")
    results = tokenizer.tokenize_batch(test_texts)
    for i, words in enumerate(results):
        print(f"  [{i}] {words}")

    # 禁用扩展的对比测试
    print("\n=== 禁用缩写扩展和方言归一化 ===")
    tokenizer_disabled = ChineseTokenizer(
        enable_abbreviation_expansion=False,
        enable_dialect_normalization=False,
        load_medical_terms=True
    )
    for text in ["高烧拉肚子", "着凉了有点拉肚子"]:
        words_disabled = tokenizer_disabled.tokenize(text)
        words_enabled = tokenizer.tokenize(text)
        print(f"  原文: {text}")
        print(f"  禁用: {words_disabled}")
        print(f"  启用: {words_enabled}")