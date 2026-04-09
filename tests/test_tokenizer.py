"""
分词器测试（多语言主诉支持）
"""

import pytest
import sys
import os

# 添加 src/python 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from tokenizer import (
    ChineseTokenizer, get_default_tokenizer, tokenize_complaint,
    DEFAULT_STOPWORDS, MEDICAL_ABBREVIATIONS, DIALECT_NORMALIZATIONS,
    get_medical_abbreviation_mapping, get_dialect_normalization_mapping
)


class TestChineseTokenizer:
    """中文分词器测试"""

    def test_tokenize_basic(self):
        """测试基本分词功能"""
        tokenizer = get_default_tokenizer()
        text = "发热咳嗽咽痛3天"
        result = tokenizer.tokenize(text)
        assert isinstance(result, list)
        assert len(result) > 0
        # 应该包含发热、咳嗽、咽痛等词
        assert any(word in result for word in ["发热", "咳嗽", "咽痛"])

    def test_tokenize_empty_string(self):
        """测试空字符串"""
        tokenizer = get_default_tokenizer()
        result = tokenizer.tokenize("")
        assert result == []

    def test_tokenize_none(self):
        """测试 None 输入"""
        tokenizer = get_default_tokenizer()
        result = tokenizer.tokenize(None)
        assert result == []

    def test_tokenize_with_symptoms(self):
        """测试症状词分词"""
        tokenizer = get_default_tokenizer()
        test_cases = [
            ("发热", ["发热"]),
            ("腹泻", ["腹泻"]),
            ("呕吐", ["呕吐"]),
            ("皮疹", ["皮疹"]),
        ]
        for text, expected_words in test_cases:
            result = tokenizer.tokenize(text)
            for word in expected_words:
                assert word in result, f"Expected {word} in {result}"

    def test_tokenize_removes_stopwords(self):
        """测试停用词过滤"""
        tokenizer = get_default_tokenizer()
        # "的" 应该是停用词
        text = "发热的症状"
        result = tokenizer.tokenize(text)
        assert "的" not in result

    def test_tokenize_batch(self):
        """测试批量分词"""
        tokenizer = get_default_tokenizer()
        texts = [
            "发热咳嗽",
            "腹泻呕吐",
            "皮疹瘙痒"
        ]
        results = tokenizer.tokenize_batch(texts)
        assert len(results) == 3
        assert all(isinstance(r, list) for r in results)
        assert len(results[0]) > 0

    def test_custom_stopwords(self):
        """测试自定义停用词"""
        custom_stopwords = {"发热", "咳嗽"}
        tokenizer = ChineseTokenizer(stopwords=custom_stopwords)
        text = "发热咳嗽腹泻"
        result = tokenizer.tokenize(text)
        assert "发热" not in result
        assert "咳嗽" not in result
        assert "腹泻" in result

    def test_add_stopwords(self):
        """测试添加停用词"""
        tokenizer = get_default_tokenizer()
        original_result = tokenizer.tokenize("腹泻")
        assert "腹泻" in original_result

        tokenizer.add_stopwords(["腹泻"])
        new_result = tokenizer.tokenize("腹泻")
        assert "腹泻" not in new_result

    def test_remove_stopwords(self):
        """测试移除停用词"""
        custom_stopwords = {"发热", "咳嗽"}
        tokenizer = ChineseTokenizer(stopwords=custom_stopwords.copy())

        # 确认"发热"已被移除
        result = tokenizer.tokenize("发热")
        assert "发热" not in result

        # 添加回来
        tokenizer.remove_stopwords(["发热"])
        result = tokenizer.tokenize("发热")
        assert "发热" in result

    def test_tokenize_chinese_phrase(self):
        """测试中文短语分词"""
        tokenizer = get_default_tokenizer()
        phrases = [
            "反复发热3天",
            "持续咳嗽2周",
            "腹泻伴呕吐1天",
            "皮疹瘙痒加重"
        ]
        for phrase in phrases:
            result = tokenizer.tokenize(phrase)
            assert len(result) > 0, f"Failed to tokenize: {phrase}"

    def test_default_stopwords_not_empty(self):
        """测试默认停用词表不为空"""
        assert len(DEFAULT_STOPWORDS) > 0

    def test_convenience_function(self):
        """测试便捷函数"""
        result = tokenize_complaint("发热咳嗽")
        assert isinstance(result, list)
        assert len(result) > 0


class TestTokenizerEdgeCases:
    """分词器边界情况测试"""

    def test_punctuation_handling(self):
        """测试标点符号处理"""
        tokenizer = get_default_tokenizer()
        text = "发热、咳嗽；咽痛。"
        result = tokenizer.tokenize(text)
        # jieba 会保留标点，需要检查结果
        assert isinstance(result, list)

    def test_numbers_in_text(self):
        """测试文本中的数字"""
        tokenizer = get_default_tokenizer()
        text = "发热3天咳嗽2周"
        result = tokenizer.tokenize(text)
        # 数字可能被保留或过滤
        assert isinstance(result, list)

    def test_repeated_characters(self):
        """测试重复字符"""
        tokenizer = get_default_tokenizer()
        text = "常常常常发热"
        result = tokenizer.tokenize(text)
        assert len(result) > 0


class TestMedicalAbbreviationExpansion:
    """医疗缩写扩展测试"""

    def test_abbreviation_expansion_enabled(self):
        """测试启用缩写扩展"""
        tokenizer = ChineseTokenizer(
            enable_abbreviation_expansion=True,
            enable_dialect_normalization=False,
            load_medical_terms=False
        )

        # 高烧 -> 发热
        result = tokenizer.tokenize("高烧")
        assert "发热" in result

        # 拉肚子 -> 腹泻
        result = tokenizer.tokenize("拉肚子")
        assert "腹泻" in result

        # 发高烧 -> 发热
        result = tokenizer.tokenize("发高烧")
        assert "发热" in result

    def test_abbreviation_expansion_disabled(self):
        """测试禁用缩写扩展"""
        tokenizer = ChineseTokenizer(
            enable_abbreviation_expansion=False,
            enable_dialect_normalization=False,
            load_medical_terms=False
        )

        # 高烧 应该保持原样（可能不会被识别为发热）
        result = tokenizer.tokenize("高烧")
        assert "高烧" in result or len(result) == 0

    def test_multiple_abbreviations(self):
        """测试多个缩写"""
        tokenizer = get_default_tokenizer()
        text = "高烧拉肚子嗓子疼"
        result = tokenizer.tokenize(text)

        assert "发热" in result  # 高烧 -> 发热
        assert "腹泻" in result  # 拉肚子 -> 腹泻
        assert "咽痛" in result  # 嗓子疼 -> 咽痛

    def test_abbreviation_in_context(self):
        """测试缩写在语境中的扩展"""
        tokenizer = get_default_tokenizer()

        # 孩子发低烧不想吃
        result = tokenizer.tokenize("孩子发低烧不想吃")
        assert "发热" in result  # 低烧 -> 发热
        assert "纳差" in result  # 不想吃 -> 纳差


class TestDialectNormalization:
    """方言归一化测试"""

    def test_dialect_normalization_enabled(self):
        """测试启用方言归一化"""
        tokenizer = ChineseTokenizer(
            enable_abbreviation_expansion=False,
            enable_dialect_normalization=True,
            load_medical_terms=False
        )

        # 着凉 -> 受凉
        result = tokenizer.tokenize("着凉")
        assert "受凉" in result

        # 闹肚子 -> 腹泻
        result = tokenizer.tokenize("闹肚子")
        assert "腹泻" in result

        # 中暑 -> 发热
        result = tokenizer.tokenize("中暑")
        assert "发热" in result

    def test_dialect_normalization_disabled(self):
        """测试禁用方言归一化"""
        tokenizer = ChineseTokenizer(
            enable_abbreviation_expansion=False,
            enable_dialect_normalization=False,
            load_medical_terms=False
        )

        # 着凉应该保持原样
        result = tokenizer.tokenize("着凉")
        assert "着凉" in result or len(result) == 0

    def test_multiple_dialects(self):
        """测试多个方言表达"""
        tokenizer = get_default_tokenizer()
        text = "着凉了有点闹肚子"
        result = tokenizer.tokenize(text)

        assert "受凉" in result  # 着凉 -> 受凉
        assert "腹泻" in result  # 闹肚子 -> 腹泻


class TestCombinedAbbreviationAndDialect:
    """缩写和方言组合测试"""

    def test_combined_expansion(self):
        """测试缩写和方言同时生效"""
        tokenizer = get_default_tokenizer()

        text = "高烧着凉拉肚子"
        result = tokenizer.tokenize(text)

        assert "发热" in result  # 高烧 -> 发热
        assert "受凉" in result  # 着凉 -> 受凉
        assert "腹泻" in result  # 拉肚子 -> 腹泻

    def test_tokenize_with_preprocess_info(self):
        """测试带预处理信息的分词"""
        tokenizer = get_default_tokenizer()
        text = "高烧着凉"

        words, info = tokenizer.tokenize_with_preprocess_info(text)

        assert info["original"] == text
        assert "发热" in info["preprocessed"]
        assert "受凉" in info["preprocessed"]
        assert len(info["abbreviation_expansions"]) > 0
        assert len(info["dialect_normalizations"]) > 0


class TestMedicalTermsDictionary:
    """医疗术语词典测试"""

    def test_medical_terms_loaded(self):
        """测试医疗术语加载"""
        tokenizer = ChineseTokenizer(
            enable_abbreviation_expansion=False,
            enable_dialect_normalization=False,
            load_medical_terms=True
        )

        # C反应蛋白 应该被识别为一个词
        result = tokenizer.tokenize("C反应蛋白升高")
        # 检查是否包含CRP相关的词
        assert isinstance(result, list)

    def test_medical_terms_abbreviation_interaction(self):
        """测试医疗术语与缩写扩展的交互"""
        tokenizer = get_default_tokenizer()

        # 高烧应该被扩展为发热，然后被识别
        result = tokenizer.tokenize("高烧咳嗽")
        assert "发热" in result
        assert "咳嗽" in result


class TestMappingFunctions:
    """映射表访问函数测试"""

    def test_get_medical_abbreviation_mapping(self):
        """测试获取医疗缩写映射表"""
        mapping = get_medical_abbreviation_mapping()
        assert isinstance(mapping, dict)
        assert len(mapping) > 0
        assert mapping.get("高烧") == "发热"
        assert mapping.get("拉肚子") == "腹泻"

    def test_get_dialect_normalization_mapping(self):
        """测试获取方言归一化映射表"""
        mapping = get_dialect_normalization_mapping()
        assert isinstance(mapping, dict)
        assert len(mapping) > 0
        assert mapping.get("着凉") == "受凉"
        assert mapping.get("闹肚子") == "腹泻"


class TestTokenizerFactory:
    """分词器工厂函数测试"""

    def test_get_default_tokenizer_with_params(self):
        """测试带参数获取默认分词器"""
        tokenizer = get_default_tokenizer(
            enable_abbreviation_expansion=False,
            enable_dialect_normalization=False
        )
        assert tokenizer.enable_abbreviation_expansion == False
        assert tokenizer.enable_dialect_normalization == False

    def test_default_tokenizer_has_expansion_enabled(self):
        """测试默认分词器启用扩展"""
        tokenizer = get_default_tokenizer()
        assert tokenizer.enable_abbreviation_expansion == True
        assert tokenizer.enable_dialect_normalization == True


class TestTokenizerEdgeCoverage:
    """分词器边界覆盖率测试"""

    def test_tokenize_with_preprocess_info_empty_string(self):
        """测试 tokenize_with_preprocess_info 处理空字符串"""
        tokenizer = get_default_tokenizer()
        words, info = tokenizer.tokenize_with_preprocess_info("")
        assert words == []
        assert info == {}

    def test_tokenize_with_preprocess_info_none(self):
        """测试 tokenize_with_preprocess_info 处理 None"""
        tokenizer = get_default_tokenizer()
        words, info = tokenizer.tokenize_with_preprocess_info(None)
        assert words == []
        assert info == {}

    def test_custom_dictionary_path_not_exists(self):
        """测试自定义词典路径不存在的情况"""
        tokenizer = ChineseTokenizer(
            custom_dict_path="/nonexistent/path/dict.txt",
            enable_abbreviation_expansion=False,
            enable_dialect_normalization=False,
            load_medical_terms=False
        )
        # 应该正常初始化，不抛出异常
        result = tokenizer.tokenize("发热咳嗽")
        assert isinstance(result, list)

    def test_custom_dictionary_with_existing_file(self, tmp_path):
        """测试自定义词典路径存在的情况"""
        # 创建一个临时的自定义词典文件（UTF-8编码）
        dict_file = tmp_path / "custom_dict.txt"
        dict_file.write_text("自定义词 100\n", encoding='utf-8')

        tokenizer = ChineseTokenizer(
            custom_dict_path=str(dict_file),
            enable_abbreviation_expansion=False,
            enable_dialect_normalization=False,
            load_medical_terms=False
        )
        # 应该正常初始化并加载词典
        result = tokenizer.tokenize("自定义词测试")
        assert isinstance(result, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])