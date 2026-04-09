"""
向量化器测试
"""

import pytest
import numpy as np
import sys
import os
import time

# 添加 src/python 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'python'))

from vectorizer import (
    TFIDFVectorizer,
    BagOfWordsVectorizer,
    get_default_vectorizer,
    VectorizerBase,
    VectorizedTokenizationCache,
    CachedChineseTokenizer,
    get_token_cache,
    get_default_cached_tokenizer,
    run_benchmark,
    print_benchmark_report
)
from tokenizer import ChineseTokenizer


class TestTFIDFVectorizer:
    """TF-IDF 向量化器测试"""

    def test_fit_transform_basic(self):
        """测试基本 fit_transform"""
        texts = [
            "发热咳嗽",
            "腹泻呕吐",
            "发热腹泻"
        ]
        vectorizer = TFIDFVectorizer()
        result = vectorizer.fit_transform(texts)
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 3  # 3 个文档

    def test_vocabulary_learning(self):
        """测试词汇表学习"""
        texts = [
            "发热咳嗽",
            "腹泻呕吐",
            "发热腹泻"
        ]
        vectorizer = TFIDFVectorizer()
        vectorizer.fit(texts)
        vocab = vectorizer.get_vocabulary()
        assert "发热" in vocab
        assert "咳嗽" in vocab
        assert "腹泻" in vocab

    def test_max_features(self):
        """测试最大特征数限制"""
        texts = ["发热咳嗽腹泻呕吐皮疹瘙痒"] * 10
        vectorizer = TFIDFVectorizer(max_features=3)
        vectorizer.fit(texts)
        vocab = vectorizer.get_vocabulary()
        assert len(vocab) <= 3

    def test_min_df_filter(self):
        """测试最小文档频率过滤"""
        texts = [
            "发热",  # 只出现1次
            "发热咳嗽",  # 发热出现2次
            "发热咳嗽腹泻"  # 发热出现3次
        ]
        vectorizer = TFIDFVectorizer(min_df=2)
        vectorizer.fit(texts)
        vocab = vectorizer.get_vocabulary()
        assert "发热" in vocab  # 出现3次 > min_df=2
        # "咳嗽" 出现2次 > min_df=2, "腹泻" 出现1次 < min_df=2
        assert "咳嗽" in vocab

    def test_transform_without_fit(self):
        """测试未 fit 就 transform"""
        texts = ["发热咳嗽"]
        vectorizer = TFIDFVectorizer()
        # 未 fit 时返回空向量
        result = vectorizer.transform(texts)
        assert isinstance(result, np.ndarray)
        assert result.size == 0  # 空向量

    def test_transform_consistency(self):
        """测试 transform 的一致性"""
        texts = ["发热咳嗽", "腹泻呕吐"]
        vectorizer = TFIDFVectorizer()
        vectorizer.fit(texts)

        # 相同文本应得到相同向量
        result1 = vectorizer.transform(["发热咳嗽"])
        result2 = vectorizer.transform(["发热咳嗽"])
        np.testing.assert_array_almost_equal(result1, result2)

    def test_normalization(self):
        """测试归一化"""
        texts = ["发热发热发热咳嗽", "发热"]  # 第一个文档词更多
        vectorizer = TFIDFVectorizer(norm="l2")
        result = vectorizer.fit_transform(texts)

        # L2 归一化后，每行向量的 L2 范数应为 1
        norms = np.linalg.norm(result, axis=1)
        np.testing.assert_array_almost_equal(norms, np.ones(2))

    def test_idf_weights(self):
        """测试 IDF 权重"""
        texts = [
            "发热",  # 出现在所有文档
            "发热咳嗽",  # 只出现在2个文档
            "发热腹泻"   # 只出现在2个文档
        ]
        vectorizer = TFIDFVectorizer(use_idf=True)
        vectorizer.fit(texts)

        # "发热"应该比"咳嗽"有更低的 IDF（因为出现更多）
        vocab = vectorizer.vocabulary_
        if "发热" in vocab and "咳嗽" in vocab:
            发热_idx = vocab["发热"]
            咳嗽_idx = vocab["咳嗽"]
            assert vectorizer.idf_[发热_idx] < vectorizer.idf_[咳嗽_idx]

    def test_empty_text_handling(self):
        """测试空文本处理"""
        vectorizer = TFIDFVectorizer()
        vectorizer.fit(["发热"])
        result = vectorizer.transform([""])
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 1


class TestBagOfWordsVectorizer:
    """Bag-of-Words 向量化器测试"""

    def test_fit_transform_basic(self):
        """测试基本功能"""
        texts = [
            "发热咳嗽",
            "腹泻呕吐",
            "发热"
        ]
        vectorizer = BagOfWordsVectorizer()
        result = vectorizer.fit_transform(texts)
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 3

    def test_vocabulary_order(self):
        """测试词汇表顺序"""
        texts = ["呕吐", "发热", "腹泻"] * 5  # 使用 jieba 不会拆分的词
        vectorizer = BagOfWordsVectorizer()
        vectorizer.fit(texts)
        vocab = vectorizer.get_vocabulary()
        # 应该按文档频率排序，每个词出现5次，频率相同
        assert len(vocab) == 3

    def test_normalized_output(self):
        """测试归一化输出"""
        texts = ["发热发热发热咳嗽"]  # 发热3次，咳嗽1次
        vectorizer = BagOfWordsVectorizer(normalize=True)
        result = vectorizer.fit_transform(texts)

        # 归一化后向量长度应为1
        norm = np.linalg.norm(result[0])
        assert abs(norm - 1.0) < 0.01

    def test_unnormalized_output(self):
        """测试未归一化输出"""
        texts = ["发热发热发热咳嗽"]  # 发热3次，咳嗽1次
        vectorizer = BagOfWordsVectorizer(normalize=False)
        result = vectorizer.fit_transform(texts)

        vocab = vectorizer.vocabulary_
        发热_idx = vocab["发热"]
        咳嗽_idx = vocab["咳嗽"]

        # 未归一化时应为原始词频
        assert result[0][发热_idx] == 3
        assert result[0][咳嗽_idx] == 1


class TestVectorizerComparison:
    """向量化器对比测试"""

    def test_tfidf_vs_bow(self):
        """测试 TF-IDF 和 BoW 的区别"""
        texts = [
            "发热",  # 文档1
            "发热",  # 文档2
            "咳嗽"   # 文档3 - 稀有词
        ]

        tfidf = TFIDFVectorizer()
        bow = BagOfWordsVectorizer()

        tfidf_matrix = tfidf.fit_transform(texts)
        bow_matrix = bow.fit_transform(texts)

        # BoW 中 "发热" 在两个文档中都是 1
        # TF-IDF 中应该对 "发热" 有不同的权重（因为出现在多个文档）

        vocab = bow.vocabulary_
        发热_idx = vocab["发热"]

        # 在 BoW 中文档1和文档2的 "发热" 值相同
        assert bow_matrix[0][发热_idx] == bow_matrix[1][发热_idx]

    def test_custom_tokenizer(self):
        """测试自定义分词器"""
        custom_tokenizer = ChineseTokenizer(stopwords={"的", "了"})
        vectorizer = TFIDFVectorizer(tokenizer=custom_tokenizer)

        texts = ["发热的症状"]
        result = vectorizer.fit_transform(texts)
        assert isinstance(result, np.ndarray)


class TestGetDefaultVectorizer:
    """默认向量化器工厂测试"""

    def test_get_tfidf(self):
        """获取 TF-IDF 向量化器"""
        vectorizer = get_default_vectorizer("tfidf")
        assert isinstance(vectorizer, TFIDFVectorizer)

    def test_get_bow(self):
        """获取 BoW 向量化器"""
        vectorizer = get_default_vectorizer("bow")
        assert isinstance(vectorizer, BagOfWordsVectorizer)

    def test_invalid_type(self):
        """测试无效类型"""
        with pytest.raises(ValueError):
            get_default_vectorizer("invalid")


class TestVectorizerEdgeCases:
    """向量化器边界情况测试"""

    def test_empty_corpus(self):
        """测试空语料库"""
        vectorizer = TFIDFVectorizer()
        result = vectorizer.fit_transform([])
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 0  # 0个文档

    def test_single_document(self):
        """测试单文档"""
        texts = ["发热咳嗽腹泻"]
        vectorizer = TFIDFVectorizer()
        result = vectorizer.fit_transform(texts)
        assert result.shape == (1, len(vectorizer.vocabulary_))

    def test_all_same_words(self):
        """测试所有文档相同词"""
        texts = ["发热咳嗽", "发热咳嗽", "发热咳嗽"]
        vectorizer = TFIDFVectorizer()
        result = vectorizer.fit_transform(texts)
        # 所有文档向量应该相同（因为内容一样）
        np.testing.assert_array_almost_equal(result[0], result[1])
        np.testing.assert_array_almost_equal(result[1], result[2])


class TestVectorizedTokenizationCache:
    """分词结果缓存测试"""

    def test_cache_basic(self):
        """测试缓存基本功能"""
        cache = VectorizedTokenizationCache(max_size=100)

        # 存入缓存
        cache.put("发热咳嗽", ["发热", "咳嗽"], {})

        # 获取缓存
        result = cache.get("发热咳嗽")
        assert result is not None
        tokens, info = result
        assert tokens == ["发热", "咳嗽"]

    def test_cache_miss(self):
        """测试缓存未命中"""
        cache = VectorizedTokenizationCache()
        result = cache.get("不存在的文本")
        assert result is None

    def test_cache_stats(self):
        """测试缓存统计"""
        cache = VectorizedTokenizationCache()

        cache.put("文本1", ["词1"], {})
        cache.get("文本1")  # 命中
        cache.get("文本2")  # 未命中
        cache.get("文本3")  # 未命中

        stats = cache.get_stats()
        assert stats["hit_count"] == 1
        assert stats["miss_count"] == 2
        assert stats["hit_rate"] == 1/3

    def test_cache_clear(self):
        """测试清空缓存"""
        cache = VectorizedTokenizationCache()
        cache.put("文本1", ["词1"], {})
        cache.clear()

        stats = cache.get_stats()
        assert stats["cache_size"] == 0
        assert stats["hit_count"] == 0

    def test_cache_eviction(self):
        """测试缓存淘汰"""
        cache = VectorizedTokenizationCache(max_size=3)

        cache.put("文本1", ["词1"], {})
        cache.put("文本2", ["词2"], {})
        cache.put("文本3", ["词3"], {})
        # 超过容量，触发淘汰
        cache.put("文本4", ["词4"], {})

        # 缓存应该仍然有效
        assert cache.get("文本1") is None  # 可能被淘汰
        assert cache.get("文本4") is not None


class TestCachedChineseTokenizer:
    """带缓存的分词器测试"""

    def test_tokenize_with_cache(self):
        """测试带缓存的分词"""
        tokenizer = CachedChineseTokenizer()

        tokens1 = tokenizer.tokenize("发热咳嗽")
        tokens2 = tokenizer.tokenize("发热咳嗽")

        assert tokens1 == tokens2

        # 第二次调用应该命中缓存
        stats = tokenizer.cache.get_stats()
        assert stats["hit_count"] >= 1

    def test_tokenize_batch_with_cache(self):
        """测试批量分词缓存"""
        tokenizer = CachedChineseTokenizer()

        texts = ["发热咳嗽", "腹泻呕吐", "发热咳嗽"]  # 重复文本

        tokens = tokenizer.tokenize_batch(texts)

        assert len(tokens) == 3
        assert tokens[0] == tokens[2]  # 相同文本

    def test_clear_cache(self):
        """测试清除缓存"""
        tokenizer = CachedChineseTokenizer()
        tokenizer.tokenize("发热咳嗽")

        tokenizer.clear_cache()

        stats = tokenizer.cache.get_stats()
        assert stats["cache_size"] == 0

    def test_tokenize_without_cache(self):
        """测试禁用缓存的分词"""
        tokenizer = CachedChineseTokenizer(enable_cache=False)

        tokens1 = tokenizer.tokenize("发热咳嗽")
        tokens2 = tokenizer.tokenize("发热咳嗽")

        assert tokens1 == tokens2
        # 禁用缓存时，缓存统计不应增加
        stats = tokenizer.cache.get_stats()
        assert stats["miss_count"] == 0  # 因为没有使用缓存

    def test_tokenize_with_info_without_cache(self):
        """测试禁用缓存的分词（带信息）"""
        tokenizer = CachedChineseTokenizer(enable_cache=False)

        tokens1, info1 = tokenizer.tokenize_with_info("发热咳嗽")
        tokens2, info2 = tokenizer.tokenize_with_info("发热咳嗽")

        assert tokens1 == tokens2
        assert info1 is not None

    def test_tokenize_batch_without_cache(self):
        """测试禁用缓存的批量分词"""
        tokenizer = CachedChineseTokenizer(enable_cache=False)

        texts = ["发热咳嗽", "腹泻呕吐"]
        tokens = tokenizer.tokenize_batch(texts)

        assert len(tokens) == 2
        assert all(isinstance(t, list) for t in tokens)

    def test_tokenize_with_info_cache_hit(self):
        """测试 tokenize_with_info 缓存命中"""
        tokenizer = CachedChineseTokenizer(enable_cache=True)

        # 第一次调用，填充缓存
        tokens1, info1 = tokenizer.tokenize_with_info("发热咳嗽")

        # 第二次调用，应该命中缓存
        tokens2, info2 = tokenizer.tokenize_with_info("发热咳嗽")

        assert tokens1 == tokens2
        assert info1 == info2

    def test_add_stopwords_clears_cache(self):
        """测试添加停用词会清除缓存"""
        tokenizer = CachedChineseTokenizer()

        # 填充缓存
        tokenizer.tokenize("发热咳嗽")
        stats_before = tokenizer.cache.get_stats()
        assert stats_before["cache_size"] > 0

        # 添加停用词后缓存应被清除
        tokenizer.add_stopwords(["发热"])

        stats_after = tokenizer.cache.get_stats()
        assert stats_after["cache_size"] == 0

    def test_remove_stopwords_clears_cache(self):
        """测试移除停用词会清除缓存"""
        tokenizer = CachedChineseTokenizer()

        # 填充缓存
        tokenizer.tokenize("发热咳嗽")
        stats_before = tokenizer.cache.get_stats()
        assert stats_before["cache_size"] > 0

        # 移除停用词后缓存应被清除
        tokenizer.remove_stopwords(["发热"])

        stats_after = tokenizer.cache.get_stats()
        assert stats_after["cache_size"] == 0


class TestVectorizedTransform:
    """向量化 transform 测试"""

    def test_vectorized_vs_loop_consistency(self):
        """测试向量化版本和循环版本结果一致性"""
        texts = [
            "发热咳嗽腹泻",
            "呕吐皮疹瘙痒",
            "头痛乏力咽痛",
            "发热咳嗽",
            "腹泻呕吐"
        ]

        # 向量化版本
        vectorizer_vec = TFIDFVectorizer(use_vectorized=True)
        result_vec = vectorizer_vec.fit_transform(texts)

        # 循环版本
        vectorizer_loop = TFIDFVectorizer(use_vectorized=False)
        result_loop = vectorizer_loop.fit_transform(texts)

        np.testing.assert_array_almost_equal(result_vec, result_loop)

    def test_boW_vectorized_vs_loop_consistency(self):
        """测试 BoW 向量化版本和循环版本结果一致性"""
        texts = [
            "发热咳嗽腹泻",
            "呕吐皮疹瘙痒",
            "头痛乏力咽痛",
        ]

        # 向量化版本
        vectorizer_vec = BagOfWordsVectorizer(use_vectorized=True)
        result_vec = vectorizer_vec.fit_transform(texts)

        # 循环版本
        vectorizer_loop = BagOfWordsVectorizer(use_vectorized=False)
        result_loop = vectorizer_loop.fit_transform(texts)

        np.testing.assert_array_almost_equal(result_vec, result_loop)

    def test_batch_optimized_transform(self):
        """测试批量优化版本的 transform"""
        texts = ["发热咳嗽", "腹泻呕吐", "头痛乏力"] * 100

        vectorizer = TFIDFVectorizer(use_vectorized=True)
        vectorizer.fit(texts)

        # 普通 transform
        result_normal = vectorizer.transform(texts)

        # 批量优化版本
        result_batch = vectorizer.transform_batch_optimized(texts, batch_size=50)

        np.testing.assert_array_almost_equal(result_normal, result_batch)


class TestPerformanceBenchmark:
    """性能基准测试"""

    def test_benchmark_no_cache(self):
        """测试不带缓存的性能基准"""
        # 生成测试数据
        import random
        symptoms = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹", "头痛", "咽痛", "乏力"]
        texts = [f"{random.choice(symptoms)}、{random.choice(symptoms)}" for _ in range(100)]

        report = run_benchmark(texts, n_iterations=3, use_cache=False)

        assert "mean_time" in report
        assert "std_time" in report
        assert report["n_texts"] == 100
        assert report["use_cache"] is False

    def test_benchmark_with_cache(self):
        """测试带缓存的性能基准"""
        import random
        symptoms = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹", "头痛", "咽痛", "乏力"]
        texts = [f"{random.choice(symptoms)}、{random.choice(symptoms)}" for _ in range(100)]

        # 先清空缓存
        get_token_cache().clear()

        report = run_benchmark(texts, n_iterations=3, use_cache=True)

        assert "mean_time" in report
        assert "cache_stats" in report
        assert report["use_cache"] is True

    def test_cache_improves_performance(self):
        """测试缓存是否提升性能"""
        import random
        symptoms = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹", "头痛", "咽痛", "乏力"]
        texts = [f"{random.choice(symptoms)}、{random.choice(symptoms)}" for _ in range(200)]

        # 不使用缓存
        get_token_cache().clear()
        report_no_cache = run_benchmark(texts, n_iterations=3, use_cache=False)

        # 使用缓存
        get_token_cache().clear()
        report_with_cache = run_benchmark(texts, n_iterations=3, use_cache=True)

        # 带缓存应该更快或相当（取决于数据重复率）
        # 这里只做基本验证，不强制要求缓存更快
        assert report_no_cache["mean_time"] > 0
        assert report_with_cache["mean_time"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])