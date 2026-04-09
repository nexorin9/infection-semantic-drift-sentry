"""
向量化模块
实现 TF-IDF 和词频向量（Bag-of-Words）向量化

性能优化版本：
- 批量向量化处理（减少 Python 循环开销）
- 缓存机制（避免重复计算相同文本）
- NumPy 向量化操作（提升计算效率）
"""

import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Optional, Union
from functools import lru_cache
from tokenizer import ChineseTokenizer, get_default_tokenizer


class VectorizedTokenizationCache:
    """
    分词结果缓存器
    使用字典缓存已分词的文本，避免重复分词开销
    """

    def __init__(self, max_size: int = 10000):
        """
        初始化缓存器

        Args:
            max_size: 缓存最大容量
        """
        self._cache: Dict[str, Tuple[List[str], Dict]] = {}
        self._max_size = max_size
        self._hit_count = 0
        self._miss_count = 0

    def get(self, text: str) -> Optional[Tuple[List[str], Dict]]:
        """获取缓存的分词结果"""
        if text in self._cache:
            self._hit_count += 1
            return self._cache[text]
        self._miss_count += 1
        return None

    def put(self, text: str, tokens: List[str], info: Dict) -> None:
        """存入缓存"""
        if len(self._cache) >= self._max_size:
            # 简单策略：清除一半缓存
            keys_to_remove = list(self._cache.keys())[:self._max_size // 2]
            for key in keys_to_remove:
                del self._cache[key]
        self._cache[text] = (tokens, info)

    def clear(self) -> None:
        """清空缓存"""
        self._cache.clear()
        self._hit_count = 0
        self._miss_count = 0

    def get_stats(self) -> Dict:
        """获取缓存统计"""
        total = self._hit_count + self._miss_count
        hit_rate = self._hit_count / total if total > 0 else 0
        return {
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": hit_rate,
            "cache_size": len(self._cache)
        }


# 全局缓存实例
_global_token_cache = VectorizedTokenizationCache()


def get_token_cache() -> VectorizedTokenizationCache:
    """获取全局分词缓存"""
    return _global_token_cache


class CachedChineseTokenizer:
    """
    带缓存的中文分词器
    封装 ChineseTokenizer 并添加缓存功能
    """

    def __init__(
        self,
        base_tokenizer: Optional[ChineseTokenizer] = None,
        cache: Optional[VectorizedTokenizationCache] = None,
        enable_cache: bool = True
    ):
        """
        初始化带缓存的分词器

        Args:
            base_tokenizer: 基础分词器，默认使用 get_default_tokenizer()
            cache: 缓存器，默认使用全局缓存
            enable_cache: 是否启用缓存
        """
        self.base_tokenizer = base_tokenizer if base_tokenizer else get_default_tokenizer()
        self.cache = cache if cache else _global_token_cache
        self.enable_cache = enable_cache

    def tokenize(self, text: str) -> List[str]:
        """对文本进行分词（带缓存）"""
        if not self.enable_cache:
            return self.base_tokenizer.tokenize(text)

        cached = self.cache.get(text)
        if cached is not None:
            tokens, _ = cached
            return tokens

        tokens = self.base_tokenizer.tokenize(text)
        self.cache.put(text, tokens, {})
        return tokens

    def tokenize_with_info(self, text: str) -> Tuple[List[str], Dict]:
        """对文本进行分词并返回信息（带缓存）"""
        if not self.enable_cache:
            return self.base_tokenizer.tokenize_with_preprocess_info(text)

        cached = self.cache.get(text)
        if cached is not None:
            return cached

        tokens, info = self.base_tokenizer.tokenize_with_preprocess_info(text)
        self.cache.put(text, tokens, info)
        return tokens, info

    def tokenize_batch(self, texts: List[str]) -> List[List[str]]:
        """批量分词（利用缓存）"""
        if not self.enable_cache:
            return self.base_tokenizer.tokenize_batch(texts)

        result = []
        for text in texts:
            cached = self.cache.get(text)
            if cached is not None:
                result.append(cached[0])
            else:
                tokens = self.base_tokenizer.tokenize(text)
                self.cache.put(text, tokens, {})
                result.append(tokens)
        return result

    def add_stopwords(self, words: List[str]) -> None:
        """添加停用词（同时清除缓存）"""
        self.base_tokenizer.add_stopwords(words)
        self.cache.clear()

    def remove_stopwords(self, words: List[str]) -> None:
        """移除停用词（同时清除缓存）"""
        self.base_tokenizer.remove_stopwords(words)
        self.cache.clear()

    def clear_cache(self) -> None:
        """清除缓存"""
        self.cache.clear()


def get_default_cached_tokenizer() -> CachedChineseTokenizer:
    """获取默认的带缓存分词器"""
    return CachedChineseTokenizer()


class VectorizerBase:
    """向量化器基类"""

    def fit(self, texts: List[str]) -> "VectorizerBase":
        """
        从文本学习词汇表和统计信息

        Args:
            texts: 训练文本列表

        Returns:
            self
        """
        raise NotImplementedError

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        将文本转换为向量

        Args:
            texts: 文本列表

        Returns:
            向量矩阵 (n_samples, n_features)
        """
        raise NotImplementedError

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        学习并转换

        Args:
            texts: 文本列表

        Returns:
            向量矩阵
        """
        return self.fit(texts).transform(texts)

    def get_vocabulary(self) -> List[str]:
        """获取词汇表"""
        raise NotImplementedError


class TFIDFVectorizer(VectorizerBase):
    """TF-IDF 向量化器（性能优化版本）"""

    def __init__(
        self,
        tokenizer: Optional[ChineseTokenizer] = None,
        max_features: Optional[int] = None,
        min_df: int = 1,
        max_df: float = 1.0,
        norm: str = "l2",
        use_idf: bool = True,
        smooth_idf: bool = True,
        use_vectorized: bool = True
    ):
        """
        初始化 TF-IDF 向量化器

        Args:
            tokenizer: 分词器，默认使用 get_default_tokenizer()
            max_features: 最大特征数（词汇表大小）
            min_df: 最小文档频率（词必须出现在至少 min_df 个文档中）
            max_df: 最大文档频率（词出现在超过 max_df 比例的文档中被忽略）
            norm: 归一化方式 ("l1", "l2", 或 None)
            use_idf: 是否使用 IDF 权重
            smooth_idf: 是否平滑 IDF（防止零除）
            use_vectorized: 是否使用向量化计算（默认 True，提升性能）
        """
        self.tokenizer = tokenizer if tokenizer else get_default_tokenizer()
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.norm = norm
        self.use_idf = use_idf
        self.smooth_idf = smooth_idf
        self.use_vectorized = use_vectorized

        self.vocabulary_: Dict[str, int] = {}
        self.idf_: Optional[np.ndarray] = None
        self._n_docs = 0

    def fit(self, texts: List[str]) -> "TFIDFVectorizer":
        """
        从文本学习 TF-IDF 参数

        Args:
            texts: 训练文本列表

        Returns:
            self
        """
        if not texts:
            return self

        # 分词
        tokenized_texts = self.tokenizer.tokenize_batch(texts)

        # 构建词汇表（基于文档频率）- 使用 Counter 高效统计
        doc_freq = Counter()
        for tokens in tokenized_texts:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freq[token] += 1

        self._n_docs = len(texts)

        # 过滤词汇表
        filtered_tokens = []
        for token, df in doc_freq.items():
            df_ratio = df / self._n_docs
            if df >= self.min_df and df_ratio <= self.max_df:
                filtered_tokens.append((token, df))

        # 按文档频率排序，取前 max_features 个
        filtered_tokens.sort(key=lambda x: x[1], reverse=True)
        if self.max_features:
            filtered_tokens = filtered_tokens[:self.max_features]

        # 构建词汇表索引
        self.vocabulary_ = {token: idx for idx, (token, _) in enumerate(filtered_tokens)}

        # 计算 IDF
        if self.use_idf:
            self._compute_idf([df for _, df in filtered_tokens])

        return self

    def _compute_idf(self, doc_freqs: List[int]) -> None:
        """
        计算 IDF 值

        Args:
            doc_freqs: 文档频率列表（按词汇表顺序）
        """
        n = self._n_docs
        if self.smooth_idf:
            # 平滑 IDF：1 + log((n + 1) / (df + 1))
            self.idf_ = np.array([
                1.0 + np.log((n + 1) / (df + 1)) for df in doc_freqs
            ])
        else:
            # 非平滑 IDF：log(n / df)
            self.idf_ = np.array([
                np.log(n / df) if df > 0 else 0.0 for df in doc_freqs
            ])

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        将文本转换为 TF-IDF 向量

        Args:
            texts: 文本列表

        Returns:
            TF-IDF 向量矩阵
        """
        if not texts or not self.vocabulary_:
            return np.array([])

        if self.use_vectorized:
            return self._transform_vectorized(texts)
        else:
            return self._transform_loop(texts)

    def _transform_vectorized(self, texts: List[str]) -> np.ndarray:
        """
        向量化版本的 transform（性能优化）

        使用 NumPy 向量化操作替代 Python 循环，提升大规模数据处理性能

        Args:
            texts: 文本列表

        Returns:
            TF-IDF 向量矩阵
        """
        n_samples = len(texts)
        n_features = len(self.vocabulary_)
        vectors = np.zeros((n_samples, n_features), dtype=np.float64)

        tokenized_texts = self.tokenizer.tokenize_batch(texts)

        # 预构建词汇表索引数组（用于向量化查找）
        vocab_items = list(self.vocabulary_.items())
        vocab_keys = [k for k, _ in vocab_items]
        vocab_indices = np.array([v for _, v in vocab_items])

        # 批量处理：构建 token 到 index 的映射
        # 使用向量化操作替代 Python 循环
        for i, tokens in enumerate(tokenized_texts):
            if not tokens:
                continue

            total_tokens = len(tokens)
            token_counts = Counter(tokens)

            # 向量化：获取所有 token 对应的 indices 和 counts
            # 只处理在 vocabulary 中的 token
            valid_tokens = [t for t in token_counts if t in self.vocabulary_]

            if not valid_tokens:
                continue

            indices = np.array([self.vocabulary_[t] for t in valid_tokens])
            counts = np.array([token_counts[t] for t in valid_tokens], dtype=np.float64)
            tf_vals = counts / total_tokens

            if self.use_idf and self.idf_ is not None:
                idf_vals = self.idf_[indices]
                vectors[i, indices] = tf_vals * idf_vals
            else:
                vectors[i, indices] = tf_vals

        # 归一化
        if self.norm:
            vectors = self._normalize(vectors)

        return vectors

    def _transform_loop(self, texts: List[str]) -> np.ndarray:
        """
        传统循环版本的 transform（兼容性保留）

        Args:
            texts: 文本列表

        Returns:
            TF-IDF 向量矩阵
        """
        n_samples = len(texts)
        n_features = len(self.vocabulary_)
        vectors = np.zeros((n_samples, n_features))

        tokenized_texts = self.tokenizer.tokenize_batch(texts)

        for i, tokens in enumerate(tokenized_texts):
            if not tokens:
                continue

            # 计算 TF
            tf = Counter(tokens)
            total_tokens = len(tokens)

            # 计算 TF-IDF
            for token, count in tf.items():
                if token in self.vocabulary_:
                    idx = self.vocabulary_[token]
                    tf_val = count / total_tokens
                    if self.use_idf and self.idf_ is not None:
                        vectors[i, idx] = tf_val * self.idf_[idx]
                    else:
                        vectors[i, idx] = tf_val

        # 归一化
        if self.norm:
            vectors = self._normalize(vectors)

        return vectors

    def transform_batch_optimized(self, texts: List[str], batch_size: int = 1000) -> np.ndarray:
        """
        批量优化版本的 transform（超大规模数据分批处理）

        Args:
            texts: 文本列表
            batch_size: 每批处理的样本数

        Returns:
            TF-IDF 向量矩阵
        """
        if not texts:
            return np.array([])

        n_samples = len(texts)
        n_features = len(self.vocabulary_) if self.vocabulary_ else 0

        if n_features == 0:
            return np.array([])

        # 预分配结果矩阵
        result = np.zeros((n_samples, n_features), dtype=np.float64)

        # 分批处理
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_texts = texts[start_idx:end_idx]

            if self.use_vectorized:
                batch_vectors = self._transform_vectorized(batch_texts)
            else:
                batch_vectors = self._transform_loop(batch_texts)

            result[start_idx:end_idx] = batch_vectors

        return result

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """
        向量归一化

        Args:
            vectors: 输入向量矩阵

        Returns:
            归一化后的向量矩阵
        """
        if self.norm == "l2":
            # L2 归一化（欧氏距离归一化）
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            return vectors / norms
        elif self.norm == "l1":
            # L1 归一化（曼哈顿距离归一化）
            norms = np.abs(vectors).sum(axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            return vectors / norms
        return vectors

    def get_vocabulary(self) -> List[str]:
        """获取词汇表（按索引顺序）"""
        return list(self.vocabulary_.keys())

    def get_feature_names(self) -> List[str]:
        """获取特征名称（与 get_vocabulary 等价）"""
        return self.get_vocabulary()


class BagOfWordsVectorizer(VectorizerBase):
    """词频向量（Bag-of-Words）向量化器（性能优化版本）"""

    def __init__(
        self,
        tokenizer: Optional[ChineseTokenizer] = None,
        max_features: Optional[int] = None,
        min_df: int = 1,
        normalize: bool = True,
        use_vectorized: bool = True
    ):
        """
        初始化 BoW 向量化器

        Args:
            tokenizer: 分词器
            max_features: 最大特征数
            min_df: 最小文档频率
            normalize: 是否归一化
            use_vectorized: 是否使用向量化计算（默认 True）
        """
        self.tokenizer = tokenizer if tokenizer else get_default_tokenizer()
        self.max_features = max_features
        self.min_df = min_df
        self.normalize = normalize
        self.use_vectorized = use_vectorized

        self.vocabulary_: Dict[str, int] = {}

    def fit(self, texts: List[str]) -> "BagOfWordsVectorizer":
        """
        从文本学习词汇表

        Args:
            texts: 训练文本列表

        Returns:
            self
        """
        if not texts:
            return self

        tokenized_texts = self.tokenizer.tokenize_batch(texts)

        # 统计文档频率 - 高效实现
        doc_freq = Counter()
        for tokens in tokenized_texts:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freq[token] += 1

        # 过滤
        filtered_tokens = [
            (token, df) for token, df in doc_freq.items()
            if df >= self.min_df
        ]
        filtered_tokens.sort(key=lambda x: x[1], reverse=True)

        if self.max_features:
            filtered_tokens = filtered_tokens[:self.max_features]

        self.vocabulary_ = {token: idx for idx, (token, _) in enumerate(filtered_tokens)}

        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        将文本转换为词频向量

        Args:
            texts: 文本列表

        Returns:
            词频向量矩阵
        """
        if not texts or not self.vocabulary_:
            return np.array([])

        if self.use_vectorized:
            return self._transform_vectorized(texts)
        else:
            return self._transform_loop(texts)

    def _transform_vectorized(self, texts: List[str]) -> np.ndarray:
        """
        向量化版本的 transform

        Args:
            texts: 文本列表

        Returns:
            词频向量矩阵
        """
        n_samples = len(texts)
        n_features = len(self.vocabulary_)
        vectors = np.zeros((n_samples, n_features), dtype=np.float64)

        tokenized_texts = self.tokenizer.tokenize_batch(texts)

        for i, tokens in enumerate(tokenized_texts):
            if not tokens:
                continue

            token_counts = Counter(tokens)

            # 只处理在 vocabulary 中的 token
            valid_tokens = [t for t in token_counts if t in self.vocabulary_]

            if not valid_tokens:
                continue

            indices = np.array([self.vocabulary_[t] for t in valid_tokens])
            counts = np.array([token_counts[t] for t in valid_tokens], dtype=np.float64)

            vectors[i, indices] = counts

        if self.normalize:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            vectors = vectors / norms

        return vectors

    def _transform_loop(self, texts: List[str]) -> np.ndarray:
        """
        传统循环版本的 transform

        Args:
            texts: 文本列表

        Returns:
            词频向量矩阵
        """
        n_samples = len(texts)
        n_features = len(self.vocabulary_)
        vectors = np.zeros((n_samples, n_features))

        tokenized_texts = self.tokenizer.tokenize_batch(texts)

        for i, tokens in enumerate(tokenized_texts):
            tf = Counter(tokens)
            for token, count in tf.items():
                if token in self.vocabulary_:
                    vectors[i, self.vocabulary_[token]] = count

        if self.normalize:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            vectors = vectors / norms

        return vectors

    def get_vocabulary(self) -> List[str]:
        """获取词汇表"""
        return list(self.vocabulary_.keys())


def get_default_vectorizer(
    vectorizer_type: str = "tfidf",
    use_cached_tokenizer: bool = False
) -> VectorizerBase:
    """
    获取默认向量化器

    Args:
        vectorizer_type: "tfidf" 或 "bow"
        use_cached_tokenizer: 是否使用带缓存的分词器（默认 False）

    Returns:
        默认向量化器实例
    """
    tokenizer = None
    if use_cached_tokenizer:
        tokenizer = get_default_cached_tokenizer()

    if vectorizer_type.lower() == "tfidf":
        return TFIDFVectorizer(tokenizer=tokenizer)
    elif vectorizer_type.lower() == "bow":
        return BagOfWordsVectorizer(tokenizer=tokenizer)
    else:
        raise ValueError(f"Unknown vectorizer type: {vectorizer_type}")


def run_benchmark(
    texts: List[str],
    n_iterations: int = 10,
    use_cache: bool = False
) -> Dict:
    """
    向量化性能基准测试

    Args:
        texts: 测试文本列表
        n_iterations: 迭代次数
        use_cache: 是否使用缓存

    Returns:
        性能统计字典
    """
    import time

    if use_cache:
        # 使用带缓存的向量化器
        vectorizer = get_default_vectorizer("tfidf", use_cached_tokenizer=True)
    else:
        vectorizer = get_default_vectorizer("tfidf")

    # 预热
    vectorizer.fit(texts)
    vectorizer.transform(texts)

    # 清空缓存（如果使用）
    if use_cache:
        get_token_cache().clear()

    # 基准测试
    times = []
    for _ in range(n_iterations):
        if use_cache:
            get_token_cache().clear()

        start = time.perf_counter()
        vectorizer.fit(texts)
        vectorizer.transform(texts)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    times = np.array(times)

    result = {
        "n_texts": len(texts),
        "n_iterations": n_iterations,
        "use_cache": use_cache,
        "mean_time": float(np.mean(times)),
        "std_time": float(np.std(times)),
        "min_time": float(np.min(times)),
        "max_time": float(np.max(times)),
        "median_time": float(np.median(times)),
    }

    if use_cache:
        cache_stats = get_token_cache().get_stats()
        result["cache_stats"] = cache_stats

    return result


def print_benchmark_report(report: Dict) -> None:
    """
    打印性能基准测试报告

    Args:
        report: run_benchmark 返回的报告字典
    """
    print(f"\n=== 性能基准测试报告 ===")
    print(f"样本数量: {report['n_texts']}")
    print(f"迭代次数: {report['n_iterations']}")
    print(f"使用缓存: {report['use_cache']}")
    print(f"平均耗时: {report['mean_time']*1000:.2f} ms")
    print(f"标准差: {report['std_time']*1000:.2f} ms")
    print(f"最小耗时: {report['min_time']*1000:.2f} ms")
    print(f"最大耗时: {report['max_time']*1000:.2f} ms")
    print(f"中位耗时: {report['median_time']*1000:.2f} ms")

    if "cache_stats" in report:
        cs = report["cache_stats"]
        print(f"\n缓存统计:")
        print(f"  命中次数: {cs['hit_count']}")
        print(f"  未命中: {cs['miss_count']}")
        print(f"  命中率: {cs['hit_rate']*100:.1f}%")
        print(f"  缓存大小: {cs['cache_size']}")


if __name__ == "__main__":
    import time

    print("=== 向量化测试 ===\n")

    # 测试文本
    test_texts = [
        "发热、咳嗽、咽痛3天",
        "反复腹泻伴呕吐2天",
        "皮疹瘙痒3天，加重1天",
        "发热、咳嗽",
        "腹泻、呕吐",
        "皮疹、瘙痒"
    ]

    # TF-IDF 测试
    print("TF-IDF 向量化测试：")
    tfidf = TFIDFVectorizer(max_features=20)
    tfidf_matrix = tfidf.fit_transform(test_texts)
    vocab = tfidf.get_vocabulary()
    print(f"  词汇表: {vocab}")
    print(f"  向量形状: {tfidf_matrix.shape}")
    print(f"  第一条文本向量: {tfidf_matrix[0][:min(10, len(vocab))]}")
    print()

    # BoW 测试
    print("Bag-of-Words 向量化测试：")
    bow = BagOfWordsVectorizer(max_features=20)
    bow_matrix = bow.fit_transform(test_texts)
    vocab = bow.get_vocabulary()
    print(f"  词汇表: {vocab}")
    print(f"  向量形状: {bow_matrix.shape}")
    print(f"  第一条文本向量: {bow_matrix[0][:min(10, len(vocab))]}")

    # 性能对比测试（样本量较大时）
    print("\n=== 性能对比测试 ===")
    import random

    # 生成较大的测试数据集
    symptoms = ["发热", "咳嗽", "腹泻", "呕吐", "皮疹", "头痛", "咽痛", "乏力", "腹痛", "恶心"]
    durations = ["1天", "2天", "3天", "4天", "5天", "1周", "2周"]
    large_texts = [
        f"{random.choice(symptoms)}、{random.choice(symptoms)}，{random.choice(durations)}"
        for _ in range(500)
    ]

    print(f"\n测试数据集大小: {len(large_texts)} 条")

    # 测试不带缓存
    print("\n--- 不使用缓存 ---")
    report_no_cache = run_benchmark(large_texts, n_iterations=5, use_cache=False)
    print_benchmark_report(report_no_cache)

    # 测试使用缓存
    print("\n--- 使用缓存 ---")
    report_with_cache = run_benchmark(large_texts, n_iterations=5, use_cache=True)
    print_benchmark_report(report_with_cache)

    # 计算加速比
    speedup = report_no_cache["mean_time"] / report_with_cache["mean_time"]
    print(f"\n加速比: {speedup:.2f}x")

    # 对比向量化 vs 循环实现
    print("\n=== 向量化 vs 循环实现对比 ===")

    vectorizer_vec = TFIDFVectorizer(use_vectorized=True)
    vectorizer_loop = TFIDFVectorizer(use_vectorized=False)

    vectorizer_vec.fit(large_texts)
    vectorizer_loop.fit(large_texts)

    # 测试向量化版本
    start = time.perf_counter()
    vectorizer_vec.transform(large_texts)
    vec_time = time.perf_counter() - start
    print(f"向量化版本: {vec_time*1000:.2f} ms")

    # 测试循环版本
    start = time.perf_counter()
    vectorizer_loop.transform(large_texts)
    loop_time = time.perf_counter() - start
    print(f"循环版本: {loop_time*1000:.2f} ms")

    speedup_vec = loop_time / vec_time
    print(f"向量化加速比: {speedup_vec:.2f}x")