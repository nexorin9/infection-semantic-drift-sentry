# 门诊主诉语义漂移院感先行预警系统 - 架构说明

## 系统概述

**infection-semantic-drift-sentry** 是一款面向医院院感科的信息化预警工具。系统通过检测门诊主诉词频分布的语义漂移，在院感确诊数据产生之前发出早期预警信号，帮助院感科实现「先兆发现、关口前移」。

## 技术栈

| 层级 | 技术选型 | 说明 |
|------|----------|------|
| 核心引擎 | Python 3.8+ | 数据处理、漂移检测、EWMA 控制图、告警引擎 |
| Web API | Express + TypeScript | REST API 服务、进程管理 |
| CLI 工具 | TypeScript + Node.js | 命令行批量处理、实时监控 |
| 可视化 | ECharts + HTML/JS | 控制图时序图、告警分布图、地图视图 |
| 数据存储 | SQLite | 检测结果、告警历史、基线数据持久化 |
| 容器化 | Docker + docker-compose | 前后端服务容器化部署 |

## 系统架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                          用户层                                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │
│  │  Web 看板   │  │  Python CLI │  │ Node.js CLI │  │  第三方系统  │ │
│  │ (ECharts)  │  │             │  │             │  │  (Webhook)  │ │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼ HTTP REST API
┌─────────────────────────────────────────────────────────────────────┐
│                       Web API 服务层 (Express)                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │  认证中间件   │  │  限流中间件   │  │  路由模块    │  │  Webhook  │ │
│  │ API Key     │  │ express-rate │  │ drift/alert/ │  │ 推送服务   │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └───────────┘ │
│                              │                                      │
│                    子进程调用 (spawn/fork)                          │
│                              ▼                                      │
│  ┌──────────────────────────────────────────────────────────────┐    │
│  │                      Python 核心引擎                          │    │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌─────────┐ │    │
│  │  │  数据模拟层 │→│ 分词向量化 │→│ JS-Drift  │→│ EWMA    │ │    │
│  │  │ data_      │  │ tokenizer  │  │ drift_     │  │ engine  │ │    │
│  │  │ simulator  │  │ vectorizer │  │ detector   │  │         │ │    │
│  │  └────────────┘  └────────────┘  └────────────┘  └─────────┘ │    │
│  │                                            ↓                  │    │
│  │                              ┌─────────────────────────┐       │    │
│  │                              │      告警规则引擎       │       │    │
│  │                              │    alert_engine.py     │       │    │
│  │                              └─────────────────────────┘       │    │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌─────────┐ │    │
│  │  │ 自适应阈值 │  │  日志模块  │  │ 持久化模块 │  │ 推送通知│ │    │
│  │  │ adaptive_ │  │  logger    │  │persistence │  │  notifier│ │    │
│  │  │ threshold │  │            │  │            │  │         │ │    │
│  │  └────────────┘  └────────────┘  └────────────┘  └─────────┘ │    │
│  └──────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

## 核心模块详解

### 1. 数据模拟层 (data_simulator.py)

**职责**：生成模拟门诊主诉数据，用于算法验证和演示。

**核心功能**：
- 生成指定天数的门诊就诊记录
- 覆盖常见症状词（发热/咳嗽/腹泻/呕吐/皮疹等）
- 支持漂移注入（渐进式/突发式/季节性）
- 支持 CSV 和 JSON 格式导出

**关键接口**：
```python
def generate_daily_records(date: str, department: str, n_records: int) -> List[Dict]
def inject_drift(records: List[Dict], drift_type: str, keywords: List[str]) -> List[Dict]
def export_to_csv(records: List[Dict], output_path: str) -> None
def export_to_json(records: List[Dict], output_path: str) -> None
```

### 2. 中文分词模块 (tokenizer.py)

**职责**：对门诊主诉文本进行中文分词和预处理。

**核心功能**：
- 基于 jieba 的中文分词
- 停用词过滤（语气词、介词等无意义词汇）
- 自定义医疗词典加载
- 缩写词扩展（高烧→发热）

**关键接口**：
```python
class ChineseTokenizer:
    def __init__(self, custom_dict_path: str = None)
    def tokenize(self, text: str) -> List[str]
    def extract_keywords(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]
```

### 3. 向量化模块 (vectorizer.py)

**职责**：将分词结果转化为数值向量，支持 TF-IDF 和词频向量。

**核心功能**：
- TF-IDF 向量化
- 词频向量（Bag-of-Words）
- 向量归一化
- 词汇表管理

**关键接口**：
```python
class Vectorizer:
    def fit_transform(self, corpus: List[str]) -> np.ndarray
    def transform(self, documents: List[str]) -> np.ndarray
    def get_vocabulary(self) -> Dict[str, int]
```

### 4. JS-Drift 检测引擎 (drift_detector.py)

**职责**：计算 Jensen-Shannon Divergence，检测主诉词频分布的语义漂移。

**核心功能**：
- 概率分布构建（词频向量归一化）
- JS-Divergence 核心计算
- 滑动窗口基线更新
- 科室粒度分组检测

**关键接口**：
```python
class DriftDetector:
    def __init__(self, baseline_window: int = 30)
    def compute_js_divergence(self, current: np.ndarray, baseline: np.ndarray) -> float
    def update_baseline(self, new_distribution: np.ndarray) -> None
    def detect_departmental(self, data: Dict[str, List[Dict]]) -> Dict[str, float]
```

**数学原理**：
```
JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
其中 M = 0.5 * (P + Q)

KL(P || Q) = Σ P(i) * log(P(i) / Q(i))
```

### 5. EWMA 控制图引擎 (ewma_engine.py)

**职责**：监控 JS-divergence 时序信号的异常波动，建立正常波动基线。

**核心功能**：
- EWMA 指数加权移动平均计算
- 控制限计算（UCL/LCL）
- 异常点标记
- 自适应阈值学习

**关键接口**：
```python
class EWMAController:
    def __init__(self, lambda_: float = 0.3, k: float = 3.0)
    def compute_ewma(self, value: float) -> float
    def update_control_limits(self) -> Tuple[float, float, float]
    def check_anomaly(self, value: float) -> bool
```

**数学原理**：
```
EWMA_t = λ * x_t + (1 - λ) * EWMA_{t-1}
UCL = μ + k * σ * sqrt(λ / (2 - λ))
LCL = μ - k * σ * sqrt(λ / (2 - λ))
```

### 6. 告警规则引擎 (alert_engine.py)

**职责**：根据 EWMA 控制图异常信号触发分级告警。

**核心功能**：
- 告警等级定义（正常/关注/警告/紧急）
- 动态阈值配置
- 白名单科室过滤
- 季节性基线调整（流感季/非流感季）

**关键接口**：
```python
class AlertEngine:
    def __init__(self, config: AlertConfig)
    def evaluate(self, js_divergence: float, ewma_value: float, department: str) -> AlertLevel
    def is_whitelisted(self, department: str) -> bool
    def get_seasonal_adjustment(self, date: str) -> float
```

### 7. 自适应阈值学习器 (adaptive_threshold_learner.py)

**职责**：从历史异常事件中学习，优化告警阈值。

**核心功能**：
- 异常事件标注数据管理
- 阈值学习算法
- 暴发事件检测
- 自适应基线更新

**关键接口**：
```python
class AdaptiveThresholdLearner:
    def learn_from_events(self, events: List[OutbreakEvent]) -> LearnedThresholds
    def predict_threshold(self, department: str, date: str) -> float
    def update_baseline(self, confirmed_outbreak: OutbreakEvent) -> None
```

### 8. 日志模块 (logger.py)

**职责**：统一日志系统，记录检测过程、告警触发、API 调用等关键事件。

**核心功能**：
- 多级别日志（DEBUG/INFO/WARNING/ERROR）
- 日志文件输出
- 日志轮转（log rotation）
- 结构化日志格式

### 9. 持久化模块 (persistence.py)

**职责**：将检测结果、告警历史、基线数据存储到 SQLite 数据库。

**核心功能**：
- SQLite 数据库 schema 管理
- 检测结果存储/查询
- 告警历史存储/查询
- 基线数据存储/导入/导出

**数据库表结构**：
```sql
detection_results: id, date, department, js_divergence, ewma_value, alert_level, created_at
alert_history: id, date, department, alert_level, message, keywords, created_at
baseline_data: id, department, baseline_window, baseline_vector, created_at, updated_at
outbreak_events: id, start_date, end_date, department, severity, confirmed, created_at
```

### 10. 推送通知服务 (push_notifier.ts)

**职责**：将告警推送到企业微信、钉钉、飞书等通讯工具。

**核心功能**：
- 多平台推送适配器
- 告警消息格式化
- 配置管理
- 测试推送

## Web API 路由结构

```
/api/
├── drift/
│   ├── detect          POST   漂移检测
│   └── batch           POST   批量检测
├── alert/
│   ├── history         GET    告警历史查询
│   ├── webhook         POST   Webhook 配置
│   └── push            POST   手动触发推送
├── baseline/
│   ├── update          POST   更新基线
│   ├── reset           POST   重置基线
│   └── status          GET    基线状态
├── health              GET    健康检查
├── scheduler/
│   └── status          GET    定时任务状态
└── push/
    ├── config          GET/PUT 推送配置
    └── test            POST     测试推送
```

## 数据流

```
1. 数据输入
   ├── 模拟数据生成 (data_simulator.py)
   ├── CSV/JSON 文件导入 (API)
   └── 实时数据流 (Webhook)

2. 数据处理
   ├── 分词 (tokenizer.py)
   ├── 向量化 (vectorizer.py)
   └── 漂移检测 (drift_detector.py)

3. 异常检测
   ├── EWMA 控制图 (ewma_engine.py)
   ├── 阈值判断 (adaptive_threshold_learner.py)
   └── 告警生成 (alert_engine.py)

4. 输出
   ├── CLI 彩色输出 (cli.py)
   ├── Web API JSON 响应
   ├── Web 可视化 (dashboard.html)
   ├── 报告生成 (reportGenerator.ts)
   └── 推送通知 (push_notifier.ts)
```

## 配置管理

### Python 核心引擎配置 (config.py 或 .env)

```python
# 基线配置
BASELINE_WINDOW = 30  # 基线天数
SEASONAL_ADJUSTMENT = True  # 季节性调整

# EWMA 配置
EWMA_LAMBDA = 0.3  # 平滑系数
EWMA_K = 3.0  # 控制限系数

# 告警配置
ALERT_THRESHOLD = 0.15  # 告警阈值
WHITELIST_DEPARTMENTS = ["体检科", "行政科室"]  # 白名单科室
```

### Node.js Web API 配置 (.env)

```bash
PORT=3000
NODE_ENV=production
API_AUTH_ENABLED=false
API_KEYS=your-secret-api-key-here
RATE_LIMIT_WINDOW_MS=60000
RATE_LIMIT_MAX_REQUESTS=100
CORS_ORIGIN=*
```

## 扩展性设计

### 模块独立性

各核心模块（分词、向量化、漂移检测、EWMA、告警）相互独立，通过明确定义的接口通信，便于单独测试和替换。

### 插件式推送

推送通知服务采用适配器模式，支持企业微信、钉钉、飞书等多个平台，便于扩展新渠道。

### 配置驱动

通过环境变量和配置文件管理配置，支持不同环境（开发、测试、生产）的差异化配置。

## 性能优化

### 向量化批处理

使用 NumPy 向量化操作替代 Python 循环，提升大规模数据处理性能。

### 并行计算

使用 `concurrent.futures.ProcessPoolExecutor` 实现科室粒度漂移检测的并行计算。

### 缓存机制

引入 `VectorizedTokenizationCache` 缓存层，避免重复计算，缓存加速比约 3.5x。

## 安全性

### API 认证

可选 API Key 认证，通过 `X-API-Key` Header 传递。

### 请求限流

使用 `express-rate-limit` 实现请求频率限制，防止滥用。

### 数据脱敏

所有模拟数据均经过脱敏处理，不包含真实患者隐私信息。

## 目录结构

```
infection-semantic-drift-sentry/
├── buymeacoffee.png              # 打赏图片
├── .gitignore                    # Git 忽略配置
├── .env.example                  # 环境变量模板
├── README.md                     # 项目说明
├── ARCHITECTURE.md               # 本文件
├── CONTRIBUTING.md              # 贡献指南
├── DEPLOYMENT.md                # 部署文档
├── requirements.txt              # Python 依赖
├── package.json                  # Node.js 依赖
├── tsconfig.json                 # TypeScript 配置
├── Dockerfile.python             # Python 引擎 Docker 配置
├── Dockerfile.node               # Node.js Web API Docker 配置
├── docker-compose.yml            # Docker Compose 配置
├── openapi.yaml                  # OpenAPI 规范文档
├── data/                         # 数据目录
│   ├── sample_clinic_data.json   # 示例数据
│   └── sample_clinic_data.csv   # 示例数据
├── templates/                    # Web 模板目录
│   └── dashboard.html            # 可视化看板页面
├── src/
│   ├── python/                   # Python 核心引擎
│   │   ├── data_simulator.py    # 数据模拟层
│   │   ├── tokenizer.py         # 中文分词模块
│   │   ├── vectorizer.py         # 向量化模块
│   │   ├── drift_detector.py     # JS-divergence 检测
│   │   ├── ewma_engine.py        # EWMA 控制图
│   │   ├── alert_engine.py       # 告警规则引擎
│   │   ├── adaptive_threshold_learner.py  # 自适应阈值学习
│   │   ├── api_wrapper.py       # API 封装
│   │   ├── api_server.py        # Python HTTP 服务器
│   │   ├── persistence.py        # 数据持久化
│   │   ├── logger.py            # 日志模块
│   │   └── cli.py               # CLI 主程序
│   ├── web_api/                  # Node.js Web API
│   │   ├── index.ts             # Express 服务入口
│   │   ├── types.ts             # TypeScript 类型定义
│   │   ├── scheduler.ts         # 定时任务
│   │   ├── routes/              # 路由模块
│   │   │   ├── drift.ts         # 漂移检测路由
│   │   │   ├── baseline.ts      # 基线管理路由
│   │   │   ├── alerts.ts        # 告警路由
│   │   │   ├── push.ts          # 推送路由
│   │   │   └── scheduler.ts     # 定时任务路由
│   │   ├── middleware/           # 中间件
│   │   │   ├── auth.ts          # 认证中间件
│   │   │   ├── validation.ts    # 校验中间件
│   │   │   └── rateLimiter.ts   # 限流中间件
│   │   └── services/             # 服务模块
│   │       └── push_notifier.ts # 推送通知服务
│   └── cli/                      # Node.js CLI 工具
│       ├── index.ts             # CLI 工具入口
│       └── reportGenerator.ts   # 报告生成器
└── tests/                        # 测试目录
    ├── test_tokenizer.py
    ├── test_vectorizer.py
    ├── test_drift_detector.py
    ├── test_ewma_engine.py
    ├── test_alert_engine.py
    ├── test_integration.py
    ├── test_e2e.py
    └── test_*.ts                # TypeScript 测试
```
