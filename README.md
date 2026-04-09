# 门诊主诉语义漂移院感先行预警系统

## 项目概述

**infection-semantic-drift-sentry** 是一款面向医院院感科的信息化预警工具。系统通过检测门诊主诉词频分布的语义漂移，在院感确诊数据产生之前发出早期预警信号，帮助院感科实现「先兆发现、关口前移」。

## 核心功能

- **语义漂移检测**：使用 Jensen-Shannon Divergence 算法检测每日主诉词频分布与历史基线的偏离程度
- **EWMA 控制图**：建立历史基线，监控时序信号的异常波动，自动标记异常点
- **分级告警**：根据偏离程度触发分级告警（正常/关注/警告/紧急）
- **科室粒度分析**：支持按科室分别计算漂移，实现科室级精细化监控
- **季节性基线调整**：支持流感季与非流感季差异化基线配置

## 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Web 可视化看板                          │
│              (ECharts 实时展示 控制图/分布/告警)              │
└─────────────────────────────────────────────────────────────┘
                              ▲
                              │ HTTP REST API
                              │
┌─────────────────────────────────────────────────────────────┐
│              TypeScript/Node.js Web API 服务                  │
│              (Express + TypeScript)                          │
└─────────────────────────────────────────────────────────────┘
                              ▲
                              │ 子进程调用
                              │
┌─────────────────────────────────────────────────────────────┐
│                 Python 核心引擎                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐     │
│  │数据适配层│→│分词向量化 │→│JS-Drift  │→│EWMA控制图│     │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘     │
│                                          ↓                  │
│                                   ┌──────────┐               │
│                                   │告警规则  │               │
│                                   └──────────┘               │
└─────────────────────────────────────────────────────────────┘
```

## 目录结构

```
infection-semantic-drift-sentry/
├── buymeacoffee.png          # 打赏图片
├── .gitignore                # Git 忽略配置
├── README.md                 # 本文件
├── requirements.txt          # Python 依赖
├── package.json              # Node.js 依赖
├── tsconfig.json             # TypeScript 配置
├── data/                     # 数据目录（含示例数据）
├── templates/                 # Web 模板目录
│   └── dashboard.html        # 可视化看板页面
└── src/
    ├── python/               # Python 核心引擎
    │   ├── data_simulator.py # 数据模拟层
    │   ├── tokenizer.py      # 中文分词模块
    │   ├── vectorizer.py     # 向量化模块
    │   ├── drift_detector.py # JS-divergence 检测
    │   ├── ewma_engine.py    # EWMA 控制图
    │   ├── alert_engine.py   # 告警规则引擎
    │   ├── api_wrapper.py    # API 封装
    │   └── cli.py            # CLI 主程序
    ├── web_api/              # Node.js Web API
    │   └── index.ts          # Express 服务入口
    └── cli/                  # Node.js CLI 工具
        └── index.ts          # CLI 工具入口
```

## 快速开始

### Python 核心引擎

```bash
# 安装依赖
pip install -r requirements.txt

# 生成模拟数据
python -m src.python.data_simulator --output data/sample_data.csv

# 运行漂移检测（CLI 模式）
python -m src.python.cli --data data/sample_data.csv --baseline-days 30 --alert-threshold 0.15
```

### Web API 服务

```bash
# 安装 Node.js 依赖
npm install

# 启动 Web API 服务
npm run start:web-api

# Web API 地址：http://localhost:3000
```

### Web 可视化看板

直接打开 `templates/dashboard.html`，或通过 Web API 服务访问。

### Node.js CLI 工具

```bash
# 批量处理模式
npm run build
node dist/cli/index.js --batch --data data/sample_data.csv

# 实时监控模式
node dist/cli/index.js --watch --interval 3600
```

## 核心算法说明

### Jensen-Shannon Divergence (JS-Divergence)

JS-Divergence 是 KL-Divergence 的对称化版本，取值范围为 [0, 1]：

```
JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
其中 M = 0.5 * (P + Q)
```

值越大表示两个分布差异越大，即主诉语义漂移越显著。

### EWMA 控制图

指数加权移动平均控制图，对近期数据赋予更高权重：

```
EWMA_t = λ * x_t + (1 - λ) * EWMA_{t-1}
其中 λ = 0.3（默认）
```

当 |EWMA_t - μ| > k * σ 时触发告警。

## 适用场景

- 院感科日常监测：发现发热/腹泻/皮疹等主诉异常聚集
- 流感季预警：建立季节性基线，及时发现流感样病例异常波动
- 科室绩效考核：按科室粒度分析，支持科主任横向对比
- 等级评审准备：提供历史基线数据和告警台账

## 项目类型

- 实用工具 + 自动化脚本 + 研究实验项目

## 详细安装说明

### 环境要求

- Python 3.8+
- Node.js 14+ (推荐 18 LTS)
- npm 或 yarn

### Python 环境安装

```bash
# 克隆项目
git clone https://github.com/your-repo/infection-semantic-drift-sentry.git
cd infection-semantic-drift-sentry

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装 Python 依赖
pip install -r requirements.txt

# 验证 Python 依赖
python -c "import jieba, numpy, pandas, scipy; print('依赖安装成功')"
```

### Node.js 环境安装

```bash
# 安装 Node.js 依赖
npm install

# 编译 TypeScript
npm run build

# 验证编译结果
ls dist/
```

### Docker 安装（可选）

```bash
# 构建并启动所有服务
docker-compose up -d

# 查看服务状态
docker-compose ps

# 查看日志
docker-compose logs -f
```

## 详细使用示例

### 方式一：Python CLI 直接运行

```bash
# 1. 生成模拟数据
python -m src.python.data_simulator --output data/sample_data.csv --days 90

# 2. 运行漂移检测
python -m src.python.cli \
  --data data/sample_data.csv \
  --baseline-days 30 \
  --alert-threshold 0.15 \
  --lambda 0.3

# 3. 导出告警报告（CSV 格式）
python -m src.python.cli \
  --data data/sample_data.csv \
  --baseline-days 30 \
  --output data/alerts_report.csv \
  --format csv

# 4. 导出告警报告（JSON 格式）
python -m src.python.cli \
  --data data/sample_data.csv \
  --baseline-days 30 \
  --output data/alerts_report.json \
  --format json
```

### 方式二：Node.js CLI 工具

```bash
# 启动 Web API 服务（终端 1）
npm run start:web-api

# 终端 2：批量处理模式
node dist/cli/index.js --batch --data data/sample_data.csv --baseline-days 30

# 终端 2：实时监控模式（每小时检测一次）
node dist/cli/index.js --watch --interval 3600 --api-url http://localhost:3000

# 终端 2：指定输出文件
node dist/cli/index.js --batch --data data/sample_data.csv --output ./alerts.csv --format csv
```

### 方式三：Web 可视化看板

```bash
# 1. 启动 Web API 服务
npm run start:web-api &

# 2. 直接打开浏览器访问
# - 看板：http://localhost:3000/templates/dashboard.html
# - API 文档：http://localhost:3000/api-docs

# 3. 或通过 Docker 运行
docker-compose up -d
# 访问 http://localhost:3000/templates/dashboard.html
```

### 漂移注入测试

系统支持生成带有「注入漂移」的测试数据，用于验证算法灵敏度：

```bash
# 生成渐进式漂移数据
python -m src.python.data_simulator \
  --output data/drift_gradual.csv \
  --days 90 \
  --drift-type gradual \
  --drift-keyword "不明原因发热"

# 生成突发式漂移数据
python -m src.python.data_simulator \
  --output data/drift_sudden.csv \
  --days 90 \
  --drift-type sudden \
  --drift-keyword "聚集性腹泻"

# 生成季节性漂移数据
python -m src.python.data_simulator \
  --output data/drift_seasonal.csv \
  --days 180 \
  --drift-type seasonal
```

## API 文档

### 基础信息

- 基础 URL：`http://localhost:3000`
- 认证方式：API Key（通过 `X-API-Key` header 传递）
- 响应格式：JSON

### API Key 配置

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入您的 API Key
API_KEY=your_secret_api_key_here
```

### 端点列表

#### 1. 漂移检测

```
POST /api/drift/detect
```

**请求体：**

```json
{
  "date": "2024-01-15",
  "department": "儿科",
  "chief_complaints": [
    {"text": "发热3天", "count": 45},
    {"text": "咳嗽2天", "count": 32},
    {"text": "腹泻1天", "count": 18}
  ]
}
```

**响应：**

```json
{
  "date": "2024-01-15",
  "department": "儿科",
  "js_divergence": 0.087,
  "ewma_value": 0.065,
  "alert_level": "warning",
  "is_anomaly": true,
  "baseline_window": 30
}
```

#### 2. 告警历史查询

```
GET /api/alert/history?start_date=2024-01-01&end_date=2024-01-31&department=儿科
```

**响应：**

```json
{
  "total": 12,
  "alerts": [
    {
      "id": "alert_20240115_001",
      "date": "2024-01-15",
      "department": "儿科",
      "alert_level": "warning",
      "js_divergence": 0.087,
      "ewma_value": 0.065,
      "keywords": ["发热", "咳嗽"],
      "message": "儿科主诉分布出现显著漂移，EWMA值0.065超过UCL(0.05)"
    }
  ]
}
```

#### 3. 更新基线

```
POST /api/baseline/update
```

**请求体：**

```json
{
  "department": "儿科",
  "baseline_days": 30,
  "seasonal_adjustment": true
}
```

**响应：**

```json
{
  "status": "success",
  "message": "基线已更新",
  "new_baseline_window": 30,
  "updated_at": "2024-01-15T10:30:00Z"
}
```

#### 4. 重置基线

```
POST /api/baseline/reset
```

**请求体：**

```json
{
  "department": "儿科"
}
```

**响应：**

```json
{
  "status": "success",
  "message": "儿科基线已重置为默认值"
}
```

#### 5. 健康检查

```
GET /api/health
```

**响应：**

```json
{
  "status": "healthy",
  "python_engine": "available",
  "last_detection": "2024-01-15T10:00:00Z",
  "baseline_status": "active",
  "uptime_seconds": 86400
}
```

### 错误码

| 错误码 | 说明 |
|--------|------|
| 400 | 请求参数错误 |
| 401 | API Key 无效或缺失 |
| 429 | 请求频率超限 |
| 500 | 服务器内部错误 |
| 503 | Python 引擎不可用 |

## 常见问题 FAQ

### Q1: 漂移检测的阈值如何调整？

默认告警阈值为 0.15，可通过以下方式调整：

```bash
# CLI 模式
python -m src.python.cli --data data/sample_data.csv --alert-threshold 0.2

# Web API 模式（请求体中指定）
POST /api/drift/detect
{
  "alert_threshold": 0.2,
  ...
}
```

**阈值参考：**
- 0.10-0.15：敏感模式，适合早期预警
- 0.15-0.20：平衡模式，适合日常监测
- 0.20-0.30：宽松模式，减少误报

### Q2: 如何处理「无主诉文本」的科室？

系统支持白名单机制，在 `alert_engine.py` 中配置：

```python
WHITELIST_DEPARTMENTS = ["体检科", "行政科室"]
```

### Q3: 如何判断是真实漂移还是数据噪声？

1. **观察持续时间**：连续3天以上告警更可能是真实漂移
2. **多指标验证**：对比 JS-divergence 和 EWMA 两条曲线
3. **科室关联分析**：多科室同时告警更可能是真实事件
4. **关键词聚类**：检查高亮关键词是否符合院感特征

### Q4: 历史基线数据丢失了怎么办？

```bash
# 重置基线为默认值
POST /api/baseline/reset
{
  "department": "儿科"
}

# 使用模拟数据重新生成基线
python -m src.python.data_simulator --output data/baseline_seed.csv --days 90
```

### Q5: Docker 容器启动失败？

```bash
# 检查 Docker 是否运行
docker --version

# 清理并重新构建
docker-compose down
docker-compose build --no-cache
docker-compose up -d

# 查看详细日志
docker-compose logs -f python-engine
docker-compose logs -f web-api
```

### Q6: 如何导出历史告警数据？

```bash
# 方式一：CLI 导出
node dist/cli/index.js --batch --output alerts_2024.csv --format csv

# 方式二：API 导出
curl -X GET "http://localhost:3000/api/alert/history?start_date=2024-01-01&end_date=2024-03-31" \
  -H "X-API-Key: your_key" \
  -o alerts.json
```

### Q7: 支持多语言主诉吗？

支持简体中文、繁体中文、英文医疗术语。系统内置常见医疗用语缩写扩展：

```python
# 自动扩展示例
"高烧" → "发热"
"拉肚子" → "腹泻"
"Fever" → "发热"
```

### Q8: 如何进行系统集成（推送告警到其他系统）？

系统支持 Webhook 告警推送，配置 `webhook_url` 后，告警会自动推送：

```bash
# 配置 Webhook
export WEBHOOK_URL="https://your-system.com/webhook"

# 或通过 API 设置
POST /api/alert/webhook
{
  "url": "https://your-system.com/webhook",
  "events": ["warning", "critical"]
}
```

## 相关文档

- [架构说明](ARCHITECTURE.md) - 系统架构、模块设计、数据流详解
- [部署文档](DEPLOYMENT.md) - Docker 部署、手动部署、反向代理配置
- [贡献指南](CONTRIBUTING.md) - 代码规范、提交规范、测试规范、PR 流程
- [API 文档](openapi.yaml) - OpenAPI 3.0 规范的完整 API 参考

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8qaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
