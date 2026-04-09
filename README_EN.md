# Infection Semantic Drift Sentry - Outpatient Chief Complaint Early Warning System

## Project Overview

**infection-semantic-drift-sentry** is an information technology early warning tool for hospital infection control departments. The system detects semantic drift in outpatient chief complaint word frequency distributions and emits early warning signals before confirmed infection data is available, helping the infection control department achieve "proactive discovery and forward positioning."

## Core Features

- **Semantic Drift Detection**: Uses Jensen-Shannon Divergence algorithm to detect deviation of daily chief complaint word frequency distribution from historical baseline
- **EWMA Control Chart**: Establishes historical baseline, monitors abnormal fluctuations in time-series signals, and automatically marks anomalous points
- **Tiered Alerts**: Triggers tiered alerts (Normal/Attention/Warning/Critical) based on deviation level
- **Department-Level Analysis**: Supports calculating drift by department separately, enabling fine-grained department-level monitoring
- **Seasonal Baseline Adjustment**: Supports differentiated baseline configuration for flu season vs. non-flu season

## Technical Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Web Dashboard                          │
│              (ECharts real-time display of                  │
│               control charts/distributions/alerts)         │
└─────────────────────────────────────────────────────────────┘
                              ▲
                              │ HTTP REST API
                              │
┌─────────────────────────────────────────────────────────────┐
│              TypeScript/Node.js Web API Service              │
│              (Express + TypeScript)                          │
└─────────────────────────────────────────────────────────────┘
                              ▲
                              │ Subprocess Invocation
                              │
┌─────────────────────────────────────────────────────────────┐
│                 Python Core Engine                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐     │
│  │Data Adapt│→│Tokenize &│→│JS-Drift  │→│EWMA Ctrl │     │
│  │Layer     │  │Vectorize │  │Detector  │  │Chart     │     │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘     │
│                                          ↓                  │
│                                   ┌──────────┐               │
│                                   │Alert     │               │
│                                   │Rules     │               │
│                                   └──────────┘               │
└─────────────────────────────────────────────────────────────┘
```

## Directory Structure

```
infection-semantic-drift-sentry/
├── buymeacoffee.png          # Donation image
├── .gitignore                # Git ignore configuration
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── package.json              # Node.js dependencies
├── tsconfig.json             # TypeScript configuration
├── data/                     # Data directory (includes sample data)
├── templates/                 # Web templates directory
│   └── dashboard.html        # Visualization dashboard page
└── src/
    ├── python/               # Python core engine
    │   ├── data_simulator.py # Data simulation layer
    │   ├── tokenizer.py      # Chinese word segmentation module
    │   ├── vectorizer.py     # Vectorization module
    │   ├── drift_detector.py # JS-divergence detection
    │   ├── ewma_engine.py    # EWMA control chart
    │   ├── alert_engine.py   # Alert rules engine
    │   ├── api_wrapper.py    # API wrapper
    │   └── cli.py            # CLI main program
    ├── web_api/              # Node.js Web API
    │   └── index.ts          # Express service entry
    └── cli/                  # Node.js CLI tool
        └── index.ts          # CLI tool entry
```

## Quick Start

### Python Core Engine

```bash
# Install dependencies
pip install -r requirements.txt

# Generate sample data
python -m src.python.data_simulator --output data/sample_data.csv

# Run drift detection (CLI mode)
python -m src.python.cli --data data/sample_data.csv --baseline-days 30 --alert-threshold 0.15
```

### Web API Service

```bash
# Install Node.js dependencies
npm install

# Start Web API service
npm run start:web-api

# Web API address: http://localhost:3000
```

### Web Visualization Dashboard

Open `templates/dashboard.html` directly, or access via Web API service.

### Node.js CLI Tool

```bash
# Batch processing mode
npm run build
node dist/cli/index.js --batch --data data/sample_data.csv

# Real-time monitoring mode
node dist/cli/index.js --watch --interval 3600
```

## Core Algorithm Description

### Jensen-Shannon Divergence (JS-Divergence)

JS-Divergence is a symmetrized version of KL-Divergence, with a value range of [0, 1]:

```
JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
where M = 0.5 * (P + Q)
```

A larger value indicates greater difference between the two distributions, meaning more significant chief complaint semantic drift.

### EWMA Control Chart

Exponentially Weighted Moving Average control chart gives higher weight to recent data:

```
EWMA_t = λ * x_t + (1 - λ) * EWMA_{t-1}
where λ = 0.3 (default)
```

An alert is triggered when |EWMA_t - μ| > k * σ.

## Use Cases

- Infection Control Department Daily Monitoring: Detect abnormal clustering of chief complaints such as fever/diarrhea/rash
- Flu Season Early Warning: Establish seasonal baselines to timely detect unusual fluctuations in influenza-like cases
- Department Performance Assessment: Department-level analysis supports horizontal comparison by department directors
- Grade Review Preparation: Provide historical baseline data and alert logs

## Project Type

- Practical Tool + Automation Script + Research Experiment Project

## Detailed Installation Instructions

### Environment Requirements

- Python 3.8+
- Node.js 14+ (18 LTS recommended)
- npm or yarn

### Python Environment Installation

```bash
# Clone the project
git clone https://github.com/your-repo/infection-semantic-drift-sentry.git
cd infection-semantic-drift-sentry

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\Scripts\activate  # Windows

# Install Python dependencies
pip install -r requirements.txt

# Verify Python dependencies
python -c "import jieba, numpy, pandas, scipy; print('Dependencies installed successfully')"
```

### Node.js Environment Installation

```bash
# Install Node.js dependencies
npm install

# Compile TypeScript
npm run build

# Verify compilation results
ls dist/
```

### Docker Installation (Optional)

```bash
# Build and start all services
docker-compose up -d

# View service status
docker-compose ps

# View logs
docker-compose logs -f
```

## Detailed Usage Examples

### Method 1: Python CLI Direct Run

```bash
# 1. Generate sample data
python -m src.python.data_simulator --output data/sample_data.csv --days 90

# 2. Run drift detection
python -m src.python.cli \
  --data data/sample_data.csv \
  --baseline-days 30 \
  --alert-threshold 0.15 \
  --lambda 0.3

# 3. Export alert report (CSV format)
python -m src.python.cli \
  --data data/sample_data.csv \
  --baseline-days 30 \
  --output data/alerts_report.csv \
  --format csv

# 4. Export alert report (JSON format)
python -m src.python.cli \
  --data data/sample_data.csv \
  --baseline-days 30 \
  --output data/alerts_report.json \
  --format json
```

### Method 2: Node.js CLI Tool

```bash
# Start Web API service (terminal 1)
npm run start:web-api

# Terminal 2: Batch processing mode
node dist/cli/index.js --batch --data data/sample_data.csv --baseline-days 30

# Terminal 2: Real-time monitoring mode (check once per hour)
node dist/cli/index.js --watch --interval 3600 --api-url http://localhost:3000

# Terminal 2: Specify output file
node dist/cli/index.js --batch --data data/sample_data.csv --output ./alerts.csv --format csv
```

### Method 3: Web Visualization Dashboard

```bash
# 1. Start Web API service
npm run start:web-api &

# 2. Open browser directly
# - Dashboard: http://localhost:3000/templates/dashboard.html
# - API Docs: http://localhost:3000/api-docs

# 3. Or run via Docker
docker-compose up -d
# Access http://localhost:3000/templates/dashboard.html
```

### Drift Injection Testing

The system supports generating test data with "injected drift" to verify algorithm sensitivity:

```bash
# Generate gradual drift data
python -m src.python.data_simulator \
  --output data/drift_gradual.csv \
  --days 90 \
  --drift-type gradual \
  --drift-keyword "不明原因发热"

# Generate sudden drift data
python -m src.python.data_simulator \
  --output data/drift_sudden.csv \
  --days 90 \
  --drift-type sudden \
  --drift-keyword "聚集性腹泻"

# Generate seasonal drift data
python -m src.python.data_simulator \
  --output data/drift_seasonal.csv \
  --days 180 \
  --drift-type seasonal
```

## API Documentation

### Basic Information

- Base URL: `http://localhost:3000`
- Authentication: API Key (via `X-API-Key` header)
- Response Format: JSON

### API Key Configuration

```bash
# Copy environment variable template
cp .env.example .env

# Edit .env file, enter your API Key
API_KEY=your_secret_api_key_here
```

### Endpoint List

#### 1. Drift Detection

```
POST /api/drift/detect
```

**Request Body:**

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

**Response:**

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

#### 2. Alert History Query

```
GET /api/alert/history?start_date=2024-01-01&end_date=2024-01-31&department=儿科
```

**Response:**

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

#### 3. Update Baseline

```
POST /api/baseline/update
```

**Request Body:**

```json
{
  "department": "儿科",
  "baseline_days": 30,
  "seasonal_adjustment": true
}
```

**Response:**

```json
{
  "status": "success",
  "message": "基线已更新",
  "new_baseline_window": 30,
  "updated_at": "2024-01-15T10:30:00Z"
}
```

#### 4. Reset Baseline

```
POST /api/baseline/reset
```

**Request Body:**

```json
{
  "department": "儿科"
}
```

**Response:**

```json
{
  "status": "success",
  "message": "儿科基线已重置为默认值"
}
```

#### 5. Health Check

```
GET /api/health
```

**Response:**

```json
{
  "status": "healthy",
  "python_engine": "available",
  "last_detection": "2024-01-15T10:00:00Z",
  "baseline_status": "active",
  "uptime_seconds": 86400
}
```

### Error Codes

| Error Code | Description |
|------------|-------------|
| 400 | Invalid request parameters |
| 401 | Invalid or missing API Key |
| 429 | Request rate limit exceeded |
| 500 | Internal server error |
| 503 | Python engine unavailable |

## FAQ

### Q1: How to adjust drift detection threshold?

Default alert threshold is 0.15, adjustable via:

```bash
# CLI mode
python -m src.python.cli --data data/sample_data.csv --alert-threshold 0.2

# Web API mode (specified in request body)
POST /api/drift/detect
{
  "alert_threshold": 0.2,
  ...
}
```

**Threshold Reference:**
- 0.10-0.15: Sensitive mode, suitable for early warning
- 0.15-0.20: Balanced mode, suitable for daily monitoring
- 0.20-0.30: Relaxed mode, reduces false positives

### Q2: How to handle departments with "no chief complaint text"?

The system supports whitelist mechanism, configured in `alert_engine.py`:

```python
WHITELIST_DEPARTMENTS = ["体检科", "行政科室"]
```

### Q3: How to distinguish real drift from data noise?

1. **Observe duration**: Alerts lasting 3+ consecutive days are more likely real drift
2. **Multi-indicator validation**: Compare JS-divergence and EWMA curves
3. **Department correlation analysis**: Alerts across multiple departments simultaneously are more likely real events
4. **Keyword clustering**: Check if highlighted keywords match infection control characteristics

### Q4: What if historical baseline data is lost?

```bash
# Reset baseline to default values
POST /api/baseline/reset
{
  "department": "儿科"
}

# Regenerate baseline using sample data
python -m src.python.data_simulator --output data/baseline_seed.csv --days 90
```

### Q5: Docker container fails to start?

```bash
# Check if Docker is running
docker --version

# Clean and rebuild
docker-compose down
docker-compose build --no-cache
docker-compose up -d

# View detailed logs
docker-compose logs -f python-engine
docker-compose logs -f web-api
```

### Q6: How to export historical alert data?

```bash
# Method 1: CLI export
node dist/cli/index.js --batch --output alerts_2024.csv --format csv

# Method 2: API export
curl -X GET "http://localhost:3000/api/alert/history?start_date=2024-01-01&end_date=2024-03-31" \
  -H "X-API-Key: your_key" \
  -o alerts.json
```

### Q7: Does it support multi-language chief complaints?

Supports Simplified Chinese, Traditional Chinese, and English medical terms. The system has built-in common medical abbreviation expansions:

```python
# Auto-expansion examples
"高烧" → "发热"
"拉肚子" → "腹泻"
"Fever" → "发热"
```

### Q8: How to integrate with other systems (push alerts to external systems)?

The system supports Webhook alert push. After configuring `webhook_url`, alerts will be pushed automatically:

```bash
# Configure Webhook
export WEBHOOK_URL="https://your-system.com/webhook"

# Or set via API
POST /api/alert/webhook
{
  "url": "https://your-system.com/webhook",
  "events": ["warning", "critical"]
}
```

## Related Documentation

- [Architecture Documentation](ARCHITECTURE.md) - System architecture, module design, data flow details
- [Deployment Documentation](DEPLOYMENT.md) - Docker deployment, manual deployment, reverse proxy configuration
- [Contributing Guide](CONTRIBUTING.md) - Code standards, commit standards, test standards, PR process
- [API Documentation](openapi.yaml) - Complete API reference in OpenAPI 3.0 specification

## License

MIT License
