# 部署文档 - 门诊主述语义漂移院感先行预警系统

## 目录

- [环境要求](#环境要求)
- [Docker 部署（推荐）](#docker-部署推荐)
- [手动部署](#手动部署)
  - [Python 核心引擎部署](#python-核心引擎部署)
  - [Node.js Web API 部署](#nodejs-web-api-部署)
- [反向代理配置](#反向代理配置)
- [环境变量配置](#环境变量配置)
- [验证部署](#验证部署)
- [运维指南](#运维指南)
- [故障排查](#故障排查)

---

## 环境要求

### 最低要求

| 组件 | 要求 |
|------|------|
| CPU | 2 核 |
| 内存 | 4 GB |
| 磁盘 | 10 GB |
| Docker | 20.10+ |
| Docker Compose | 2.0+ |

### 推荐配置

| 组件 | 要求 |
|------|------|
| CPU | 4 核+ |
| 内存 | 8 GB+ |
| 磁盘 | 20 GB+ |
| Docker | 24.0+ |
| Docker Compose | 2.20+ |

### 软件依赖

- Python 3.8+
- Node.js 18 LTS+
- npm 9+ 或 yarn 1.22+
- Docker 20.10+
- Docker Compose 2.0+

---

## Docker 部署（推荐）

### 快速部署

```bash
# 1. 克隆项目
git clone https://github.com/your-repo/infection-semantic-drift-sentry.git
cd infection-semantic-drift-sentry

# 2. 复制环境变量模板
cp .env.example .env

# 3. 启动所有服务
docker-compose up -d

# 4. 查看服务状态
docker-compose ps

# 5. 查看日志
docker-compose logs -f
```

### 访问服务

| 服务 | 地址 |
|------|------|
| Web API | http://localhost:3000 |
| Web 可视化看板 | http://localhost:3000/templates/dashboard.html |
| 健康检查 | http://localhost:3000/api/health |

### 启用开发模式

```bash
# 启动开发模式（挂载源码，修改代码自动重载）
docker-compose --profile dev up -d

# 访问开发服务器
# Web API: http://localhost:3000
```

### 停止服务

```bash
# 停止所有服务
docker-compose down

# 停止服务并删除数据卷
docker-compose down -v
```

### 构建镜像

```bash
# 仅构建 Python 引擎镜像
docker-compose build python-engine

# 仅构建 Web API 镜像
docker-compose build web-api

# 无缓存重新构建
docker-compose build --no-cache
```

### 常用命令

```bash
# 重启服务
docker-compose restart

# 查看服务状态
docker-compose ps

# 查看日志
docker-compose logs -f python-engine
docker-compose logs -f web-api

# 进入容器
docker exec -it infection-sentry-api /bin/sh
docker exec -it infection-sentry-python /bin/bash
```

---

## 手动部署

### Python 核心引擎部署

#### 1. 创建目录结构

```bash
mkdir -p /opt/infection-sentry/{data,logs,src/python}
```

#### 2. 安装 Python 依赖

```bash
# 创建虚拟环境
python3 -m venv /opt/infection-sentry/venv
source /opt/infection-sentry/venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

#### 3. 配置环境变量

```bash
cat > /opt/infection-sentry/.env << EOF
# Python Engine Configuration
BASELINE_WINDOW=30
EWMA_LAMBDA=0.3
EWMA_K=3.0
ALERT_THRESHOLD=0.15
LOG_LEVEL=INFO
EOF
```

#### 4. 测试运行

```bash
# 生成模拟数据
cd /opt/infection-sentry
source venv/bin/activate
python -m src.python.data_simulator --output data/test_data.csv --days 30

# 运行漂移检测
python -m src.python.cli --data data/test_data.csv --baseline-days 30
```

### Node.js Web API 部署

#### 1. 安装 Node.js 依赖

```bash
cd /opt/infection-sentry
npm install
```

#### 2. 配置环境变量

```bash
cat > /opt/infection-sentry/.env << EOF
# API Server
PORT=3000
NODE_ENV=production

# Authentication
API_AUTH_ENABLED=false
API_KEYS=your-secret-api-key-here-minimum-32-chars

# Rate Limiting
RATE_LIMIT_WINDOW_MS=60000
RATE_LIMIT_MAX_REQUESTS=100

# CORS
CORS_ORIGIN=*

# Python Engine Path
PYTHON_ENGINE_PATH=/opt/infection-sentry/src/python
EOF
```

#### 3. 构建 TypeScript

```bash
npm run build
```

#### 4. 使用 systemd 管理服务

```bash
# 创建服务文件
cat > /etc/systemd/system/infection-sentry-api.service << EOF
[Unit]
Description=Infection Semantic Drift Sentry Web API
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/infection-sentry
Environment=NODE_ENV=production
EnvironmentFile=/opt/infection-sentry/.env
ExecStart=/opt/infection-sentry/venv/bin/node /opt/infection-sentry/dist/web_api/index.js
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# 重新加载 systemd
systemctl daemon-reload

# 启动服务
systemctl start infection-sentry-api

# 设置开机自启
systemctl enable infection-sentry-api

# 查看服务状态
systemctl status infection-sentry-api
```

---

## 反向代理配置

### Nginx 配置

```nginx
# /etc/nginx/sites-available/infection-sentry

server {
    listen 80;
    server_name your-domain.com;

    # 重定向到 HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name your-domain.com;

    # SSL 证书
    ssl_certificate /path/to/certificate.crt;
    ssl_certificate_key /path/to/private.key;

    # SSL 配置
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256:ECDHE-ECDSA-AES256-GCM-SHA384:ECDHE-RSA-AES256-GCM-SHA384;
    ssl_prefer_server_ciphers on;

    # Gzip 压缩
    gzip on;
    gzip_types text/plain application/json application/javascript text/css;

    # API 请求
    location /api/ {
        proxy_pass http://127.0.0.1:3000/api/;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_cache_bypass $http_upgrade;

        # 超时配置
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }

    # 静态文件（看板）
    location /templates/ {
        alias /opt/infection-sentry/templates/;
        expires 1d;
        add_header Cache-Control "public, immutable";
    }

    # 数据文件（需要认证）
    location /data/ {
        alias /opt/infection-sentry/data/;
        internal;
    }

    # 健康检查（无需认证）
    location /api/health {
        proxy_pass http://127.0.0.1:3000/api/health;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
    }
}
```

### Apache 配置

```apache
# /etc/apache2/sites-available/infection-sentry.conf

<VirtualHost *:443>
    ServerName your-domain.com

    SSLEngine on
    SSLCertificateFile /path/to/certificate.crt
    SSLCertificateKeyFile /path/to/private.key

    ProxyPreserveHost On
    ProxyPass /api/ http://127.0.0.1:3000/api/
    ProxyPassReverse /api/ http://127.0.0.1:3000/api/

    <Location /api/>
        Require all granted
    </Location>

    Alias /templates/ /opt/infection-sentry/templates/
    <Directory /opt/infection-sentry/templates/>
        Require all granted
    </Directory>
</VirtualHost>
```

---

## 环境变量配置

### Python 核心引擎 (.env)

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `BASELINE_WINDOW` | 30 | 基线天数 |
| `EWMA_LAMBDA` | 0.3 | EWMA 平滑系数 |
| `EWMA_K` | 3.0 | 控制限系数 |
| `ALERT_THRESHOLD` | 0.15 | 告警阈值 |
| `WHITELIST_DEPARTMENTS` | [] | 白名单科室 |
| `SEASONAL_ADJUSTMENT` | true | 季节性调整 |
| `LOG_LEVEL` | INFO | 日志级别 |
| `LOG_FILE` | logs/app.log | 日志文件路径 |

### Node.js Web API (.env)

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `PORT` | 3000 | 服务端口 |
| `NODE_ENV` | development | 运行环境 |
| `API_AUTH_ENABLED` | false | 是否启用 API 认证 |
| `API_KEYS` | - | API Key 列表（逗号分隔） |
| `API_KEY_HEADER` | X-API-Key | API Key Header 名称 |
| `RATE_LIMIT_WINDOW_MS` | 60000 | 限流时间窗口（毫秒） |
| `RATE_LIMIT_MAX_REQUESTS` | 100 | 时间窗口内最大请求数 |
| `CORS_ORIGIN` | * | CORS 允许的源 |
| `PYTHON_ENGINE_PATH` | - | Python 引擎路径 |

### Docker Compose (.env)

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `PORT` | 3000 | 映射端口 |
| `CORS_ORIGIN` | * | CORS 允许的源 |
| `API_AUTH_ENABLED` | false | 是否启用 API 认证 |
| `API_KEYS` | your-secret-api-key-here-minimum-32-chars | API Key |
| `API_KEY_HEADER` | X-API-Key | API Key Header |
| `RATE_LIMIT_WINDOW_MS` | 60000 | 限流时间窗口 |
| `RATE_LIMIT_MAX_REQUESTS` | 100 | 最大请求数 |

---

## 验证部署

### 1. 健康检查

```bash
curl http://localhost:3000/api/health
```

预期响应：
```json
{
  "status": "healthy",
  "python_engine": "available",
  "data_source_connection": "connected",
  "baseline_status": "active",
  "last_detection_time": "2024-01-15T10:00:00Z",
  "uptime_seconds": 86400
}
```

### 2. 漂移检测测试

```bash
curl -X POST http://localhost:3000/api/drift/detect \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2024-01-15",
    "department": "儿科",
    "chief_complaints": [
      {"text": "发热3天", "count": 45},
      {"text": "咳嗽2天", "count": 32}
    ]
  }'
```

### 3. 告警历史查询

```bash
curl "http://localhost:3000/api/alert/history?start_date=2024-01-01&end_date=2024-01-31"
```

### 4. Web 可视化看板

在浏览器中访问：
- http://localhost:3000/templates/dashboard.html

---

## 运维指南

### 日志管理

```bash
# 查看 Python 引擎日志
docker-compose logs -f python-engine

# 查看 Web API 日志
docker-compose logs -f web-api

# 日志轮转配置（Docker）
# 在 docker-compose.yml 中配置 logging 选项
logging:
  driver: "json-file"
  options:
    max-size: "10m"
    max-file: "3"
```

### 数据备份

```bash
# 备份 SQLite 数据库
docker exec infection-sentry-python cp /app/data/drift_sentry.db /app/data/backup_$(date +%Y%m%d).db

# 导出数据库到主机
docker cp infection-sentry-python:/app/data/backup_20240115.db ./backup.db
```

### 性能监控

```bash
# 查看容器资源使用
docker stats

# 查看容器详细信息
docker inspect infection-sentry-api
```

### 更新部署

```bash
# 拉取最新代码
git pull origin main

# 重新构建镜像
docker-compose build --no-cache

# 重启服务
docker-compose up -d
```

---

## 故障排查

### 服务启动失败

```bash
# 1. 检查 Docker 是否运行
docker --version
docker-compose --version

# 2. 查看详细日志
docker-compose logs -f

# 3. 检查端口占用
netstat -tlnp | grep 3000

# 4. 检查防火墙
firewall-cmd --list-ports
```

### Python 引擎不可用

```bash
# 1. 进入容器检查
docker exec -it infection-sentry-python /bin/bash

# 2. 测试 Python 模块
python -c "import sys; sys.path.insert(0, 'src/python'); from api_wrapper import get_engine; print('OK')"

# 3. 检查依赖
pip list
```

### Web API 无法连接 Python 引擎

```bash
# 1. 检查 Python 引擎是否健康
docker-compose ps python-engine

# 2. 检查健康检查
docker inspect infection-sentry-python | grep -A 10 Health

# 3. 手动测试子进程调用
docker exec infection-sentry-api node -e "
const { spawn } = require('child_process');
const proc = spawn('python', ['-c', 'print(1+1)']);
proc.stdout.on('data', (d) => console.log(d.toString()));
"
```

### 数据库错误

```bash
# 1. 检查数据库文件
docker exec infection-sentry-python ls -la /app/data/

# 2. 修复数据库
docker exec infection-sentry-python python -c "
import sqlite3
conn = sqlite3.connect('/app/data/drift_sentry.db')
conn.execute('PRAGMA integrity_check')
print(conn.execute('SELECT name FROM sqlite_master WHERE type=\"table\"').fetchall())
"

# 3. 重建数据库（如需）
docker exec infection-sentry-python rm /app/data/drift_sentry.db
# 重启服务会自动创建新数据库
docker-compose restart
```

### 推送通知失败

```bash
# 1. 测试 Webhook 配置
curl -X POST http://localhost:3000/api/push/test \
  -H "Content-Type: application/json" \
  -d '{"channel": "dingtalk"}'

# 2. 检查 Webhook URL 是否正确
# 企业微信：https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxx
# 钉钉：https://oapi.dingtalk.com/robot/send?access_token=xxx
# 飞书：https://open.feishu.cn/open-apis/bot/v2/hook/xxx
```

---

## 安全建议

1. **启用 API 认证**：在生产环境中设置 `API_AUTH_ENABLED=true` 并配置强 API Key
2. **限制 CORS 源**：生产环境中将 `CORS_ORIGIN` 设置为具体域名
3. **使用 HTTPS**：通过反向代理配置 SSL/TLS 证书
4. **定期备份数据**：配置自动备份脚本
5. **监控日志**：配置日志告警，及时发现异常访问
6. **最小权限原则**：Docker 容器使用只读文件系统和最小特权用户
