# 贡献指南

感谢您对门诊主诉语义漂移院感先行预警系统的关注！我们欢迎各种形式的贡献，包括但不限于代码优化、功能扩展、文档完善、Bug 修复等。

## 目录

- [行为准则](#行为准则)
- [快速开始](#快速开始)
- [开发环境设置](#开发环境设置)
- [开发流程](#开发流程)
- [代码规范](#代码规范)
- [提交规范](#提交规范)
- [测试规范](#测试规范)
- [文档规范](#文档规范)
- [Pull Request 流程](#pull-request-流程)
- [问题反馈](#问题反馈)

---

## 行为准则

我们期望所有贡献者都能遵守以下行为准则：

- **尊重**：尊重他人的观点和贡献
- **包容**：欢迎不同背景和经验水平的参与者
- **专业**：保持专业和友好的交流态度
- **建设性**：提供建设性的反馈和批评

任何违反这些准则的行为都将被严肃处理。

---

## 快速开始

```bash
# 1. Fork 项目
# 点击 GitHub 页面右上角的 "Fork" 按钮

# 2. 克隆您 Fork 的仓库
git clone https://github.com/your-username/infection-semantic-drift-sentry.git
cd infection-semantic-drift-sentry

# 3. 添加上游仓库
git remote add upstream https://github.com/original-owner/infection-semantic-drift-sentry.git

# 4. 创建功能分支
git checkout -b feature/your-feature-name
```

---

## 开发环境设置

### 前置要求

- Python 3.8+
- Node.js 18 LTS+
- Docker 和 Docker Compose（可选，用于容器化开发）

### Python 开发环境

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 安装开发依赖
pip install pytest pytest-cov pytest-asyncio black flake8 mypy

# 验证安装
python -c "import jieba, numpy, pandas, scipy; print('OK')"
```

### Node.js 开发环境

```bash
# 安装依赖
npm install

# 安装开发依赖
npm install -D @types/node @types/express typescript ts-node jest @types/jest ts-jest

# 编译 TypeScript
npm run build

# 验证编译
ls dist/
```

### 使用 Docker 开发

```bash
# 启动开发模式（挂载源码，修改自动重载）
docker-compose --profile dev up -d

# 查看日志
docker-compose logs -f web-api-dev
```

---

## 开发流程

### 1. 创建分支

```bash
# 基于 main 分支创建新分支
git checkout main
git pull upstream main
git checkout -b feature/your-feature-name
# 或
git checkout -b fix/issue-description
```

### 2. 开发与测试

```bash
# 开发过程中运行测试
npm run test        # Node.js 测试
pytest              # Python 测试

# 单文件测试
pytest tests/test_tokenizer.py -v
npm run test -- src/cli/index.ts

# 带覆盖率测试
pytest --cov=src/python --cov-report=html
npm run test:coverage
```

### 3. 代码格式化

```bash
# Python 代码格式化
black src/python/
flake8 src/python/

# TypeScript 代码格式化
npm run lint
npm run format
```

### 4. 提交代码

```bash
# 查看修改
git status
git diff

# 暂存文件
git add src/python/tokenizer.py
git add tests/test_tokenizer.py

# 提交
git commit -m "feat: add custom dictionary support to tokenizer"
```

### 5. 推送与创建 PR

```bash
# 推送分支
git push origin feature/your-feature-name

# 在 GitHub 上创建 Pull Request
```

---

## 代码规范

### Python 代码规范

遵循 [PEP 8](https://pep8.org/) 规范，并使用以下工具：

| 工具 | 用途 | 配置 |
|------|------|------|
| black | 代码格式化 | pyproject.toml |
| flake8 | 代码检查 | .flake8 |
| mypy | 类型检查 | mypy.ini |
| pytest | 单元测试 | pytest.ini |

**关键规范**：

```python
# 使用类型注解
def compute_js_divergence(
    current: np.ndarray,
    baseline: np.ndarray,
    lambda_: float = 0.3
) -> float:
    """计算 Jensen-Shannon 散度。

    Args:
        current: 当前分布
        baseline: 基线分布
        lambda_: 平滑参数

    Returns:
        JS 散度值，范围 [0, 1]

    Raises:
        ValueError: 当分布长度不一致时
    """
    if len(current) != len(baseline):
        raise ValueError("分布长度必须一致")
    ...
```

- 类名使用 `CapWords` 格式
- 函数名使用 `snake_case` 格式
- 常量使用 `UPPER_SNAKE_CASE` 格式
- 导入语句按标准库、第三方库、本地导入分组
- 每行不超过 120 字符
- 使用 docstring 文档化公共 API

### TypeScript 代码规范

遵循 TypeScript 官方规范，并使用 ESLint + Prettier：

**关键规范**：

```typescript
// 使用接口定义数据结构
interface DriftDetectRequest {
  date: string;
  department?: string;
  chief_complaints: ChiefComplaint[];
  alert_threshold?: number;
}

// 使用类型别名简化复杂类型
type AlertLevel = 'normal' | 'concern' | 'warning' | 'critical';

// 优先使用 const 而非 let
const DEFAULT_THRESHOLD = 0.15;

// 显式返回类型
async function detectDrift(
  request: DriftDetectRequest
): Promise<DriftDetectResponse> {
  // implementation
}
```

- 使用 PascalCase 命名接口和类型
- 使用 camelCase 命名变量和函数
- 使用 PascalCase 命名枚举
- 优先使用 `interface` 而非 `type` 定义对象结构
- 使用 `async/await` 而非 Promise 链式调用

---

## 提交规范

### 提交信息格式

```
<type>(<scope>): <subject>

<body>

<footer>
```

### Type 类型

| 类型 | 说明 |
|------|------|
| feat | 新功能 |
| fix | Bug 修复 |
| docs | 文档更新 |
| style | 代码格式（不影响功能） |
| refactor | 重构（不是新功能也不是修复） |
| perf | 性能优化 |
| test | 测试相关 |
| build | 构建或依赖更新 |
| ci | CI 配置更新 |
| chore | 其他杂项 |

### Scope 范围

| 范围 | 说明 |
|------|------|
| tokenizer | 分词模块 |
| vectorizer | 向量化模块 |
| drift-detector | 漂移检测模块 |
| ewma | EWMA 控制图模块 |
| alert | 告警引擎 |
| api | Web API |
| cli | CLI 工具 |
| dashboard | 可视化看板 |
| docs | 文档 |

### 示例

```
feat(tokenizer): 支持自定义医疗词典

扩展分词器支持加载自定义医疗词典，提升专科主诉解析准确率。

- 添加 custom_dict_path 参数
- 支持 jieba.load() 动态加载词典
- 添加词典热重载机制

Closes #123
```

```
fix(ewma): 修复边界条件下控制限计算错误

当历史数据不足时，EWMA 控制限计算出现 NaN。
现改用滚动窗口计算，确保至少需要 10 个数据点。

Fixes #456
```

---

## 测试规范

### 测试覆盖率要求

| 模块 | 最低覆盖率 |
|------|-----------|
| tokenizer | 80% |
| vectorizer | 80% |
| drift_detector | 80% |
| ewma_engine | 80% |
| alert_engine | 75% |
| API 路由 | 70% |

### Python 测试

```bash
# 运行所有测试
pytest

# 运行指定模块测试
pytest tests/test_tokenizer.py -v

# 运行带覆盖率的测试
pytest --cov=src/python --cov-report=html --cov-report=term

# 生成 XML 覆盖率报告（CI/CD 使用）
pytest --cov=src/python --cov-report=xml
```

```python
# tests/test_ewma_engine.py
import pytest
import numpy as np
from src.python.ewma_engine import EWMAController

class TestEWMAController:
    """EWMA 控制图测试"""

    def setup_method(self):
        """每个测试方法前执行"""
        self.controller = EWMAController(lambda_=0.3, k=3.0)

    def test_compute_ewma(self):
        """测试 EWMA 计算"""
        result = self.controller.compute_ewma(0.5)
        assert isinstance(result, float)
        assert 0 <= result <= 1

    def test_control_limits(self):
        """测试控制限计算"""
        ucl, lcl, cl = self.controller.update_control_limits()
        assert ucl > cl > lcl
        assert ucl <= 1
        assert lcl >= 0

    def test_check_anomaly_normal(self):
        """测试正常值不触发告警"""
        self.controller.compute_ewma(0.1)
        assert not self.controller.check_anomaly(0.1)

    def test_check_anomaly_high(self):
        """测试异常高值触发告警"""
        for _ in range(50):
            self.controller.compute_ewma(0.05)
        assert self.controller.check_anomaly(0.9)
```

### TypeScript 测试

```bash
# 运行所有测试
npm run test

# 运行带覆盖率的测试
npm run test:coverage

# 运行指定文件测试
npm run test -- src/cli/reportGenerator.test.ts
```

```typescript
// src/cli/reportGenerator.test.ts
import { ReportGenerator } from '../reportGenerator';

describe('ReportGenerator', () => {
  let generator: ReportGenerator;

  beforeEach(() => {
    generator = new ReportGenerator({
      outputDir: '/tmp',
      format: 'markdown'
    });
  });

  describe('generateDailyReport', () => {
    it('should generate report with correct structure', async () => {
      const alerts = [
        { date: '2024-01-15', department: '儿科', alert_level: 'warning' }
      ];
      const report = await generator.generateDailyReport(alerts);

      expect(report).toContain('# 每日告警报告');
      expect(report).toContain('2024-01-15');
      expect(report).toContain('儿科');
    });
  });
});
```

---

## 文档规范

### 代码文档

- 所有公共 API 必须包含 docstring（JSDoc / Python docstring）
- 复杂算法必须包含数学公式说明
- 配置参数必须说明默认值和取值范围

### README 文档

README.md 应包含：

- 项目简介（一句话描述）
- 核心功能列表
- 快速开始指南
- 主要技术栈
- 架构图（可选）
- License

### API 文档

使用 OpenAPI 3.0 规范编写 API 文档（openapi.yaml）：

- 所有端点必须包含 summary 和 description
- 请求参数必须说明类型和必填性
- 响应必须包含示例
- 错误码必须说明处理方式

---

## Pull Request 流程

### 1. 创建 PR 前

- [ ] 代码通过所有测试
- [ ] 代码覆盖率不低于要求
- [ ] 代码通过 lint 检查
- [ ] 文档已更新（如有必要）
- [ ] 提交信息符合规范

### 2. PR 描述模板

```markdown
## 描述
简要说明本次修改的内容和目的。

## 改动类型
- [ ] 新功能 (feat)
- [ ] Bug 修复 (fix)
- [ ] 文档更新 (docs)
- [ ] 代码重构 (refactor)
- [ ] 性能优化 (perf)
- [ ] 测试相关 (test)

## 影响范围
说明本次修改影响的模块或功能。

## 测试情况
- [ ] 单元测试通过
- [ ] 集成测试通过
- [ ] 手动测试通过（如适用）

## 截图或日志
如有 UI 改动或关键日志，提供截图或日志片段。
```

### 3. Review 流程

1. 至少一名维护者 Review
2. 所有 CI 检查通过
3. 无冲突（需 rebase 或 merge main）
4. 必要时添加说明或回应 Review 意见

### 4. 合并后

- 删除源分支
- 更新相关文档（如有必要）
- 如有版本标签，更新 CHANGELOG

---

## 问题反馈

### Bug 报告

请使用 GitHub Issues 报告 Bug，并包含以下信息：

- 问题描述
- 复现步骤
- 预期行为
- 实际行为
- 环境信息（Python 版本、Node.js 版本、操作系统等）
- 相关日志或截图

### 功能请求

请使用 GitHub Issues 提交功能请求，并包含以下信息：

- 功能描述
- 使用场景
- 可能的实现方案（可选）
- 替代方案（可选）

---

## 许可证

通过贡献代码，您同意您的贡献将遵循 MIT 许可证。
