/**
 * CLI Tool for Infection Semantic Drift Sentry
 * 门诊主诉语义漂移院感先行预警系统 - CLI 工具
 *
 * 支持批量处理和实时监控模式
 */

import { Command } from 'commander';
import axios, { AxiosInstance, AxiosError } from 'axios';
import * as fs from 'fs';
import * as path from 'path';
import { ClinicRecord, DriftDetectRequest, DriftDetectResponse, AlertHistoryResponse, AlertLevel } from '../web_api/types';

// ANSI color codes for terminal output
const colors = {
  reset: '\x1b[0m',
  bright: '\x1b[1m',
  dim: '\x1b[2m',
  red: '\x1b[31m',
  green: '\x1b[32m',
  yellow: '\x1b[33m',
  blue: '\x1b[34m',
  magenta: '\x1b[35m',
  cyan: '\x1b[36m',
  white: '\x1b[37m',
  bgRed: '\x1b[41m',
  bgGreen: '\x1b[42m',
  bgYellow: '\x1b[43m',
  bgBlue: '\x1b[44m',
};

const alertColors: Record<AlertLevel, string> = {
  normal: colors.green,
  concern: colors.yellow,
  warning: colors.red,
  urgent: colors.bgRed + colors.white,
};

/**
 * API Client for drift detection service
 */
class DriftSentryClient {
  private api: AxiosInstance;
  private baseUrl: string;

  constructor(baseUrl: string = 'http://localhost:3000') {
    this.baseUrl = baseUrl;
    this.api = axios.create({
      baseURL: baseUrl,
      timeout: 30000,
      headers: {
        'Content-Type': 'application/json',
      },
    });
  }

  /**
   * Check if the API service is available
   */
  async healthCheck(): Promise<boolean> {
    try {
      const response = await this.api.get('/api/health');
      return response.data.status === 'healthy';
    } catch {
      return false;
    }
  }

  /**
   * Upload clinic records and detect drift
   */
  async detectDrift(request: DriftDetectRequest): Promise<DriftDetectResponse> {
    try {
      const response = await this.api.post<DriftDetectResponse>('/api/drift/detect', request);
      return response.data;
    } catch (error) {
      throw this.handleError(error, '检测漂移失败');
    }
  }

  /**
   * Get alert history
   */
  async getAlertHistory(params?: {
    department?: string;
    level?: AlertLevel;
    limit?: number;
    start_date?: string;
    end_date?: string;
  }): Promise<AlertHistoryResponse> {
    try {
      const response = await this.api.get<AlertHistoryResponse>('/api/alert/history', { params });
      return response.data;
    } catch (error) {
      throw this.handleError(error, '获取告警历史失败');
    }
  }

  /**
   * Handle API errors
   */
  private handleError(error: unknown, defaultMessage: string): Error {
    if (axios.isAxiosError(error)) {
      const axiosError = error as AxiosError;
      if (axiosError.response) {
        return new Error(`${defaultMessage}: ${axiosError.response.status} ${JSON.stringify(axiosError.response.data)}`);
      } else if (axiosError.request) {
        return new Error(`${defaultMessage}: 无法连接到服务器 ${this.baseUrl}`);
      }
    }
    return new Error(`${defaultMessage}: ${error instanceof Error ? error.message : String(error)}`);
  }
}

/**
 * Load clinic records from file
 */
function loadClinicRecords(filePath: string): ClinicRecord[] {
  const ext = path.extname(filePath).toLowerCase();
  const content = fs.readFileSync(filePath, 'utf-8');

  if (ext === '.json') {
    const data = JSON.parse(content);
    return Array.isArray(data) ? data : data.records || [];
  } else if (ext === '.csv') {
    // Simple CSV parser for clinic data
    const lines = content.trim().split('\n');
    if (lines.length < 2) return [];

    const headers = lines[0].split(',').map(h => h.trim());
    const records: ClinicRecord[] = [];

    for (let i = 1; i < lines.length; i++) {
      const values = lines[i].split(',').map(v => v.trim());
      const record: any = {};
      headers.forEach((header, idx) => {
        record[header] = values[idx] || '';
      });
      records.push(record as ClinicRecord);
    }
    return records;
  }

  throw new Error(`不支持的文件格式: ${ext}，请使用 .json 或 .csv 格式`);
}

/**
 * Format alert level with color
 */
function formatAlertLevel(level: AlertLevel): string {
  const color = alertColors[level];
  const labels: Record<AlertLevel, string> = {
    normal: '正常',
    concern: '关注',
    warning: '警告',
    urgent: '紧急',
  };
  return `${color}${labels[level]}${colors.reset}`;
}

/**
 * Print drift detection results to console
 */
function printDriftResults(result: DriftDetectResponse): void {
  console.log('\n' + colors.bright + colors.cyan + '═'.repeat(60) + colors.reset);
  console.log(colors.bright + '  漂移检测结果' + colors.reset);
  console.log(colors.cyan + '═'.repeat(60) + colors.reset);

  // Statistics
  console.log('\n【统计摘要】');
  console.log(`  总告警数: ${result.results.length}`);
  console.log(`  词表大小: ${result.vocabulary_size}`);
  console.log(`  基线天数: ${result.baseline_days}`);

  const stats = result.statistics;
  console.log('\n【告警等级分布】');
  console.log(`  ${formatAlertLevel('normal')} 正常: ${stats.by_level.normal}`);
  console.log(`  ${formatAlertLevel('concern')} 关注: ${stats.by_level.concern}`);
  console.log(`  ${formatAlertLevel('warning')} 警告: ${stats.by_level.warning}`);
  console.log(`  ${formatAlertLevel('urgent')} 紧急: ${stats.by_level.urgent}`);
  console.log(`  当前季节: ${stats.current_season === 'flu_season' ? '流感季' : '非流感季'}`);

  // Individual results
  if (result.results.length > 0) {
    console.log('\n' + colors.bright + '\n【详细结果】' + colors.reset);

    for (const item of result.results) {
      const color = alertColors[item.alert_level];
      console.log(`\n  ${colors.bright}${item.date}${colors.reset} | ${formatAlertLevel(item.alert_level)} | ${item.department}`);
      console.log(`    JS-divergence: ${color}${item.js_divergence.toFixed(4)}${colors.reset}`);
      console.log(`    EWMA: ${item.ewma_value.toFixed(4)} (UCL: ${item.ewma_ucl}, LCL: ${item.ewma_lcl})`);
      console.log(`    记录数: ${item.record_count}`);

      if (item.top_terms.length > 0) {
        console.log(`    高频词: ${item.top_terms.join(', ')}`);
      }

      console.log(`    ${item.alert_message}`);
    }
  }

  console.log('\n' + colors.cyan + '═'.repeat(60) + colors.reset + '\n');
}

/**
 * Print alert history to console
 */
function printAlertHistory(history: AlertHistoryResponse): void {
  console.log('\n' + colors.bright + colors.cyan + '═'.repeat(60) + colors.reset);
  console.log(colors.bright + '  告警历史' + colors.reset);
  console.log(colors.cyan + '═'.repeat(60) + colors.reset);

  console.log(`\n总共 ${history.total} 条告警记录`);

  if (history.alerts.length > 0) {
    for (const alert of history.alerts) {
      console.log(`\n  ${colors.bright}${alert.date}${colors.reset} | ${formatAlertLevel(alert.alert_level)} | ${alert.department}`);
      console.log(`    JS-divergence: ${alert.js_divergence.toFixed(4)}, EWMA: ${alert.ewma_value.toFixed(4)}`);
      console.log(`    ${alert.message}`);
    }
  }

  console.log('\n' + colors.cyan + '═'.repeat(60) + colors.reset + '\n');
}

/**
 * Export results to HTML format with styles
 */
function exportToHtml(result: DriftDetectResponse, outputPath: string): void {
  const alertLevelLabels: Record<string, string> = {
    normal: '正常',
    concern: '关注',
    warning: '警告',
    urgent: '紧急',
  };

  const alertLevelColors: Record<string, string> = {
    normal: '#28a745',
    concern: '#ffc107',
    warning: '#fd7e14',
    urgent: '#dc3545',
  };

  const html = `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>门诊主诉语义漂移检测报告</title>
  <style>
    * {
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: #f5f5f5;
      padding: 20px;
      color: #333;
    }
    .container {
      max-width: 1200px;
      margin: 0 auto;
      background: white;
      border-radius: 8px;
      box-shadow: 0 2px 8px rgba(0,0,0,0.1);
      overflow: hidden;
    }
    .header {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white;
      padding: 30px;
      text-align: center;
    }
    .header h1 {
      font-size: 24px;
      margin-bottom: 10px;
    }
    .header p {
      opacity: 0.9;
      font-size: 14px;
    }
    .stats {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 20px;
      padding: 30px;
      background: #f8f9fa;
      border-bottom: 1px solid #eee;
    }
    .stat-card {
      background: white;
      padding: 20px;
      border-radius: 8px;
      text-align: center;
      box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .stat-value {
      font-size: 28px;
      font-weight: bold;
      color: #667eea;
    }
    .stat-label {
      font-size: 14px;
      color: #666;
      margin-top: 5px;
    }
    .alert-summary {
      display: flex;
      justify-content: center;
      gap: 15px;
      padding: 20px 30px;
      background: white;
      border-bottom: 1px solid #eee;
    }
    .alert-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 16px;
      border-radius: 20px;
      font-size: 14px;
      font-weight: 500;
    }
    .alert-badge-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
    }
    .section {
      padding: 30px;
    }
    .section-title {
      font-size: 18px;
      font-weight: 600;
      margin-bottom: 20px;
      padding-bottom: 10px;
      border-bottom: 2px solid #667eea;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th {
      background: #f8f9fa;
      padding: 12px 8px;
      text-align: left;
      font-weight: 600;
      border-bottom: 2px solid #dee2e6;
    }
    td {
      padding: 12px 8px;
      border-bottom: 1px solid #eee;
    }
    tr:hover {
      background: #f8f9fa;
    }
    .alert-cell {
      display: inline-block;
      padding: 4px 12px;
      border-radius: 12px;
      font-size: 12px;
      font-weight: 500;
      color: white;
    }
    .terms-cell {
      max-width: 200px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .footer {
      padding: 20px;
      text-align: center;
      color: #999;
      font-size: 12px;
      background: #f8f9fa;
      border-top: 1px solid #eee;
    }
    @media (max-width: 768px) {
      .stats {
        grid-template-columns: 1fr 1fr;
      }
      table {
        font-size: 12px;
      }
      th, td {
        padding: 8px 4px;
      }
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>门诊主诉语义漂移检测报告</h1>
      <p>生成时间: ${new Date().toLocaleString('zh-CN')}</p>
    </div>

    <div class="stats">
      <div class="stat-card">
        <div class="stat-value">${result.results.length}</div>
        <div class="stat-label">检测记录数</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${result.vocabulary_size}</div>
        <div class="stat-label">词表大小</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${result.baseline_days}</div>
        <div class="stat-label">基线天数</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${result.statistics.current_season === 'flu_season' ? '流感季' : '非流感季'}</div>
        <div class="stat-label">当前季节</div>
      </div>
    </div>

    <div class="alert-summary">
      ${['normal', 'concern', 'warning', 'urgent'].map(level => `
        <span class="alert-badge">
          <span class="alert-badge-dot" style="background: ${alertLevelColors[level]}"></span>
          ${alertLevelLabels[level]}: ${result.statistics.by_level[level as keyof typeof result.statistics.by_level]}
        </span>
      `).join('')}
    </div>

    <div class="section">
      <h2 class="section-title">详细检测结果</h2>
      <table>
        <thead>
          <tr>
            <th>日期</th>
            <th>科室</th>
            <th>告警等级</th>
            <th>JS散度</th>
            <th>EWMA值</th>
            <th>控制限(UCL/LCL)</th>
            <th>漂移等级</th>
            <th>记录数</th>
            <th>高频词</th>
          </tr>
        </thead>
        <tbody>
          ${result.results.map(item => `
            <tr>
              <td>${item.date}</td>
              <td>${item.department}</td>
              <td><span class="alert-cell" style="background: ${alertLevelColors[item.alert_level]}">${alertLevelLabels[item.alert_level]}</span></td>
              <td>${item.js_divergence.toFixed(4)}</td>
              <td>${item.ewma_value.toFixed(4)}</td>
              <td>${item.ewma_ucl.toFixed(4)} / ${item.ewma_lcl.toFixed(4)}</td>
              <td>${item.drift_level}</td>
              <td>${item.record_count}</td>
              <td class="terms-cell" title="${item.top_terms.join(', ')}">${item.top_terms.slice(0, 3).join(', ')}${item.top_terms.length > 3 ? '...' : ''}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    </div>

    <div class="footer">
      <p>门诊主诉语义漂移院感先行预警系统 | Infection Semantic Drift Sentry</p>
    </div>
  </div>
</body>
</html>`;

  fs.writeFileSync(outputPath, html, 'utf-8');
}

/**
 * Watch mode - poll for new alerts with enhanced real-time display
 */
async function watchMode(client: DriftSentryClient, intervalMs: number = 60000, enableSound: boolean = false): Promise<void> {
  // Clear screen and set cursor to home position
  const clearScreen = '\x1b[2J';
  const cursorHome = '\x1b[H';
  const hideCursor = '\x1b[?25l';
  const showCursor = '\x1b[?25h';

  // Save cursor position
  const saveCursor = '\x1b[s';
  const restoreCursor = '\x1b[u';

  console.log(clearScreen + cursorHome);
  console.log(hideCursor);

  console.log(colors.bright + colors.cyan + '╔' + '═'.repeat(58) + '╗' + colors.reset);
  console.log(colors.bright + colors.cyan + '║' + ' 门诊主诉语义漂移院感先行预警系统 - 实时监控 '.padEnd(57) + '║' + colors.reset);
  console.log(colors.cyan + '╚' + '═'.repeat(58) + '╝' + colors.reset);
  console.log();

  console.log(colors.dim + '  监控间隔: ' + (intervalMs / 1000) + ' 秒 | API: ' + client['baseUrl'] + ' | 按 Ctrl+C 退出' + colors.reset);
  console.log(colors.dim + '  ───────────────────────────────────────────────────────────────' + colors.reset);

  let lastAlertCount = 0;
  let alertHistory: AlertHistoryResponse | null = null;
  let isFirstRun = true;
  let connectionError = false;
  let lastUpdateTime = new Date(0);
  let terminalLines = 6; // Track lines printed in header area

  // Status line colors
  const statusColors = {
    connected: colors.green,
    disconnected: colors.red,
    warning: colors.yellow,
  };

  // Function to play beep sound (ASCII bell)
  const playBeep = (): void => {
    if (enableSound) {
      process.stdout.write('\x07');
    }
  };

  // Function to print the status bar
  const printStatusBar = (): void => {
    const now = new Date();
    const timeSinceUpdate = Math.floor((now.getTime() - lastUpdateTime.getTime()) / 1000);
    const timeStr = lastUpdateTime.toLocaleTimeString('zh-CN');

    let statusLine = colors.bright + '  [';
    statusLine += connectionError
      ? statusColors.disconnected + '断开'
      : statusColors.connected + '连接';
    statusLine += colors.reset + '] ';
    statusLine += '最后更新: ' + colors.cyan + timeStr + colors.reset;
    statusLine += ' (' + colors.dim + timeSinceUpdate + '秒前' + colors.reset + ')';
    statusLine += ' | 间隔: ' + colors.dim + (intervalMs / 1000) + '秒' + colors.reset;
    if (enableSound) {
      statusLine += ' | ' + colors.yellow + '声音:开' + colors.reset;
    }

    console.log(saveCursor);
    console.log(colors.dim + '  ───────────────────────────────────────────────────────────────' + colors.reset);
    console.log(statusLine);
    console.log(colors.dim + '  ───────────────────────────────────────────────────────────────' + colors.reset);
    console.log(restoreCursor);
  };

  // Function to print alert summary
  const printAlertSummary = (): void => {
    if (!alertHistory) return;

    const stats = alertHistory.total > 0
      ? { normal: 0, concern: 0, warning: 0, urgent: 0 }
      : { normal: 0, concern: 0, warning: 0, urgent: 0 };

    for (const alert of alertHistory.alerts) {
      stats[alert.alert_level]++;
    }

    console.log(saveCursor);
    console.log();
    console.log(colors.bright + '  告警统计 ' + colors.dim + '(共 ' + alertHistory.total + ' 条)' + colors.reset);
    console.log();

    const summaryItems = [
      { level: 'normal', label: '正常', count: stats.normal, color: colors.green },
      { level: 'concern', label: '关注', count: stats.concern, color: colors.yellow },
      { level: 'warning', label: '警告', count: stats.warning, color: colors.red },
      { level: 'urgent', label: '紧急', count: stats.urgent, color: colors.bgRed + colors.white },
    ];

    for (const item of summaryItems) {
      const barLen = Math.min(item.count, 20);
      const bar = item.count > 0 ? item.color + '█'.repeat(barLen) + colors.reset : colors.dim + '─'.repeat(5) + colors.reset;
      console.log(`  ${item.color}${item.label.padEnd(4)}${colors.reset} ${bar} ${colors.dim}${item.count} 条${colors.reset}`);
    }

    console.log();
    console.log(colors.dim + '  ───────────────────────────────────────────────────────────────' + colors.reset);
    console.log(restoreCursor);
  };

  // Function to print recent alerts in real-time stream
  const printAlertStream = (): void => {
    if (!alertHistory || alertHistory.alerts.length === 0) {
      console.log(saveCursor);
      console.log();
      console.log(colors.dim + '  └─ 暂无告警记录，持续监控中...' + colors.reset);
      console.log(restoreCursor);
      return;
    }

    // Show most recent alerts (newest first, limit to 8)
    const recentAlerts = alertHistory.alerts.slice(0, 8);

    console.log(saveCursor);
    console.log();
    console.log(colors.bright + '  最近告警 ' + colors.dim + '(最新 ' + recentAlerts.length + ' 条)' + colors.reset);
    console.log();

    for (const alert of recentAlerts) {
      const alertTime = new Date(alert.date);
      const timeStr = alertTime.toLocaleTimeString('zh-CN');

      const levelColors: Record<AlertLevel, string> = {
        normal: colors.green,
        concern: colors.yellow,
        warning: colors.red,
        urgent: colors.bgRed + colors.white,
      };

      const levelLabels: Record<AlertLevel, string> = {
        normal: '正常',
        concern: '关注',
        warning: '警告',
        urgent: '紧急',
      };

      const levelColor = levelColors[alert.alert_level];
      const label = levelLabels[alert.alert_level];

      // Print alert line with proper formatting
      let line = `  ${colors.dim}├─${colors.reset} `;
      line += `${colors.bright}${timeStr}${colors.reset} `;
      line += `${levelColor}[${label}]${colors.reset} `;
      line += `${colors.cyan}${alert.department}${colors.reset} `;
      line += `${colors.dim}JS:${alert.js_divergence.toFixed(4)}${colors.reset}`;

      // Truncate long messages
      let message = alert.message || '';
      if (message.length > 30) {
        message = message.substring(0, 27) + '...';
      }
      line += ` ${colors.dim}${message}${colors.reset}`;

      console.log(line);
    }

    if (alertHistory.alerts.length > 8) {
      console.log(colors.dim + '  └─ 还有 ' + (alertHistory.alerts.length - 8) + ' 条更早的记录...' + colors.reset);
    }

    console.log(restoreCursor);
  };

  // Function to print EWMA mini chart
  const printEWMAMiniChart = (): void => {
    if (!alertHistory || alertHistory.alerts.length < 2) {
      console.log(saveCursor);
      console.log();
      console.log(colors.dim + '  └─ EWMA 时序图: 暂无足够数据' + colors.reset);
      console.log(restoreCursor);
      return;
    }

    // Get last 10 alerts with EWMA values
    const recentAlerts = alertHistory.alerts.slice(0, 10).reverse();
    const ewmaValues = recentAlerts.map(a => a.ewma_value);
    const minE = Math.min(...ewmaValues);
    const maxE = Math.max(...ewmaValues);
    const range = maxE - minE || 0.1;

    // Simple ASCII chart
    const chartWidth = 40;
    let chartLine = '  ' + colors.dim + '│' + colors.reset;

    for (const val of ewmaValues) {
      const normalized = (val - minE) / range;
      const height = Math.round(normalized * 8);
      // Use block characters for different heights
      const blocks = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
      chartLine += blocks[height];
    }

    chartLine += colors.dim + '│' + colors.reset;
    chartLine += ' ' + colors.dim + minE.toFixed(3) + ' - ' + maxE.toFixed(3) + colors.reset;

    console.log(saveCursor);
    console.log();
    console.log(colors.bright + '  EWMA 时序 ' + colors.dim + '(最近 10 条)' + colors.reset);
    console.log();
    console.log(chartLine);
    console.log(restoreCursor);
  };

  // Main monitoring loop
  while (true) {
    try {
      const history = await client.getAlertHistory({ limit: 50 });
      alertHistory = history;
      lastUpdateTime = new Date();
      connectionError = false;

      // Home cursor to top
      process.stdout.write(cursorHome);

      // Print header
      console.log(colors.bright + colors.cyan + '╔' + '═'.repeat(58) + '╗' + colors.reset);
      console.log(colors.bright + colors.cyan + '║' + ' 门诊主诉语义漂移院感先行预警系统 - 实时监控 '.padEnd(57) + '║' + colors.reset);
      console.log(colors.cyan + '╚' + '═'.repeat(58) + '╝' + colors.reset);
      console.log();

      printStatusBar();
      printAlertSummary();
      printEWMAMiniChart();
      printAlertStream();

      // Play sound for new urgent alerts
      if (!isFirstRun && history.alerts.length > 0) {
        const newAlerts = history.alerts.slice(0, history.alerts.length - lastAlertCount);
        const hasUrgent = newAlerts.some(a => a.alert_level === 'urgent');
        const hasWarning = newAlerts.some(a => a.alert_level === 'warning');

        if (hasUrgent) {
          // Triple beep for urgent
          playBeep();
          setTimeout(() => playBeep(), 200);
          setTimeout(() => playBeep(), 400);
        } else if (hasWarning) {
          // Single beep for warning
          playBeep();
        }
      }

      lastAlertCount = history.alerts.length;
      isFirstRun = false;

      // Show heartbeat indicator
      process.stdout.write(saveCursor);
      const heartbeatY = terminalLines + 2;
      console.log(colors.dim + '  ───────────────────────────────────────────────────────────────' + colors.reset);
      console.log(colors.green + '  ✓ 监控中...' + colors.reset + ' ' + colors.dim + new Date().toLocaleTimeString() + colors.reset);
      console.log(restoreCursor);

      await new Promise(resolve => setTimeout(resolve, intervalMs));
    } catch (error) {
      connectionError = true;
      console.log(cursorHome);
      console.log(colors.bright + colors.cyan + '╔' + '═'.repeat(58) + '╗' + colors.reset);
      console.log(colors.bright + colors.cyan + '║' + ' 门诊主诉语义漂移院感先行预警系统 - 实时监控 '.padEnd(57) + '║' + colors.reset);
      console.log(colors.cyan + '╚' + '═'.repeat(58) + '╝' + colors.reset);
      console.log();
      console.log(colors.red + '  ✗ 连接错误: ' + (error instanceof Error ? error.message : String(error)) + colors.reset);
      console.log(colors.yellow + '  将在 ' + (intervalMs / 1000) + ' 秒后重试...' + colors.reset);
      console.log(showCursor);
      await new Promise(resolve => setTimeout(resolve, intervalMs));
    }
  }
}

/**
 * Batch mode - process a file and exit
 */
async function batchMode(client: DriftSentryClient, filePath: string, options: {
  department?: string;
  baselineDays?: number;
  alertThreshold?: number;
  windowSize?: number;
  lambda?: number;
  output?: string;
}): Promise<void> {
  console.log(colors.bright + '批量处理模式' + colors.reset);
  console.log(`输入文件: ${filePath}`);

  // Load records
  let records: ClinicRecord[];
  try {
    records = loadClinicRecords(filePath);
    console.log(`加载了 ${records.length} 条记录`);
  } catch (error) {
    console.error(colors.red + `加载文件失败: ${error instanceof Error ? error.message : String(error)}` + colors.reset);
    process.exit(1);
  }

  // Detect drift
  const request: DriftDetectRequest = {
    records,
    department: options.department,
    baseline_days: options.baselineDays || 30,
    alert_threshold: options.alertThreshold || 0.15,
    window_size: options.windowSize || 30,
    lambda: options.lambda || 0.3,
  };

  console.log('正在进行漂移检测...\n');

  try {
    const result = await client.detectDrift(request);
    printDriftResults(result);

    // Save to output file if specified
    if (options.output) {
      const ext = path.extname(options.output).toLowerCase();
      if (ext === '.json') {
        fs.writeFileSync(options.output, JSON.stringify(result, null, 2), 'utf-8');
      } else if (ext === '.csv') {
        // Export results as CSV
        const headers = ['date', 'department', 'js_divergence', 'ewma_value', 'ewma_ucl', 'ewma_lcl', 'is_anomaly', 'alert_level', 'drift_level', 'top_terms', 'record_count'];
        const rows = result.results.map(r => [
          r.date,
          r.department,
          r.js_divergence.toString(),
          r.ewma_value.toString(),
          r.ewma_ucl.toString(),
          r.ewma_lcl.toString(),
          r.is_anomaly.toString(),
          r.alert_level,
          r.drift_level,
          r.top_terms.join(';'),
          r.record_count.toString(),
        ].join(','));
        fs.writeFileSync(options.output, [headers.join(','), ...rows].join('\n'), 'utf-8');
      } else if (ext === '.html') {
        // Export results as HTML with styles
        exportToHtml(result, options.output);
      } else {
        console.warn(colors.yellow + `不支持的输出格式: ${ext}，结果仅显示不保存` + colors.reset);
      }
      console.log(colors.green + `结果已保存到: ${options.output}` + colors.reset);
    }
  } catch (error) {
    console.error(colors.red + `检测失败: ${error instanceof Error ? error.message : String(error)}` + colors.reset);
    process.exit(1);
  }
}

/**
 * Query mode - fetch alert history
 */
async function queryMode(client: DriftSentryClient, options: {
  department?: string;
  level?: AlertLevel;
  limit?: number;
  startDate?: string;
  endDate?: string;
}): Promise<void> {
  console.log(colors.bright + '告警历史查询' + colors.reset);

  try {
    const history = await client.getAlertHistory({
      department: options.department,
      level: options.level,
      limit: options.limit || 100,
      start_date: options.startDate,
      end_date: options.endDate,
    });
    printAlertHistory(history);
  } catch (error) {
    console.error(colors.red + `查询失败: ${error instanceof Error ? error.message : String(error)}` + colors.reset);
    process.exit(1);
  }
}

/**
 * Main CLI entry point
 */
async function main(): Promise<void> {
  const program = new Command();

  program
    .name('drift-sentry')
    .description('门诊主述语义漂移院感先行预警系统 CLI 工具')
    .version('1.0.0')
    .option('-u, --url <url>', 'API 服务地址', 'http://localhost:3000');

  // Batch processing command
  program
    .command('batch <file>')
    .description('批量处理门诊记录文件')
    .option('-d, --department <name>', '限定科室')
    .option('-b, --baseline-days <days>', '基线天数', '30')
    .option('-t, --alert-threshold <threshold>', '告警阈值', '0.15')
    .option('-w, --window-size <size>', '滑动窗口大小', '30')
    .option('-l, --lambda <value>', 'EWMA 平滑因子', '0.3')
    .option('-o, --output <file>', '输出文件路径')
    .action(async (file: string, options: any) => {
      const client = new DriftSentryClient(program.opts().url);

      // Check connection
      const healthy = await client.healthCheck();
      if (!healthy) {
        console.error(colors.red + '错误: 无法连接到 API 服务，请确保服务正在运行' + colors.reset);
        console.error(colors.dim + `尝试连接: ${program.opts().url}` + colors.reset);
        process.exit(1);
      }

      await batchMode(client, file, {
        department: options.department,
        baselineDays: parseInt(options.baselineDays, 10),
        alertThreshold: parseFloat(options.alertThreshold),
        windowSize: parseInt(options.windowSize, 10),
        lambda: parseFloat(options.lambda),
        output: options.output,
      });
    });

  // Watch mode command
  program
    .command('watch')
    .description('实时监控告警')
    .option('-i, --interval <seconds>', '监控间隔（秒）', '60')
    .option('-s, --sound', '启用声音提示（告警时发出蜂鸣）')
    .action(async (options: any) => {
      const client = new DriftSentryClient(program.opts().url);

      // Check connection
      const healthy = await client.healthCheck();
      if (!healthy) {
        console.error(colors.red + '错误: 无法连接到 API 服务，请确保服务正在运行' + colors.reset);
        console.error(colors.dim + `尝试连接: ${program.opts().url}` + colors.reset);
        process.exit(1);
      }

      await watchMode(client, parseInt(options.interval, 10) * 1000, options.sound || false);
    });

  // Query command
  program
    .command('query')
    .description('查询告警历史')
    .option('-d, --department <name>', '限定科室')
    .option('-l, --level <level>', '告警等级', 'all')
    .option('-n, --limit <count>', '返回记录数', '100')
    .option('-s, --start-date <date>', '开始日期 (YYYY-MM-DD)')
    .option('-e, --end-date <date>', '结束日期 (YYYY-MM-DD)')
    .action(async (options: any) => {
      const client = new DriftSentryClient(program.opts().url);

      // Check connection
      const healthy = await client.healthCheck();
      if (!healthy) {
        console.error(colors.red + '错误: 无法连接到 API 服务，请确保服务正在运行' + colors.reset);
        console.error(colors.dim + `尝试连接: ${program.opts().url}` + colors.reset);
        process.exit(1);
      }

      await queryMode(client, {
        department: options.department,
        level: options.level === 'all' ? undefined : options.level as AlertLevel,
        limit: parseInt(options.limit, 10),
        startDate: options.startDate,
        endDate: options.endDate,
      });
    });

  // Health check command
  program
    .command('health')
    .description('检查 API 服务健康状态')
    .action(async () => {
      const client = new DriftSentryClient(program.opts().url);
      const healthy = await client.healthCheck();

      if (healthy) {
        console.log(colors.green + '✓ API 服务正常' + colors.reset);
      } else {
        console.error(colors.red + '✗ API 服务不可用' + colors.reset);
        process.exit(1);
      }
    });

  // Report generation command
  program
    .command('report')
    .description('生成每日/每周告警分析报告 (Markdown 格式)')
    .option('-t, --type <type>', '报告类型: daily 或 weekly', 'daily')
    .option('-d, --date <date>', '报告日期 (YYYY-MM-DD)，用于日报', '')
    .option('-s, --start-date <date>', '开始日期 (YYYY-MM-DD)，用于周报')
    .option('-e, --end-date <date>', '结束日期 (YYYY-MM-DD)，用于周报')
    .option('-o, --output <file>', '输出文件路径 (默认: ./reports/目录下)')
    .option('-dpt, --department <name>', '限定科室')
    .option('-l, --limit <count>', '查询告警数量上限', '500')
    .action(async (options: any) => {
      const client = new DriftSentryClient(program.opts().url);

      // Check connection
      const healthy = await client.healthCheck();
      if (!healthy) {
        console.error(colors.red + '错误: 无法连接到 API 服务，请确保服务正在运行' + colors.reset);
        console.error(colors.dim + `尝试连接: ${program.opts().url}` + colors.reset);
        process.exit(1);
      }

      const reportType = options.type || 'daily';
      const limit = parseInt(options.limit, 10) || 500;

      try {
        if (reportType === 'daily') {
          // Daily report
          const targetDate = options.date || new Date().toISOString().split('T')[0];
          const startDate = targetDate;
          const endDate = targetDate;

          console.log(colors.bright + `生成日报: ${targetDate}` + colors.reset);

          // Fetch alerts for the target date
          const history = await client.getAlertHistory({
            department: options.department,
            start_date: startDate,
            end_date: endDate,
            limit: limit,
          });

          if (history.alerts.length === 0) {
            console.error(colors.yellow + `警告: ${targetDate} 暂无告警数据` + colors.reset);
          }

          // Import report generator
          const {
            generateDailyReport,
            calculateTopDepartments,
            groupAlertsByDate,
            calculateTrend,
            saveReport,
          } = require('./reportGenerator');

          // Calculate comparison with previous day
          const prevDate = new Date(targetDate);
          prevDate.setDate(prevDate.getDate() - 1);
          const prevDateStr = prevDate.toISOString().split('T')[0];

          const prevHistory = await client.getAlertHistory({
            department: options.department,
            start_date: prevDateStr,
            end_date: prevDateStr,
            limit: limit,
          });

          const comparisonWithYesterday = {
            total: history.total - prevHistory.total,
            change: history.total - prevHistory.total,
          };

          // Prepare report data
          const dailyData = {
            date: targetDate,
            alerts: history.alerts,
            statistics: history.statistics,
            topDepartments: calculateTopDepartments(history.alerts, 10),
            trend: calculateTrend(groupAlertsByDate(history.alerts)),
            comparisonWithYesterday,
          };

          const reportOptions = {
            title: `门诊主诉语义漂移日报 - ${targetDate}`,
            startDate: targetDate,
            endDate: targetDate,
            department: options.department,
            outputPath: options.output,
          };

          // Generate report
          const reportContent = generateDailyReport(dailyData, reportOptions);

          // Determine output path
          let outputPath = options.output;
          if (!outputPath) {
            const reportsDir = path.join(process.cwd(), 'reports');
            outputPath = path.join(reportsDir, `daily-report-${targetDate}.md`);
          }

          // Save report
          saveReport(reportContent, outputPath);
          console.log(colors.green + `✓ 日报已生成: ${outputPath}` + colors.reset);
          console.log(colors.dim + `  告警总数: ${history.total} 条` + colors.reset);

        } else if (reportType === 'weekly') {
          // Weekly report
          const today = new Date();
          const endDate = options.endDate || today.toISOString().split('T')[0];
          const startDateObj = options.startDate
            ? new Date(options.startDate)
            : new Date(today.setDate(today.getDate() - 6));
          const startDate = options.startDate || startDateObj.toISOString().split('T')[0];

          console.log(colors.bright + `生成周报: ${startDate} ~ ${endDate}` + colors.reset);

          // Fetch alerts for the date range
          const history = await client.getAlertHistory({
            department: options.department,
            start_date: startDate,
            end_date: endDate,
            limit: limit,
          });

          if (history.alerts.length === 0) {
            console.error(colors.yellow + `警告: ${startDate} ~ ${endDate} 暂无告警数据` + colors.reset);
          }

          // Import report generator
          const {
            generateWeeklyReport,
            calculateTopDepartments,
            groupAlertsByDate,
            calculateTrend,
            calculateAlertRate,
            saveReport,
          } = require('./reportGenerator');

          // Calculate week over week comparison
          const startDateObj2 = new Date(startDate);
          const lastWeekEnd = new Date(startDateObj2);
          lastWeekEnd.setDate(lastWeekEnd.getDate() - 1);
          const lastWeekStart = new Date(lastWeekEnd);
          lastWeekStart.setDate(lastWeekStart.getDate() - 6);

          const lastWeekHistory = await client.getAlertHistory({
            department: options.department,
            start_date: lastWeekStart.toISOString().split('T')[0],
            end_date: lastWeekEnd.toISOString().split('T')[0],
            limit: limit,
          });

          const thisWeekTotal = history.total;
          const lastWeekTotal = lastWeekHistory.total;
          const wowChangePercent = lastWeekTotal > 0
            ? ((thisWeekTotal - lastWeekTotal) / lastWeekTotal) * 100
            : 0;

          // Calculate number of days in range
          const startD = new Date(startDate);
          const endD = new Date(endDate);
          const days = Math.ceil((endD.getTime() - startD.getTime()) / (1000 * 60 * 60 * 24)) + 1;

          // Prepare report data
          const weeklyData = {
            startDate,
            endDate,
            alerts: history.alerts,
            statistics: history.statistics,
            dailyBreakdown: groupAlertsByDate(history.alerts),
            topDepartments: calculateTopDepartments(history.alerts, 10),
            weekOverWeekComparison: {
              thisWeek: thisWeekTotal,
              lastWeek: lastWeekTotal,
              changePercent: wowChangePercent,
            },
            alertRate: calculateAlertRate(history.alerts, days),
          };

          const reportOptions = {
            title: `门诊主诉语义漂移周报 - ${startDate} 至 ${endDate}`,
            startDate,
            endDate,
            department: options.department,
            outputPath: options.output,
          };

          // Generate report
          const reportContent = generateWeeklyReport(weeklyData, reportOptions);

          // Determine output path
          let outputPath = options.output;
          if (!outputPath) {
            const reportsDir = path.join(process.cwd(), 'reports');
            outputPath = path.join(reportsDir, `weekly-report-${startDate}-to-${endDate}.md`);
          }

          // Save report
          saveReport(reportContent, outputPath);
          console.log(colors.green + `✓ 周报已生成: ${outputPath}` + colors.reset);
          console.log(colors.dim + `  告警总数: ${history.total} 条 | 日均: ${weeklyData.alertRate.toFixed(1)} 条/天` + colors.reset);

        } else {
          console.error(colors.red + `错误: 不支持的报告类型 "${reportType}"，请使用 daily 或 weekly` + colors.reset);
          process.exit(1);
        }
      } catch (error) {
        console.error(colors.red + `报告生成失败: ${error instanceof Error ? error.message : String(error)}` + colors.reset);
        process.exit(1);
      }
    });

  await program.parseAsync(process.argv);
}

// Run the CLI
main().catch((error) => {
  console.error(colors.red + `CLI 错误: ${error instanceof Error ? error.message : String(error)}` + colors.reset);
  process.exit(1);
});

export { DriftSentryClient, loadClinicRecords, printDriftResults, printAlertHistory };
export * from './reportGenerator';
