/**
 * CLI Report Generator for Infection Semantic Drift Sentry
 * 生成 Markdown 格式的每日/每周告警分析报告
 */

import * as fs from 'fs';
import * as path from 'path';
import { AlertRecord, AlertStatistics } from '../web_api/types';

export interface ReportOptions {
  title: string;
  startDate: string;
  endDate: string;
  department?: string;
  outputPath?: string;
}

export interface DailyReportData {
  date: string;
  alerts: AlertRecord[];
  statistics: AlertStatistics;
  topDepartments: Array<{ name: string; count: number }>;
  trend: 'increasing' | 'decreasing' | 'stable';
  comparisonWithYesterday?: {
    total: number;
    change: number; // positive = increase, negative = decrease
  };
}

export interface WeeklyReportData {
  startDate: string;
  endDate: string;
  alerts: AlertRecord[];
  statistics: AlertStatistics;
  dailyBreakdown: Array<{
    date: string;
    total: number;
    byLevel: { normal: number; concern: number; warning: number; urgent: number };
  }>;
  topDepartments: Array<{ name: string; count: number }>;
  weekOverWeekComparison?: {
    thisWeek: number;
    lastWeek: number;
    changePercent: number;
  };
  alertRate: number; // alerts per day
}

/**
 * Alert level labels in Chinese
 */
const alertLevelLabels: Record<string, string> = {
  normal: '正常',
  concern: '关注',
  warning: '警告',
  urgent: '紧急',
};

/**
 * Alert level emojis for visual distinction
 */
const alertLevelEmojis: Record<string, string> = {
  normal: '✅',
  concern: '⚠️',
  warning: '🔶',
  urgent: '🔴',
};

/**
 * Alert level colors for potential HTML export
 */
const alertLevelColors: Record<string, string> = {
  normal: '#28a745',
  concern: '#ffc107',
  warning: '#fd7e14',
  urgent: '#dc3545',
};

/**
 * Generate daily report in Markdown format
 */
export function generateDailyReport(data: DailyReportData, options: ReportOptions): string {
  const { title, startDate, department } = options;

  // Calculate statistics
  const urgentCount = data.statistics.by_level.urgent;
  const warningCount = data.statistics.by_level.warning;
  const concernCount = data.statistics.by_level.concern;
  const normalCount = data.statistics.by_level.normal;
  const total = data.statistics.total_alerts;

  // Determine overall risk level
  let overallRisk: string;
  let riskEmoji: string;
  if (urgentCount > 0) {
    overallRisk = '高';
    riskEmoji = '🔴';
  } else if (warningCount > 0) {
    overallRisk = '中';
    riskEmoji = '🟠';
  } else if (concernCount > 0) {
    overallRisk = '低';
    riskEmoji = '🟡';
  } else {
    overallRisk = '正常';
    riskEmoji = '🟢';
  }

  // Build comparison string
  let comparisonStr = '';
  if (data.comparisonWithYesterday) {
    const change = data.comparisonWithYesterday.change;
    const sign = change > 0 ? '+' : '';
    comparisonStr = `| 较昨日 | ${sign}${change} |`;
  }

  let report = `# ${title}

> **报告日期**: ${startDate}
${department ? `> **科室**: ${department}` : ''}
> **生成时间**: ${new Date().toLocaleString('zh-CN')}

---

## 📊 执行摘要

| 指标 | 数值 |
|------|------|
| 总告警数 | ${total} |
| 当前风险等级 | ${riskEmoji} ${overallRisk} |
| 当前季节 | ${data.statistics.current_season === 'flu_season' ? '🦠 流感季' : '☀️ 非流感季'} |
${comparisonStr}

### 告警等级分布

| 等级 | 数量 | 占比 | 状态 |
|------|------|------|------|
${Object.entries(data.statistics.by_level).map(([level, count]) => {
  const pct = total > 0 ? ((count / total) * 100).toFixed(1) : '0.0';
  const bar = '█'.repeat(Math.round((count / Math.max(total, 1)) * 10)).padEnd(10, ' ');
  return `| ${alertLevelEmojis[level]} ${alertLevelLabels[level]} | ${count} | ${pct}% | \`${bar}\` |`;
}).join('\n')}

---

## 🏥 科室告警排行

${data.topDepartments.length > 0 ? data.topDepartments.map((dept, i) => {
  const medal = i === 0 ? '🥇' : i === 1 ? '🥈' : i === 2 ? '🥉' : ` ${i + 1}.`;
  const barLen = Math.round((dept.count / Math.max(data.topDepartments[0]?.count || 1, 1)) * 20);
  const bar = '▓'.repeat(barLen).padEnd(20, '░');
  return `${medal} **${dept.name}**: ${dept.count} 条 ${bar}`;
}).join('\n') : '_暂无科室告警数据_'}

---

## 📈 趋势分析

**整体趋势**: ${
  data.trend === 'increasing' ? '📈 上升' :
  data.trend === 'decreasing' ? '📉 下降' : '➡️ 稳定'
}

${
  data.trend === 'increasing' && (urgentCount > 0 || warningCount > 0)
    ? '> ⚠️ **注意**: 告警数量呈上升趋势，建议密切关注各科室主诉变化。'
    : data.trend === 'decreasing'
    ? '> ✅ **良好**: 告警数量呈下降趋势，各科室运行正常。'
    : '> ℹ️ **正常**: 告警数量基本稳定，无明显异常波动。'
}

---

## 🔍 详细告警记录

${
  data.alerts.length > 0
    ? data.alerts.slice(0, 20).map(alert => {
        const emoji = alertLevelEmojis[alert.alert_level] || '❓';
        const levelLabel = alertLevelLabels[alert.alert_level] || alert.alert_level;
        const seasonLabel = alert.season === 'flu_season' ? '🦠' : '☀️';
        return `### ${emoji} ${alert.date} | ${alert.department} | ${levelLabel} ${seasonLabel}

- **JS-divergence**: \`${alert.js_divergence.toFixed(4)}\`
- **EWMA**: \`${alert.ewma_value.toFixed(4)}\` (UCL: ${alert.details?.ucl?.toFixed(4) || 'N/A'}, LCL: ${alert.details?.lcl?.toFixed(4) || 'N/A'})
- **Z-score**: \`${alert.z_score.toFixed(2)}\`
${alert.consecutive_count > 1 ? `- **连续异常**: ${alert.consecutive_count} 次` : ''}
- **消息**: ${alert.message}

---
`;
      }).join('\n')
    : '_暂无告警记录_'
}

${
  data.alerts.length > 20
    ? `\n> 📋 还有 ${data.alerts.length - 20} 条告警记录未显示，请查看完整数据。`
    : ''
}

---

## 💡 分析与建议

### 重点关注科室

${data.topDepartments.slice(0, 3).map(dept => {
  if (dept.count > 5) {
    return `- **${dept.name}**: 近期告警较频繁（共 ${dept.count} 条），建议科室负责人关注主诉词频变化，排除异常波动原因。`;
  }
  return `- **${dept.name}**: 告警数量 ${dept.count} 条，处于正常波动范围内。`;
}).join('\n') || '_暂无重点关注科室_'}

### 季节性建议

${
  data.statistics.current_season === 'flu_season'
    ? '当前处于流感高发季，儿科、呼吸科等科室主诉波动属正常现象。建议重点关注**超出历史基线幅度较大**的科室。'
    : '当前为非流感季，各科室主诉分布应保持相对稳定。如发现异常波动，建议排查是否有聚集性病例或院感事件。'
}

### 后续行动建议

1. ${
    urgentCount > 0
      ? `🔴 **紧急处理**: 存在 ${urgentCount} 条紧急告警，建议立即组织相关科室进行排查。`
      : warningCount > 0
      ? `🟠 **重点关注**: 存在 ${warningCount} 条警告告警，建议在 24 小时内完成初步分析。`
      : '✅ **常规监控**: 暂无非紧急告警，建议维持日常监控频率。'
  }
2. 建议每日查看告警详情，跟踪高风险科室的变化趋势。
3. 如发现连续多日告警，建议提交院感科进行流行病学调查。

---

## 📎 附录

### 报告说明

- 本报告基于 **Jensen-Shannon Divergence** 算法检测门诊主诉语义漂移
- 告警阈值: JS-divergence ≥ 0.15 (关注), ≥ 0.25 (警告), ≥ 0.35 (紧急)
- EWMA 控制图参数: λ=0.3, L=3
- 季节性基线已根据当前季节自动调整

### 数据来源

- 数据来源: 门诊主诉文本
- 覆盖科室: ${data.topDepartments.length > 0 ? data.topDepartments.map(d => d.name).join('、') : '全院'}
- 告警数据时间范围: ${startDate}

---

*本报告由 **门诊主诉语义漂移院感先行预警系统** 自动生成*
*Infection Semantic Drift Sentry - Daily Report*
`;
  return report;
}

/**
 * Generate weekly report in Markdown format
 */
export function generateWeeklyReport(data: WeeklyReportData, options: ReportOptions): string {
  const { title, startDate, endDate, department } = options;

  const total = data.statistics.total_alerts;
  const avgAlertsPerDay = data.alertRate.toFixed(1);

  // Calculate week over week change
  let wowChangeStr = '';
  if (data.weekOverWeekComparison) {
    const change = data.weekOverWeekComparison.changePercent;
    const sign = change > 0 ? '+' : '';
    const emoji = change > 0 ? '📈' : change < 0 ? '📉' : '➡️';
    wowChangeStr = `| 周环比 | ${emoji} ${sign}${change.toFixed(1)}% |`;
  }

  // Determine overall risk
  const urgentCount = data.statistics.by_level.urgent;
  const warningCount = data.statistics.by_level.warning;

  let report = `# ${title}

> **报告周期**: ${startDate} ~ ${endDate}
${department ? `> **科室**: ${department}` : ''}
> **生成时间**: ${new Date().toLocaleString('zh-CN')}

---

## 📊 执行摘要

| 指标 | 数值 |
|------|------|
| 周告警总数 | ${total} |
| 日均告警 | ${avgAlertsPerDay} 条/天 |
| 当前季节 | ${data.statistics.current_season === 'flu_season' ? '🦠 流感季' : '☀️ 非流感季'} |
${wowChangeStr}

### 本周告警等级分布

| 等级 | 数量 | 占比 |
|------|------|------|
${Object.entries(data.statistics.by_level).map(([level, count]) => {
  const pct = total > 0 ? ((count / total) * 100).toFixed(1) : '0.0';
  return `| ${alertLevelEmojis[level]} ${alertLevelLabels[level]} | ${count} | ${pct}% |`;
}).join('\n')}

---

## 📅 每日告警明细

| 日期 | 总数 | 正常 | 关注 | 警告 | 紧急 | 趋势 |
|------|------|------|------|------|------|------|
${data.dailyBreakdown.map(day => {
  const trend = day.total > data.alertRate ? '📈' : day.total < data.alertRate ? '📉' : '➡️';
  return `| ${day.date} | ${day.total} | ${day.byLevel.normal} | ${day.byLevel.concern} | ${day.byLevel.warning} | ${day.byLevel.urgent} | ${trend} |`;
}).join('\n')}

---

## 📊 告警趋势图

\`\`\`
告警数量趋势 (${startDate} ~ ${endDate})
${generateASCIIChart(data.dailyBreakdown.map(d => ({ date: d.date, value: d.total })))}
\`\`\`

---

## 🏥 科室告警排行 (本周)

${data.topDepartments.length > 0 ? data.topDepartments.map((dept, i) => {
  const medal = i === 0 ? '🥇' : i === 1 ? '🥈' : i === 2 ? '🥉' : ` ${i + 1}.`;
  const barLen = Math.round((dept.count / Math.max(data.topDepartments[0]?.count || 1, 1)) * 20);
  const bar = '▓'.repeat(barLen).padEnd(20, '░');
  return `${medal} **${dept.name}**: ${dept.count} 条 ${bar}`;
}).join('\n') : '_暂无科室告警数据_'}

---

## 🔔 重点事件

${
  urgentCount > 0
    ? `### 🔴 紧急告警 (${urgentCount} 条)

${urgentCount > 5 ? '本周出现较多紧急告警，建议立即关注：' : '本周出现紧急告警，请关注以下科室：'}

${data.alerts.filter(a => a.alert_level === 'urgent').slice(0, 5).map(alert => {
  return `- **${alert.date}** ${alert.department}: ${alert.message}`;
}).join('\n')}
`
    : ''
}

${
  warningCount > 0
    ? `### 🟠 警告告警 (${warningCount} 条)

以下科室出现警告级别告警，建议密切关注：

${data.alerts.filter(a => a.alert_level === 'warning').slice(0, 5).map(alert => {
  return `- **${alert.date}** ${alert.department}: JS-divergence=${alert.js_divergence.toFixed(4)}`;
}).join('\n')}
`
    : ''
}

${
  urgentCount === 0 && warningCount === 0
    ? '✅ 本周未发现紧急或警告级别告警，整体运行平稳。'
    : ''
}

---

## 📈 周环比分析

${
  data.weekOverWeekComparison
    ? (() => {
        const { thisWeek, lastWeek, changePercent } = data.weekOverWeekComparison;
        const diff = thisWeek - lastWeek;
        const sign = diff > 0 ? '增加' : '减少';
        const emoji = diff > 0 ? '📈' : diff < 0 ? '📉' : '➡️';

        if (Math.abs(changePercent) < 10) {
          return `> ℹ️ 本周告警数量与上周基本持平（${sign} ${Math.abs(diff)} 条，${changePercent > 0 ? '+' : ''}${changePercent.toFixed(1)}%），无明显异常波动。`;
        } else if (changePercent > 0) {
          return `> ⚠️ 本周告警数量较上周有所上升（${sign} ${Math.abs(diff)} 条，+${changePercent.toFixed(1)}%），建议密切关注高风险科室。`;
        } else {
          return `> ✅ 本周告警数量较上周有所下降（${sign} ${Math.abs(diff)} 条，${changePercent.toFixed(1)}%），整体趋势向好。`;
        }
      })()
    : '_暂无上周数据，无法进行周环比分析_'
}

---

## 💡 周末分析与建议

### 整体评估

${
  urgentCount > 0
    ? `🔴 **风险提示**: 本周存在 ${urgentCount} 条紧急告警，院感传播风险需重点关注。`
    : warningCount > 0
    ? `🟠 **关注事项**: 本周存在 ${warningCount} 条警告告警，建议持续跟踪。`
    : `✅ **运行正常**: 本周告警数量处于正常波动范围内，无明显异常。`
}

### 针对性建议

${
  urgentCount > 0
    ? `1. **立即行动**: 针对本周 ${urgentCount} 条紧急告警涉及的科室，请院感科尽快介入调查。
2. **加强监测**: 对相关科室增加监测频率，每日汇报主诉变化。`
    : warningCount > 3
    ? `1. **重点关注**: 警告告警数量较多（${warningCount} 条），建议增加巡视频次。
2. **数据复核**: 调取相关科室历史数据进行对比分析。`
    : `1. **常规巡检**: 维持日常监控频率即可。
2. **资料归档**: 整理本周告警记录，归档备查。`
}

### 季节性提示

${
  data.statistics.current_season === 'flu_season'
    ? '🦠 **流感季提醒**: 目前处于流感高发期，儿科、呼吸科等科室主诉波动属季节性正常现象。但如出现聚集性发热/咳嗽病例，仍需警惕。'
    : '☀️ **常规提示**: 非流感季期间，各科室主诉分布应相对稳定。如发现异常，请排查是否存在院感风险。'
}

---

## 📎 附录

### 报告说明

- 本报告基于 **Jensen-Shannon Divergence** 算法检测门诊主诉语义漂移
- 告警阈值: JS-divergence ≥ 0.15 (关注), ≥ 0.25 (警告), ≥ 0.35 (紧急)
- EWMA 控制图参数: λ=0.3, L=3
- 周环比: (本周告警数 - 上周告警数) / 上周告警数 × 100%

### 数据统计

- 报告周期: ${startDate} 至 ${endDate}
- 覆盖天数: ${data.dailyBreakdown.length} 天
- 覆盖科室: ${data.topDepartments.length > 0 ? data.topDepartments.map(d => d.name).join('、') : '全院'}
- 告警总数: ${total} 条

---

*本报告由 **门诊主诉语义漂移院感先行预警系统** 自动生成*
*Infection Semantic Drift Sentry - Weekly Report*
`;
  return report;
}

/**
 * Generate a simple ASCII chart for terminal display
 */
function generateASCIIChart(data: Array<{ date: string; value: number }>): string {
  if (data.length === 0) return '  无数据';

  const values = data.map(d => d.value);
  const maxVal = Math.max(...values, 1);
  const minVal = Math.min(...values);
  const range = maxVal - minVal || 1;
  const chartHeight = 5;

  // Create the chart rows (top to bottom)
  const rows: string[] = [];
  for (let i = chartHeight; i >= 0; i--) {
    const threshold = minVal + (range * i) / chartHeight;
    let row = '  │';
    for (const val of values) {
      if (val >= threshold) {
        row += ' ▓ ';
      } else {
        row += '   ';
      }
    }
    row += '│ ';
    if (i === chartHeight) row += maxVal.toFixed(0);
    else if (i === 0) row += minVal.toFixed(0);
    rows.push(row);
  }

  // X-axis
  const xAxis = '  └──' + '───'.repeat(data.length) + '┘';
  const labels = '     ' + data.map(d => d.date.slice(5)).join('  ');

  return rows.join('\n') + '\n' + xAxis + '\n' + labels;
}

/**
 * Calculate top departments from alert records
 */
export function calculateTopDepartments(alerts: AlertRecord[], limit: number = 10): Array<{ name: string; count: number }> {
  const deptCount: Record<string, number> = {};

  for (const alert of alerts) {
    if (alert.alert_level !== 'normal') { // Only count non-normal alerts
      deptCount[alert.department] = (deptCount[alert.department] || 0) + 1;
    }
  }

  return Object.entries(deptCount)
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, limit);
}

/**
 * Calculate trend from daily breakdown
 */
export function calculateTrend(dailyBreakdown: Array<{ date: string; total: number }>): 'increasing' | 'decreasing' | 'stable' {
  if (dailyBreakdown.length < 2) return 'stable';

  const recent = dailyBreakdown.slice(-3).reduce((sum, d) => sum + d.total, 0) / Math.min(3, dailyBreakdown.length);
  const earlier = dailyBreakdown.slice(0, Math.min(3, dailyBreakdown.length)).reduce((sum, d) => sum + d.total, 0) / Math.min(3, dailyBreakdown.length);

  const change = (recent - earlier) / (earlier || 1);

  if (change > 0.2) return 'increasing';
  if (change < -0.2) return 'decreasing';
  return 'stable';
}

/**
 * Group alerts by date for daily breakdown
 */
export function groupAlertsByDate(alerts: AlertRecord[]): Array<{
  date: string;
  total: number;
  byLevel: { normal: number; concern: number; warning: number; urgent: number };
}> {
  const byDate: Record<string, { normal: number; concern: number; warning: number; urgent: number }> = {};

  for (const alert of alerts) {
    if (!byDate[alert.date]) {
      byDate[alert.date] = { normal: 0, concern: 0, warning: 0, urgent: 0 };
    }
    byDate[alert.date][alert.alert_level]++;
  }

  return Object.entries(byDate)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([date, counts]) => ({
      date,
      total: counts.normal + counts.concern + counts.warning + counts.urgent,
      byLevel: counts,
    }));
}

/**
 * Save report to file
 */
export function saveReport(content: string, outputPath: string): void {
  const dir = path.dirname(outputPath);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  fs.writeFileSync(outputPath, content, 'utf-8');
}

/**
 * Generate alert rate (alerts per day)
 */
export function calculateAlertRate(alerts: AlertRecord[], days: number): number {
  if (days <= 0) return 0;
  return alerts.length / days;
}
