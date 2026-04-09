/**
 * Report Generator Tests
 * 测试 Markdown 报告生成器
 */

import { describe, it, expect } from '@jest/globals';
import {
  generateDailyReport,
  generateWeeklyReport,
  calculateTopDepartments,
  calculateTrend,
  groupAlertsByDate,
  calculateAlertRate,
  saveReport,
  DailyReportData,
  WeeklyReportData,
  ReportOptions,
} from '../src/cli/reportGenerator';
import { AlertRecord, AlertStatistics } from '../src/web_api/types';
import * as fs from 'fs';
import * as path from 'path';

describe('Report Generator', () => {
  // Sample alert records for testing
  const sampleAlerts: AlertRecord[] = [
    {
      date: '2026-04-09',
      department: '内科',
      alert_level: 'warning',
      js_divergence: 0.27,
      ewma_value: 0.22,
      z_score: 2.3,
      drift_level: 'high',
      consecutive_count: 2,
      is_whitelisted: false,
      season: 'non_flu_season',
      message: '【内科】警告：JS-divergence=0.2700，EWMA=0.2200，超出预期波动',
      details: {
        ucl: 0.15,
        lcl: -0.05,
        is_anomaly: true,
        ewma_alert_level: 'warning',
      },
    },
    {
      date: '2026-04-09',
      department: '儿科',
      alert_level: 'concern',
      js_divergence: 0.18,
      ewma_value: 0.15,
      z_score: 1.8,
      drift_level: 'medium',
      consecutive_count: 1,
      is_whitelisted: false,
      season: 'non_flu_season',
      message: '【儿科】关注：JS-divergence=0.1800，请持续观察',
      details: {
        ucl: 0.15,
        lcl: -0.05,
        is_anomaly: true,
        ewma_alert_level: 'concern',
      },
    },
    {
      date: '2026-04-09',
      department: '内科',
      alert_level: 'normal',
      js_divergence: 0.08,
      ewma_value: 0.06,
      z_score: 0.5,
      drift_level: 'none',
      consecutive_count: 0,
      is_whitelisted: false,
      season: 'non_flu_season',
      message: '【内科】正常运行',
      details: {
        ucl: 0.15,
        lcl: -0.05,
        is_anomaly: false,
        ewma_alert_level: 'normal',
      },
    },
    {
      date: '2026-04-08',
      department: '呼吸科',
      alert_level: 'urgent',
      js_divergence: 0.38,
      ewma_value: 0.35,
      z_score: 3.5,
      drift_level: 'critical',
      consecutive_count: 3,
      is_whitelisted: false,
      season: 'non_flu_season',
      message: '【呼吸科】紧急：JS-divergence=0.3800，请立即关注！',
      details: {
        ucl: 0.15,
        lcl: -0.05,
        is_anomaly: true,
        ewma_alert_level: 'urgent',
      },
    },
    {
      date: '2026-04-08',
      department: '内科',
      alert_level: 'warning',
      js_divergence: 0.26,
      ewma_value: 0.21,
      z_score: 2.1,
      drift_level: 'high',
      consecutive_count: 1,
      is_whitelisted: false,
      season: 'non_flu_season',
      message: '【内科】警告：JS-divergence=0.2600，超出预期波动',
      details: {
        ucl: 0.15,
        lcl: -0.05,
        is_anomaly: true,
        ewma_alert_level: 'warning',
      },
    },
  ];

  const sampleStatistics: AlertStatistics = {
    total_alerts: 5,
    by_level: {
      normal: 1,
      concern: 1,
      warning: 2,
      urgent: 1,
    },
    current_season: 'non_flu_season',
    whitelisted_departments: 0,
  };

  describe('calculateTopDepartments', () => {
    it('should calculate top departments correctly', () => {
      const result = calculateTopDepartments(sampleAlerts, 10);

      expect(result.length).toBeGreaterThan(0);
      expect(result[0].name).toBe('内科');
      expect(result[0].count).toBe(2); //内科有2条非normal告警
    });

    it('should filter out normal alerts', () => {
      const result = calculateTopDepartments(sampleAlerts, 10);

      // 内科有1条normal，应该只算1条
      const internalMedicine = result.find(d => d.name === '内科');
      expect(internalMedicine?.count).toBe(2); // 1 warning + 0 normal = 1... wait we have 2 warnings for 内科
      // 实际上内科有1条warning (04-09) + 1条normal (04-09) + 1条warning (04-08) = 2条非normal
    });

    it('should respect limit parameter', () => {
      const result = calculateTopDepartments(sampleAlerts, 2);
      expect(result.length).toBeLessThanOrEqual(2);
    });

    it('should handle empty alerts array', () => {
      const result = calculateTopDepartments([], 10);
      expect(result).toEqual([]);
    });
  });

  describe('calculateTrend', () => {
    it('should detect increasing trend', () => {
      const data = [
        { date: '2026-04-05', total: 1 },
        { date: '2026-04-06', total: 2 },
        { date: '2026-04-07', total: 3 },
        { date: '2026-04-08', total: 5 },
        { date: '2026-04-09', total: 8 },
      ];
      const result = calculateTrend(data);
      expect(result).toBe('increasing');
    });

    it('should detect decreasing trend', () => {
      const data = [
        { date: '2026-04-05', total: 10 },
        { date: '2026-04-06', total: 8 },
        { date: '2026-04-07', total: 6 },
        { date: '2026-04-08', total: 4 },
        { date: '2026-04-09', total: 2 },
      ];
      const result = calculateTrend(data);
      expect(result).toBe('decreasing');
    });

    it('should detect stable trend', () => {
      const data = [
        { date: '2026-04-05', total: 5 },
        { date: '2026-04-06', total: 5 },
        { date: '2026-04-07', total: 5 },
        { date: '2026-04-08', total: 5 },
        { date: '2026-04-09', total: 5 },
      ];
      const result = calculateTrend(data);
      expect(result).toBe('stable');
    });

    it('should handle single data point', () => {
      const data = [{ date: '2026-04-09', total: 5 }];
      const result = calculateTrend(data);
      expect(result).toBe('stable');
    });

    it('should handle empty data', () => {
      const data: Array<{ date: string; total: number }> = [];
      const result = calculateTrend(data);
      expect(result).toBe('stable');
    });
  });

  describe('groupAlertsByDate', () => {
    it('should group alerts by date correctly', () => {
      const result = groupAlertsByDate(sampleAlerts);

      expect(result.length).toBe(2); // 2 unique dates

      const apr9 = result.find(d => d.date === '2026-04-09');
      expect(apr9).toBeDefined();
      expect(apr9?.total).toBe(3);
    });

    it('should count alerts by level correctly', () => {
      const result = groupAlertsByDate(sampleAlerts);

      const apr9 = result.find(d => d.date === '2026-04-09');
      expect(apr9?.byLevel.warning).toBe(1);
      expect(apr9?.byLevel.concern).toBe(1);
      expect(apr9?.byLevel.normal).toBe(1);
      expect(apr9?.byLevel.urgent).toBe(0);
    });

    it('should handle empty alerts', () => {
      const result = groupAlertsByDate([]);
      expect(result).toEqual([]);
    });
  });

  describe('calculateAlertRate', () => {
    it('should calculate alert rate correctly', () => {
      const rate = calculateAlertRate(sampleAlerts, 7);
      expect(rate).toBeCloseTo(5 / 7, 2);
    });

    it('should return 0 for zero days', () => {
      const rate = calculateAlertRate(sampleAlerts, 0);
      expect(rate).toBe(0);
    });

    it('should return 0 for negative days', () => {
      const rate = calculateAlertRate(sampleAlerts, -1);
      expect(rate).toBe(0);
    });

    it('should return 0 for empty alerts', () => {
      const rate = calculateAlertRate([], 7);
      expect(rate).toBe(0);
    });
  });

  describe('generateDailyReport', () => {
    const baseOptions: ReportOptions = {
      title: '测试日报',
      startDate: '2026-04-09',
      endDate: '2026-04-09',
    };

    const baseDailyData: DailyReportData = {
      date: '2026-04-09',
      alerts: sampleAlerts,
      statistics: sampleStatistics,
      topDepartments: [
        { name: '内科', count: 2 },
        { name: '呼吸科', count: 1 },
      ],
      trend: 'increasing',
      comparisonWithYesterday: {
        total: 3,
        change: 1,
      },
    };

    it('should generate report with correct title', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('# 测试日报');
    });

    it('should include date in report', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('2026-04-09');
    });

    it('should include statistics section', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('执行摘要');
      expect(report).toContain('总告警数');
      expect(report).toContain('5');
    });

    it('should include alert level distribution', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('告警等级分布');
      expect(report).toContain('警告');
      expect(report).toContain('紧急');
    });

    it('should include department ranking', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('科室告警排行');
      expect(report).toContain('内科');
      expect(report).toContain('呼吸科');
    });

    it('should include trend analysis', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('趋势分析');
      expect(report).toContain('上升');
    });

    it('should include detailed alert records', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('详细告警记录');
      expect(report).toContain('内科');
      expect(report).toContain('JS-divergence');
    });

    it('should include recommendations', () => {
      const report = generateDailyReport(baseDailyData, baseOptions);
      expect(report).toContain('分析与建议');
      expect(report).toContain('后续行动建议');
    });

    it('should handle empty alerts', () => {
      const emptyData: DailyReportData = {
        ...baseDailyData,
        alerts: [],
        topDepartments: [],
        trend: 'stable',
      };
      const report = generateDailyReport(emptyData, baseOptions);
      expect(report).toContain('暂无告警记录');
    });
  });

  describe('generateWeeklyReport', () => {
    const baseOptions: ReportOptions = {
      title: '测试周报',
      startDate: '2026-04-03',
      endDate: '2026-04-09',
    };

    const baseWeeklyData: WeeklyReportData = {
      startDate: '2026-04-03',
      endDate: '2026-04-09',
      alerts: sampleAlerts,
      statistics: sampleStatistics,
      dailyBreakdown: [
        { date: '2026-04-03', total: 2, byLevel: { normal: 1, concern: 0, warning: 1, urgent: 0 } },
        { date: '2026-04-04', total: 1, byLevel: { normal: 0, concern: 1, warning: 0, urgent: 0 } },
        { date: '2026-04-05', total: 0, byLevel: { normal: 0, concern: 0, warning: 0, urgent: 0 } },
        { date: '2026-04-06', total: 1, byLevel: { normal: 0, concern: 0, warning: 1, urgent: 0 } },
        { date: '2026-04-07', total: 0, byLevel: { normal: 0, concern: 0, warning: 0, urgent: 0 } },
        { date: '2026-04-08', total: 2, byLevel: { normal: 0, concern: 0, warning: 1, urgent: 1 } },
        { date: '2026-04-09', total: 3, byLevel: { normal: 1, concern: 1, warning: 1, urgent: 0 } },
      ],
      topDepartments: [
        { name: '内科', count: 2 },
        { name: '呼吸科', count: 1 },
      ],
      weekOverWeekComparison: {
        thisWeek: 9,
        lastWeek: 6,
        changePercent: 50.0,
      },
      alertRate: 9 / 7,
    };

    it('should generate report with correct title', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('# 测试周报');
    });

    it('should include date range in report', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('2026-04-03');
      expect(report).toContain('2026-04-09');
    });

    it('should include weekly statistics', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('执行摘要');
      expect(report).toContain('周告警总数');
      expect(report).toContain('9');
      expect(report).toContain('日均告警');
    });

    it('should include daily breakdown', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('每日告警明细');
      expect(report).toContain('2026-04-03');
      expect(report).toContain('2026-04-08');
    });

    it('should include week over week comparison', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('周环比');
      expect(report).toContain('50.0%');
    });

    it('should include department ranking', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('科室告警排行');
      expect(report).toContain('内科');
    });

    it('should include priority events section', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('重点事件');
      expect(report).toContain('紧急告警');
    });

    it('should include weekend analysis', () => {
      const report = generateWeeklyReport(baseWeeklyData, baseOptions);
      expect(report).toContain('周末分析与建议');
      expect(report).toContain('整体评估');
    });

    it('should handle empty alerts', () => {
      const emptyData: WeeklyReportData = {
        ...baseWeeklyData,
        alerts: [],
        dailyBreakdown: [],
        topDepartments: [],
        weekOverWeekComparison: undefined,
      };
      const report = generateWeeklyReport(emptyData, baseOptions);
      expect(report).toContain('暂无科室告警数据');
    });
  });

  describe('saveReport', () => {
    const testDir = path.join(__dirname, 'test_output');
    const testFile = path.join(testDir, 'test-report.md');

    it('should save report to file', () => {
      const content = '# Test Report\n\nThis is a test report.';
      saveReport(content, testFile);

      expect(fs.existsSync(testFile)).toBe(true);
      const saved = fs.readFileSync(testFile, 'utf-8');
      expect(saved).toBe(content);
    });

    it('should create directory if not exists', () => {
      const nestedFile = path.join(testDir, 'nested', 'report.md');
      const content = '# Nested Test Report';
      saveReport(content, nestedFile);

      expect(fs.existsSync(nestedFile)).toBe(true);
    });

    afterAll(() => {
      // Cleanup test files
      if (fs.existsSync(testDir)) {
        fs.rmSync(testDir, { recursive: true });
      }
    });
  });
});
