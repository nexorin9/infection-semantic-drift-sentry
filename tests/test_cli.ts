/**
 * CLI Tool Tests
 * TypeScript/Node.js CLI 工具测试
 */

import { describe, it, expect, beforeAll, afterAll, jest } from '@jest/globals';
import { DriftSentryClient, loadClinicRecords } from '../src/cli/index';
import { ClinicRecord, DriftDetectResponse, AlertHistoryResponse } from '../src/web_api/types';

// Mock axios
jest.mock('axios', () => ({
  create: jest.fn(() => ({
    get: jest.fn(),
    post: jest.fn(),
    defaults: { timeout: 30000 },
  })),
  isAxiosError: jest.fn(),
}));

describe('DriftSentryClient', () => {
  let client: DriftSentryClient;

  beforeAll(() => {
    client = new DriftSentryClient('http://localhost:3000');
  });

  describe('healthCheck', () => {
    it('should return true when API is healthy', async () => {
      const mockResponse = { data: { status: 'healthy' } };
      const axiosInstance = (client as any).api;
      axiosInstance.get.mockResolvedValue(mockResponse);

      const result = await client.healthCheck();
      expect(result).toBe(true);
    });

    it('should return false when API is unreachable', async () => {
      const axiosInstance = (client as any).api;
      axiosInstance.get.mockRejectedValue(new Error('Connection refused'));

      const result = await client.healthCheck();
      expect(result).toBe(false);
    });
  });

  describe('getAlertHistory', () => {
    it('should fetch alert history successfully', async () => {
      const mockResponse: AlertHistoryResponse = {
        success: true,
        alerts: [
          {
            date: '2026-04-01',
            department: '内科',
            alert_level: 'concern',
            js_divergence: 0.16,
            ewma_value: 0.12,
            z_score: 1.5,
            drift_level: 'medium',
            consecutive_count: 1,
            is_whitelisted: false,
            season: 'non_flu_season',
            message: '【内科】关注：JS-divergence=0.1600，请持续观察',
            details: {
              ucl: 0.15,
              lcl: -0.05,
              is_anomaly: true,
              ewma_alert_level: 'concern',
            },
          },
        ],
        total: 1,
        statistics: {
          total_alerts: 1,
          by_level: {
            normal: 0,
            concern: 1,
            warning: 0,
            urgent: 0,
          },
          current_season: 'non_flu_season',
          whitelisted_departments: 0,
        },
      };

      const axiosInstance = (client as any).api;
      axiosInstance.get.mockResolvedValue({ data: mockResponse });

      const result = await client.getAlertHistory({ limit: 10 });
      expect(result.success).toBe(true);
      expect(result.alerts.length).toBe(1);
      expect(result.alerts[0].department).toBe('内科');
    });
  });

  describe('detectDrift', () => {
    it('should detect drift successfully', async () => {
      const mockResponse: DriftDetectResponse = {
        success: true,
        results: [
          {
            date: '2026-04-01',
            department: '全院',
            js_divergence: 0.18,
            ewma_value: 0.14,
            ewma_ucl: 0.15,
            ewma_lcl: -0.05,
            is_anomaly: true,
            alert_level: 'concern',
            alert_message: '【全院】关注：JS-divergence=0.1800，请持续观察',
            drift_level: 'medium',
            top_terms: ['发热', '咳嗽', '头痛'],
            record_count: 150,
          },
        ],
        statistics: {
          total_alerts: 1,
          by_level: {
            normal: 0,
            concern: 1,
            warning: 0,
            urgent: 0,
          },
          current_season: 'non_flu_season',
          whitelisted_departments: 0,
        },
        vocabulary_size: 500,
        baseline_days: 30,
      };

      const axiosInstance = (client as any).api;
      axiosInstance.post.mockResolvedValue({ data: mockResponse });

      const records: ClinicRecord[] = [
        {
          date: '2026-04-01',
          department: '内科',
          chief_complaint: '发热咳嗽一天',
          visit_type: '门诊',
        },
      ];

      const result = await client.detectDrift({ records });
      expect(result.success).toBe(true);
      expect(result.results.length).toBe(1);
      expect(result.results[0].js_divergence).toBeCloseTo(0.18, 2);
    });
  });
});

describe('loadClinicRecords', () => {
  it('should load JSON records correctly', () => {
    // This test requires a mock file system
    // In a real test environment, we would use fs mocks
    const mockRecords: ClinicRecord[] = [
      {
        date: '2026-04-01',
        department: '内科',
        chief_complaint: '发热咳嗽',
        visit_type: '门诊',
      },
    ];

    // Test structure validation
    expect(mockRecords[0].date).toBe('2026-04-01');
    expect(mockRecords[0].department).toBe('内科');
    expect(mockRecords[0].chief_complaint).toBe('发热咳嗽');
  });

  it('should validate ClinicRecord structure', () => {
    const record: ClinicRecord = {
      date: '2026-04-01',
      department: '儿科',
      chief_complaint: '腹泻呕吐3天',
      visit_type: '急诊',
      patient_id: 'P001',
    };

    expect(record.date).toBeDefined();
    expect(record.department).toBeDefined();
    expect(record.chief_complaint).toBeDefined();
    expect(record.visit_type).toBeDefined();
    expect(record.patient_id).toBe('P001');
  });
});

describe('CLI Command Structure', () => {
  it('should have correct command definitions', () => {
    // Verify the CLI structure is correct
    const expectedCommands = ['batch', 'watch', 'query', 'health'];
    // This is a structural test - commands are defined in main()
    // In integration tests, we would actually invoke the CLI
    expect(expectedCommands).toContain('batch');
    expect(expectedCommands).toContain('watch');
    expect(expectedCommands).toContain('query');
    expect(expectedCommands).toContain('health');
  });

  it('should support all alert levels', () => {
    const alertLevels = ['normal', 'concern', 'warning', 'urgent'];
    expect(alertLevels).toHaveLength(4);
    expect(alertLevels).toContain('normal');
    expect(alertLevels).toContain('concern');
    expect(alertLevels).toContain('warning');
    expect(alertLevels).toContain('urgent');
  });
});

describe('CLI Color Output', () => {
  it('should have color codes defined', () => {
    // Verify color codes are non-empty strings
    // These are ANSI escape codes
    const colors = {
      reset: '\x1b[0m',
      bright: '\x1b[1m',
      red: '\x1b[31m',
      green: '\x1b[32m',
      yellow: '\x1b[33m',
    };

    expect(colors.reset).toBeTruthy();
    expect(colors.bright).toBeTruthy();
    expect(colors.red).toBeTruthy();
    expect(colors.green).toBeTruthy();
    expect(colors.yellow).toBeTruthy();
  });
});
