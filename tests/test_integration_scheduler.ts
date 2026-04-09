/**
 * Tests for scheduler module
 */

import {
  getSchedulerState,
  updateSchedulerConfig,
  addWebhookUrl,
  removeWebhookUrl,
  isValidCronExpression,
  triggerManualRun,
} from '../src/web_api/scheduler';

describe('Scheduler Module', () => {
  beforeEach(() => {
    // Reset scheduler state before each test
    updateSchedulerConfig({ enabled: false, cronExpression: '0 8 * * *' });
  });

  describe('isValidCronExpression', () => {
    it('should validate correct cron expressions', () => {
      expect(isValidCronExpression('0 8 * * *')).toBe(true);
      expect(isValidCronExpression('0 9 * * 1-5')).toBe(true);
      expect(isValidCronExpression('0 */4 * * *')).toBe(true);
      expect(isValidCronExpression('30 7 * * *')).toBe(true);
    });

    it('should reject invalid cron expressions', () => {
      expect(isValidCronExpression('invalid')).toBe(false);
      expect(isValidCronExpression('99 99 * * *')).toBe(false);
      expect(isValidCronExpression('')).toBe(false);
    });
  });

  describe('getSchedulerState', () => {
    it('should return initial scheduler state', () => {
      const state = getSchedulerState();
      expect(state.isRunning).toBe(false);
      expect(state.lastRunTime).toBeNull();
      expect(state.nextRunTime).toBeNull();
      expect(state.config.enabled).toBe(false);
      expect(state.config.cronExpression).toBe('0 8 * * *');
      expect(state.webhookUrls).toEqual([]);
    });
  });

  describe('updateSchedulerConfig', () => {
    it('should update cron expression', () => {
      updateSchedulerConfig({ cronExpression: '0 9 * * *' });
      const state = getSchedulerState();
      expect(state.config.cronExpression).toBe('0 9 * * *');
    });

    it('should update enabled flag', () => {
      updateSchedulerConfig({ enabled: true });
      const state = getSchedulerState();
      expect(state.config.enabled).toBe(true);
    });

    it('should update data source path', () => {
      updateSchedulerConfig({ dataSourcePath: '/path/to/data.json' });
      const state = getSchedulerState();
      expect(state.config.dataSourcePath).toBe('/path/to/data.json');
    });

    it('should update auto threshold', () => {
      updateSchedulerConfig({ autoThreshold: 0.2 });
      const state = getSchedulerState();
      expect(state.config.autoThreshold).toBe(0.2);
    });

    it('should update department filter', () => {
      updateSchedulerConfig({ department: '内科' });
      const state = getSchedulerState();
      expect(state.config.department).toBe('内科');
    });
  });

  describe('Webhook management', () => {
    const validUrl = 'https://example.com/webhook';
    const validUrl2 = 'https://example.com/webhook2';

    beforeEach(() => {
      // Clear webhooks
      const state = getSchedulerState();
      state.webhookUrls.forEach(url => removeWebhookUrl(url));
    });

    it('should add valid webhook URL', () => {
      const result = addWebhookUrl(validUrl);
      expect(result).toBe(true);
      const state = getSchedulerState();
      expect(state.webhookUrls).toContain(validUrl);
    });

    it('should reject invalid webhook URL', () => {
      const result = addWebhookUrl('not-a-url');
      expect(result).toBe(false);
      const state = getSchedulerState();
      expect(state.webhookUrls).not.toContain('not-a-url');
    });

    it('should not add duplicate webhook URL', () => {
      addWebhookUrl(validUrl);
      addWebhookUrl(validUrl);
      const state = getSchedulerState();
      expect(state.webhookUrls.filter(u => u === validUrl).length).toBe(1);
    });

    it('should remove existing webhook URL', () => {
      addWebhookUrl(validUrl);
      addWebhookUrl(validUrl2);
      const result = removeWebhookUrl(validUrl);
      expect(result).toBe(true);
      const state = getSchedulerState();
      expect(state.webhookUrls).not.toContain(validUrl);
      expect(state.webhookUrls).toContain(validUrl2);
    });

    it('should return false when removing non-existent webhook URL', () => {
      const result = removeWebhookUrl('https://nonexistent.com/webhook');
      expect(result).toBe(false);
    });
  });

  describe('triggerManualRun', () => {
    it('should successfully run manual detection', async () => {
      // Configure with sample data
      updateSchedulerConfig({
        autoThreshold: 0.15,
        department: '全院',
      });

      const result = await triggerManualRun();

      expect(result.success).toBe(true);
      expect(result.executionTime).toBeDefined();
      expect(result.results).toBeDefined();
      if (result.results) {
        expect(result.results.success).toBe(true);
        expect(Array.isArray(result.results.results)).toBe(true);
        expect(result.results.statistics).toBeDefined();
      }
    });

    it('should track alerts triggered', async () => {
      updateSchedulerConfig({
        autoThreshold: 0.15,
        department: '测试科室',
      });

      const result = await triggerManualRun();

      expect(result.success).toBe(true);
      expect(typeof result.alertsTriggered).toBe('number');
    });
  });
});

describe('Scheduler API Endpoints (integration)', () => {
  // Note: These tests require the Express app to be running
  // For unit testing, we test the underlying functions directly

  describe('Cron expression formats', () => {
    const validExpressions = [
      '0 8 * * *',    // Daily at 8 AM
      '0 9 * * 1-5',  // Weekdays at 9 AM
      '0 */4 * * *',  // Every 4 hours
      '0 0 * * *',    // Daily at midnight
      '30 7 * * *',   // Daily at 7:30 AM
    ];

    test.each(validExpressions)('should validate %s', (expression) => {
      expect(isValidCronExpression(expression)).toBe(true);
    });
  });
});
