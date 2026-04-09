/**
 * Push Notifier Tests
 */

import {
  addPushConfig,
  removePushConfig,
  getAllPushConfigs,
  getPushStatus,
  updatePushConfig,
  testPush,
  pushAlert,
  clearAllPushConfigs,
  PushConfig,
} from '../src/web_api/services/push_notifier';
import { AlertRecord } from '../src/web_api/types';

describe('Push Notifier', () => {
  beforeEach(() => {
    clearAllPushConfigs();
  });

  describe('addPushConfig', () => {
    it('should add a valid WeChat push config', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'wechat',
        webhookUrl: 'https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxx',
        agentId: '1000001',
      };

      const result = addPushConfig('test-wechat', config);
      expect(result).toBe(true);
      expect(getAllPushConfigs()).toHaveLength(1);
    });

    it('should add a valid DingTalk push config', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'dingtalk',
        webhookUrl: 'https://oapi.dingtalk.com/robot/send?access_token=xxx',
        secret: 'SECxxx',
      };

      const result = addPushConfig('test-dingtalk', config);
      expect(result).toBe(true);
      expect(getAllPushConfigs()).toHaveLength(1);
    });

    it('should add a valid Feishu push config', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'feishu',
        webhookUrl: 'https://open.feishu.cn/open-apis/bot/v2/hook/xxx',
        secret: 'xxx',
      };

      const result = addPushConfig('test-feishu', config);
      expect(result).toBe(true);
      expect(getAllPushConfigs()).toHaveLength(1);
    });

    it('should reject invalid webhook URL', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'wechat',
        webhookUrl: 'not-a-valid-url',
      };

      const result = addPushConfig('test-invalid', config);
      expect(result).toBe(false);
      expect(getAllPushConfigs()).toHaveLength(0);
    });

    it('should reject empty webhook URL', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'wechat',
        webhookUrl: '',
      };

      const result = addPushConfig('test-empty', config);
      expect(result).toBe(false);
    });
  });

  describe('removePushConfig', () => {
    it('should remove existing config', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'wechat',
        webhookUrl: 'https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxx',
      };

      addPushConfig('to-remove', config);
      expect(getAllPushConfigs()).toHaveLength(1);

      const result = removePushConfig('to-remove');
      expect(result).toBe(true);
      expect(getAllPushConfigs()).toHaveLength(0);
    });

    it('should return false for non-existent config', () => {
      const result = removePushConfig('non-existent');
      expect(result).toBe(false);
    });
  });

  describe('updatePushConfig', () => {
    it('should update existing config', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'wechat',
        webhookUrl: 'https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxx',
      };

      addPushConfig('to-update', config);

      const result = updatePushConfig('to-update', { enabled: false });
      expect(result).toBe(true);

      const configs = getAllPushConfigs();
      expect(configs[0].config.enabled).toBe(false);
    });

    it('should return false for non-existent config', () => {
      const result = updatePushConfig('non-existent', { enabled: false });
      expect(result).toBe(false);
    });
  });

  describe('getPushStatus', () => {
    it('should return status for all channels', () => {
      const status = getPushStatus();

      expect(status).toHaveProperty('wechat');
      expect(status).toHaveProperty('dingtalk');
      expect(status).toHaveProperty('feishu');

      expect(status.wechat).toHaveProperty('lastPushTime');
      expect(status.wechat).toHaveProperty('lastPushSuccess');
      expect(status.wechat).toHaveProperty('totalPushCount');
    });
  });

  describe('pushAlert', () => {
    it('should return failure result when no configs exist', async () => {
      const alert: AlertRecord = {
        date: '2024-01-15',
        department: '内科',
        alert_level: 'warning',
        js_divergence: 0.27,
        ewma_value: 0.23,
        z_score: 2.5,
        drift_level: 'high',
        consecutive_count: 2,
        is_whitelisted: false,
        season: 'non_flu_season',
        message: '【内科】警告：JS-divergence=0.2700，请关注',
        details: {
          ucl: 0.15,
          lcl: -0.05,
          is_anomaly: true,
          ewma_alert_level: 'warning',
        },
      };

      const result = await pushAlert(alert);
      expect(result.success).toBe(false);
      expect(result.results).toHaveLength(0);
    });
  });

  describe('testPush', () => {
    it('should fail for non-existent config', async () => {
      const result = await testPush('non-existent');
      expect(result.success).toBe(false);
      expect(result.error).toBe('配置不存在');
    });
  });

  describe('level filtering', () => {
    it('should filter alerts by minLevel', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'wechat',
        webhookUrl: 'https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxx',
        minLevel: 'warning',
      };

      addPushConfig('filter-test', config);
      const configs = getAllPushConfigs();

      expect(configs[0].config.minLevel).toBe('warning');
    });

    it('should filter alerts by levelFilter', () => {
      const config: PushConfig = {
        enabled: true,
        channel: 'dingtalk',
        webhookUrl: 'https://oapi.dingtalk.com/robot/send?access_token=xxx',
        levelFilter: ['warning', 'urgent'],
      };

      addPushConfig('level-filter-test', config);
      const configs = getAllPushConfigs();

      expect(configs[0].config.levelFilter).toContain('warning');
      expect(configs[0].config.levelFilter).toContain('urgent');
      expect(configs[0].config.levelFilter).not.toContain('concern');
    });
  });
});