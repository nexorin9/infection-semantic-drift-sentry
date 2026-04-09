/**
 * Push Notification Routes
 * 告警推送配置管理
 */

import { Router, Request, Response } from 'express';
import { v4 as uuidv4 } from 'uuid';
import {
  addPushConfig,
  removePushConfig,
  getAllPushConfigs,
  getPushStatus,
  updatePushConfig,
  testPush,
  pushAlert,
  pushAlerts,
  clearAllPushConfigs,
  PushConfig,
} from '../services/push_notifier';
import { AlertRecord } from '../types';

const router = Router();

/**
 * 获取所有推送配置
 * GET /api/push/configs
 */
router.get('/configs', (req: Request, res: Response) => {
  const configs = getAllPushConfigs();

  res.json({
    success: true,
    configs: configs.map(({ id, config }) => ({
      id,
      enabled: config.enabled,
      channel: config.channel,
      webhookUrl: maskWebhookUrl(config.webhookUrl),
      hasSecret: !!config.secret,
      hasAgentId: !!config.agentId,
      mentionCount: (config.mentionList?.length || 0) + (config.mentionPhones?.length || 0),
      levelFilter: config.levelFilter,
      minLevel: config.minLevel,
    })),
    total: configs.length,
  });
});

/**
 * 添加推送配置
 * POST /api/push/configs
 */
router.post('/configs', (req: Request, res: Response) => {
  const {
    channel,
    webhookUrl,
    secret,
    agentId,
    mentionList,
    mentionPhones,
    levelFilter,
    minLevel,
  } = req.body as {
    channel: 'wechat' | 'dingtalk' | 'feishu';
    webhookUrl: string;
    secret?: string;
    agentId?: string;
    mentionList?: string[];
    mentionPhones?: string[];
    levelFilter?: string[];
    minLevel?: string;
  };

  if (!channel || !webhookUrl) {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_PARAMS',
        message: 'channel and webhookUrl are required',
      },
    });
    return;
  }

  if (!['wechat', 'dingtalk', 'feishu'].includes(channel)) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_CHANNEL',
        message: 'channel must be one of: wechat, dingtalk, feishu',
      },
    });
    return;
  }

  const config: PushConfig = {
    enabled: true,
    channel,
    webhookUrl,
    secret,
    agentId,
    mentionList,
    mentionPhones,
    levelFilter: levelFilter as any,
    minLevel: minLevel as any,
  };

  const id = uuidv4();
  const success = addPushConfig(id, config);

  if (!success) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_WEBHOOK_URL',
        message: 'webhookUrl is not a valid URL',
      },
    });
    return;
  }

  res.json({
    success: true,
    message: `${getChannelName(channel)} 推送配置已添加`,
    id,
  });
});

/**
 * 更新推送配置
 * PUT /api/push/configs/:id
 */
router.put('/configs/:id', (req: Request, res: Response) => {
  const { id } = req.params;
  const updates = req.body as Partial<PushConfig>;

  // 禁止通过更新接口修改 webhookUrl（需要重新验证）
  if (updates.webhookUrl) {
    res.status(400).json({
      success: false,
      error: {
        code: 'WEBHOOK_URL_NOT_UPDATABLE',
        message: 'webhookUrl cannot be updated via this endpoint. Please remove and re-add.',
      },
    });
    return;
  }

  const success = updatePushConfig(id, updates);

  if (!success) {
    res.status(404).json({
      success: false,
      error: {
        code: 'CONFIG_NOT_FOUND',
        message: `Push config with id '${id}' not found`,
      },
    });
    return;
  }

  res.json({
    success: true,
    message: '推送配置已更新',
  });
});

/**
 * 删除推送配置
 * DELETE /api/push/configs/:id
 */
router.delete('/configs/:id', (req: Request, res: Response) => {
  const { id } = req.params;
  const success = removePushConfig(id);

  if (!success) {
    res.status(404).json({
      success: false,
      error: {
        code: 'CONFIG_NOT_FOUND',
        message: `Push config with id '${id}' not found`,
      },
    });
    return;
  }

  res.json({
    success: true,
    message: '推送配置已删除',
  });
});

/**
 * 获取推送状态
 * GET /api/push/status
 */
router.get('/status', (req: Request, res: Response) => {
  const status = getPushStatus();

  res.json({
    success: true,
    status,
  });
});

/**
 * 测试推送
 * POST /api/push/test/:id
 */
router.post('/test/:id', async (req: Request, res: Response) => {
  const { id } = req.params;
  const result = await testPush(id);

  if (!result.success) {
    res.status(400).json({
      success: false,
      error: {
        code: 'TEST_FAILED',
        message: result.error || '测试推送失败',
      },
      channel: result.channel,
    });
    return;
  }

  res.json({
    success: true,
    message: `${getChannelName(result.channel)} 测试推送成功`,
    channel: result.channel,
  });
});

/**
 * 手动推送告警
 * POST /api/push/send
 */
router.post('/send', async (req: Request, res: Response) => {
  const { alert } = req.body as { alert: AlertRecord };

  if (!alert) {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_ALERT',
        message: 'alert is required in request body',
      },
    });
    return;
  }

  const result = await pushAlert(alert);

  res.json({
    success: result.success,
    message: result.success ? '告警推送成功' : '告警推送失败（所有通道）',
    results: result.results,
  });
});

/**
 * 批量推送告警
 * POST /api/push/send-batch
 */
router.post('/send-batch', async (req: Request, res: Response) => {
  const { alerts } = req.body as { alerts: AlertRecord[] };

  if (!alerts || !Array.isArray(alerts) || alerts.length === 0) {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_ALERTS',
        message: 'alerts array is required in request body',
      },
    });
    return;
  }

  const result = await pushAlerts(alerts);

  res.json({
    success: result.success,
    message: `已推送 ${result.pushed}/${result.total} 条告警`,
    total: result.total,
    pushed: result.pushed,
    results: result.results,
  });
});

/**
 * 清除所有推送配置（谨慎使用）
 * DELETE /api/push/configs
 */
router.delete('/configs-all', (req: Request, res: Response) => {
  const { confirm } = req.body as { confirm?: boolean };

  if (!confirm) {
    res.status(400).json({
      success: false,
      error: {
        code: 'CONFIRMATION_REQUIRED',
        message: 'Please confirm deletion by setting confirm: true in request body',
      },
    });
    return;
  }

  clearAllPushConfigs();

  res.json({
    success: true,
    message: '已清除所有推送配置',
  });
});

/**
 * 获取支持的通道列表
 * GET /api/push/channels
 */
router.get('/channels', (req: Request, res: Response) => {
  res.json({
    success: true,
    channels: [
      {
        id: 'wechat',
        name: '企业微信',
        description: '通过企业微信机器人推送告警消息',
        requiredFields: ['webhookUrl'],
        optionalFields: ['agentId', 'mentionList', 'mentionPhones', 'minLevel'],
      },
      {
        id: 'dingtalk',
        name: '钉钉',
        description: '通过钉钉自定义机器人推送告警消息',
        requiredFields: ['webhookUrl'],
        optionalFields: ['secret', 'mentionPhones', 'minLevel'],
      },
      {
        id: 'feishu',
        name: '飞书',
        description: '通过飞书自定义机器人推送告警消息',
        requiredFields: ['webhookUrl'],
        optionalFields: ['secret', 'minLevel'],
      },
    ],
  });
});

/**
 * Helper: 获取通道名称
 */
function getChannelName(channel: string): string {
  const names: Record<string, string> = {
    wechat: '企业微信',
    dingtalk: '钉钉',
    feishu: '飞书',
  };
  return names[channel] || channel;
}

/**
 * Helper: 脱敏 Webhook URL
 */
function maskWebhookUrl(url: string): string {
  try {
    const parsed = new URL(url);
    if (parsed.pathname.length > 10) {
      return `${parsed.origin}${parsed.pathname.slice(0, 10)}...${parsed.pathname.slice(-5)}`;
    }
    return url;
  } catch {
    return url;
  }
}

export default router;