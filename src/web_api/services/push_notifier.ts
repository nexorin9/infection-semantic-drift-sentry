/**
 * Push Notification Service
 * 支持微信企业号、钉钉、飞书机器人推送
 */

import axios, { AxiosError } from 'axios';
import { AlertRecord, AlertLevel } from '../types';

// 推送配置接口
export interface PushConfig {
  enabled: boolean;
  channel: 'wechat' | 'dingtalk' | 'feishu';
  webhookUrl: string;
  secret?: string;           // 签名密钥（钉钉、飞书）
  agentId?: string;          // 企业微信 agent_id
  mentionList?: string[];   // 需要 @ 的用户 ID 列表
  mentionPhones?: string[]; // 需要 @ 的手机号列表
  levelFilter?: AlertLevel[]; // 只推送特定等级的告警
  minLevel?: AlertLevel;     // 最小推送等级
}

// 推送状态
interface PushStatus {
  lastPushTime: string | null;
  lastPushSuccess: boolean;
  lastPushError: string | null;
  totalPushCount: number;
  failedPushCount: number;
}

// 推送通道状态
interface ChannelStatus {
  wechat: PushStatus;
  dingtalk: PushStatus;
  feishu: PushStatus;
}

// 全局推送配置状态
const pushConfigs: Map<string, PushConfig> = new Map();
const channelStatus: ChannelStatus = {
  wechat: { lastPushTime: null, lastPushSuccess: false, lastPushError: null, totalPushCount: 0, failedPushCount: 0 },
  dingtalk: { lastPushTime: null, lastPushSuccess: false, lastPushError: null, totalPushCount: 0, failedPushCount: 0 },
  feishu: { lastPushTime: null, lastPushSuccess: false, lastPushError: null, totalPushCount: 0, failedPushCount: 0 },
};

/**
 * 添加推送配置
 */
export function addPushConfig(id: string, config: PushConfig): boolean {
  if (!config.webhookUrl) {
    return false;
  }
  try {
    new URL(config.webhookUrl);
    pushConfigs.set(id, { ...config, enabled: true });
    return true;
  } catch {
    return false;
  }
}

/**
 * 移除推送配置
 */
export function removePushConfig(id: string): boolean {
  return pushConfigs.delete(id);
}

/**
 * 获取所有推送配置
 */
export function getAllPushConfigs(): Array<{ id: string; config: PushConfig }> {
  return Array.from(pushConfigs.entries()).map(([id, config]) => ({ id, config }));
}

/**
 * 获取推送状态
 */
export function getPushStatus(): ChannelStatus {
  return channelStatus;
}

/**
 * 更新推送配置
 */
export function updatePushConfig(id: string, updates: Partial<PushConfig>): boolean {
  const existing = pushConfigs.get(id);
  if (!existing) {
    return false;
  }
  pushConfigs.set(id, { ...existing, ...updates });
  return true;
}

/**
 * 告警等级颜色映射
 */
function getLevelColor(level: AlertLevel): string {
  const colors: Record<AlertLevel, string> = {
    normal: '#52c41a',    // 绿色
    concern: '#faad14',  // 黄色
    warning: '#fa8c16',   // 橙色
    urgent: '#ff4d4f',    // 红色
  };
  return colors[level];
}

/**
 * 告警等级中文名称
 */
function getLevelName(level: AlertLevel): string {
  const names: Record<AlertLevel, string> = {
    normal: '正常',
    concern: '关注',
    warning: '警告',
    urgent: '紧急',
  };
  return names[level];
}

/**
 * 格式化告警消息
 */
function formatAlertMessage(alert: AlertRecord): string {
  const levelName = getLevelName(alert.alert_level);
  const color = getLevelColor(alert.alert_level);

  let message = `【${alert.department}】${alert.message}\n`;
  message += `等级: ${levelName}\n`;
  message += `JS-divergence: ${alert.js_divergence.toFixed(4)}\n`;
  message += `EWMA: ${alert.ewma_value.toFixed(4)}\n`;
  message += `时间: ${alert.date}`;

  return message;
}

/**
 * 推送单条告警到微信企业号
 */
async function pushToWeChat(config: PushConfig, alert: AlertRecord): Promise<boolean> {
  const levelName = getLevelName(alert.alert_level);
  const color = getLevelColor(alert.alert_level);

  const payload = {
    agent_id: config.agentId || process.env.WECHAT_AGENT_ID || '',
    msgtype: 'markdown',
    markdown: {
      content: `### ${alert.department} - ${levelName}告警\n` +
        `> ${alert.message}\n\n` +
        `| 指标 | 值 |\n` +
        `|:---|:---|\n` +
        `| JS-divergence | ${alert.js_divergence.toFixed(4)} |\n` +
        `| EWMA | ${alert.ewma_value.toFixed(4)} |\n` +
        `| Z-score | ${alert.z_score.toFixed(2)} |\n` +
        `| 时间 | ${alert.date} |\n\n` +
        `${alert.is_whitelisted ? '> ⚠️ 该科室在白名单中' : ''}`,
    },
    mentioned_list: config.mentionList || [],
    mentioned_mobile_list: config.mentionPhones || [],
  };

  try {
    await axios.post(config.webhookUrl, payload, {
      timeout: 10000,
      headers: { 'Content-Type': 'application/json' },
    });
    return true;
  } catch (err) {
    const error = err as AxiosError;
    throw new Error(`微信推送失败: ${error.message}`);
  }
}

/**
 * 推送告警到钉钉
 */
async function pushToDingTalk(config: PushConfig, alert: AlertRecord): Promise<boolean> {
  const levelName = getLevelName(alert.alert_level);
  const color = getLevelColor(alert.alert_level);

  // 钉钉自定义机器人需要签名
  let sign: string | undefined;
  if (config.secret) {
    const crypto = require('crypto');
    const timestamp = Date.now();
    const stringToSign = `${timestamp}\n${config.secret}`;
    const hmac = crypto.createHmac('sha256', config.secret);
    hmac.update(stringToSign);
    sign = encodeURIComponent(hmac.digest('base64'));
  }

  const payload = {
    msgtype: 'markdown',
    markdown: {
      title: `${alert.department} - ${levelName}告警`,
      text: `### ${alert.department} - ${levelName}告警\n` +
        `> ${alert.message}\n\n` +
        `**指标详情**\n\n` +
        `- JS-divergence: ${alert.js_divergence.toFixed(4)}\n` +
        `- EWMA: ${alert.ewma_value.toFixed(4)}\n` +
        `- Z-score: ${alert.z_score.toFixed(2)}\n` +
        `- 时间: ${alert.date}\n\n` +
        `${alert.is_whitelisted ? '> ⚠️ 该科室在白名单中' : ''}`,
    },
  };

  const url = config.secret
    ? `${config.webhookUrl}&timestamp=${Date.now()}&sign=${sign}`
    : config.webhookUrl;

  try {
    await axios.post(url, payload, {
      timeout: 10000,
      headers: { 'Content-Type': 'application/json' },
    });
    return true;
  } catch (err) {
    const error = err as AxiosError;
    throw new Error(`钉钉推送失败: ${error.message}`);
  }
}

/**
 * 推送告警到飞书
 */
async function pushToFeishu(config: PushConfig, alert: AlertRecord): Promise<boolean> {
  const levelName = getLevelName(alert.alert_level);
  const color = getLevelColor(alert.alert_level);

  const payload = {
    msg_type: 'interactive',
    card: {
      header: {
        title: {
          tag: 'plain_text',
          content: `${alert.department} - ${levelName}告警`,
        },
        template: alert.alert_level === 'urgent' ? 'red' :
                  alert.alert_level === 'warning' ? 'orange' :
                  alert.alert_level === 'concern' ? 'yellow' : 'green',
      },
      elements: [
        {
          tag: 'div',
          text: {
            tag: 'lark_md',
            content: `> ${alert.message}`,
          },
        },
        {
          tag: 'hr',
        },
        {
          tag: 'note',
          elements: [
            {
              tag: 'plain_text',
              content: `JS: ${alert.js_divergence.toFixed(4)} | EWMA: ${alert.ewma_value.toFixed(4)} | Z: ${alert.z_score.toFixed(2)}`,
            },
          ],
        },
      ],
    },
  };

  try {
    await axios.post(config.webhookUrl, payload, {
      timeout: 10000,
      headers: { 'Content-Type': 'application/json' },
    });
    return true;
  } catch (err) {
    const error = err as AxiosError;
    throw new Error(`飞书推送失败: ${error.message}`);
  }
}

/**
 * 推送告警到指定通道
 */
async function pushToChannel(config: PushConfig, alert: AlertRecord): Promise<boolean> {
  switch (config.channel) {
    case 'wechat':
      return pushToWeChat(config, alert);
    case 'dingtalk':
      return pushToDingTalk(config, alert);
    case 'feishu':
      return pushToFeishu(config, alert);
    default:
      throw new Error(`未知的推送通道: ${config.channel}`);
  }
}

/**
 * 推送告警到所有已配置的平台
 */
export async function pushAlert(alert: AlertRecord): Promise<{
  success: boolean;
  results: Array<{ channel: string; success: boolean; error?: string }>;
}> {
  const results: Array<{ channel: string; success: boolean; error?: string }> = [];

  // 过滤告警等级
  const shouldPush = (config: PushConfig): boolean => {
    if (config.minLevel) {
      const levels: AlertLevel[] = ['normal', 'concern', 'warning', 'urgent'];
      const alertLevelIndex = levels.indexOf(alert.alert_level);
      const minLevelIndex = levels.indexOf(config.minLevel);
      if (alertLevelIndex < minLevelIndex) {
        return false;
      }
    }
    if (config.levelFilter && config.levelFilter.length > 0) {
      if (!config.levelFilter.includes(alert.alert_level)) {
        return false;
      }
    }
    return true;
  };

  // 推送到所有配置
  for (const [id, config] of pushConfigs.entries()) {
    if (!config.enabled) {
      continue;
    }

    if (!shouldPush(config)) {
      continue;
    }

    const channel = config.channel;
    const status = channelStatus[channel];

    try {
      await pushToChannel(config, alert);
      status.lastPushTime = new Date().toISOString();
      status.lastPushSuccess = true;
      status.lastPushError = null;
      status.totalPushCount++;
      results.push({ channel, success: true });
      console.log(`[Push] ${channel} 推送成功 (配置ID: ${id})`);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : '未知错误';
      status.lastPushTime = new Date().toISOString();
      status.lastPushSuccess = false;
      status.lastPushError = errorMessage;
      status.failedPushCount++;
      results.push({ channel, success: false, error: errorMessage });
      console.error(`[Push] ${channel} 推送失败 (配置ID: ${id}): ${errorMessage}`);
    }
  }

  const success = results.some(r => r.success);
  return { success, results };
}

/**
 * 推送多条告警（批量）
 */
export async function pushAlerts(alerts: AlertRecord[]): Promise<{
  success: boolean;
  total: number;
  pushed: number;
  results: Array<{ channel: string; success: boolean; error?: string }>;
}> {
  let pushed = 0;
  const allResults: Array<{ channel: string; success: boolean; error?: string }> = [];

  for (const alert of alerts) {
    const result = await pushAlert(alert);
    if (result.success) {
      pushed++;
    }
    allResults.push(...result.results);
  }

  return {
    success: pushed > 0,
    total: alerts.length,
    pushed,
    results: allResults,
  };
}

/**
 * 测试推送（发送测试消息）
 */
export async function testPush(configId: string): Promise<{
  success: boolean;
  channel: string;
  error?: string;
}> {
  const config = pushConfigs.get(configId);
  if (!config) {
    return { success: false, channel: 'unknown', error: '配置不存在' };
  }

  const testAlert: AlertRecord = {
    date: new Date().toISOString(),
    department: '测试科室',
    alert_level: 'warning',
    js_divergence: 0.27,
    ewma_value: 0.23,
    z_score: 2.5,
    drift_level: 'high',
    consecutive_count: 2,
    is_whitelisted: false,
    season: 'non_flu_season',
    message: '【测试科室】警告：这是一条测试消息，用于验证推送配置是否正确',
    details: {
      ucl: 0.15,
      lcl: -0.05,
      is_anomaly: true,
      ewma_alert_level: 'warning',
    },
  };

  try {
    await pushToChannel(config, testAlert);
    return { success: true, channel: config.channel };
  } catch (err) {
    const error = err instanceof Error ? err.message : '未知错误';
    return { success: false, channel: config.channel, error };
  }
}

/**
 * 清除所有推送配置
 */
export function clearAllPushConfigs(): void {
  pushConfigs.clear();
}