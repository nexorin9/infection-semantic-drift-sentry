/**
 * Scheduled Task Manager
 * 门诊主诉语义漂移院感先行预警系统 - 定时任务管理
 */

import cron, { ScheduledTask } from 'node-cron';
import { spawn } from 'child_process';
import * as path from 'path';
import * as fs from 'fs';
import axios from 'axios';
import { ClinicRecord, DriftDetectResponse } from './types';
import { pushAlerts } from './services/push_notifier';

// Scheduler state
interface SchedulerState {
  isRunning: boolean;
  lastRunTime: string | null;
  nextRunTime: string | null;
  task: ScheduledTask | null;
  config: SchedulerConfig;
  webhookUrls: string[];
}

export interface SchedulerConfig {
  enabled: boolean;
  cronExpression: string;  // Default: '0 8 * * *' (daily at 8 AM)
  dataSourcePath?: string; // Path to data file for scheduled detection
  autoThreshold?: number;  // Auto-detect threshold
  department?: string;     // Optional department filter
}

interface ScheduledTaskResult {
  success: boolean;
  executionTime: string;
  results?: DriftDetectResponse;
  error?: string;
  alertsTriggered?: number;
}

const state: SchedulerState = {
  isRunning: false,
  lastRunTime: null,
  nextRunTime: null,
  task: null,
  config: {
    enabled: false,
    cronExpression: '0 8 * * *', // Daily at 8 AM
  },
  webhookUrls: [],
};

/**
 * Validate cron expression
 */
export function isValidCronExpression(expression: string): boolean {
  return cron.validate(expression);
}

/**
 * Get current scheduler state
 */
export function getSchedulerState(): {
  isRunning: boolean;
  lastRunTime: string | null;
  nextRunTime: string | null;
  config: SchedulerConfig;
  webhookUrls: string[];
} {
  return {
    isRunning: state.isRunning,
    lastRunTime: state.lastRunTime,
    nextRunTime: state.nextRunTime,
    config: state.config,
    webhookUrls: state.webhookUrls,
  };
}

/**
 * Update scheduler configuration
 */
export function updateSchedulerConfig(config: Partial<SchedulerConfig>): void {
  state.config = { ...state.config, ...config };

  // If cron expression changed and task is running, restart
  if (state.task && config.cronExpression) {
    stopScheduler();
    startScheduler();
  }
}

/**
 * Add webhook URL
 */
export function addWebhookUrl(url: string): boolean {
  try {
    new URL(url);
    if (!state.webhookUrls.includes(url)) {
      state.webhookUrls.push(url);
    }
    return true;
  } catch {
    return false;
  }
}

/**
 * Remove webhook URL
 */
export function removeWebhookUrl(url: string): boolean {
  const index = state.webhookUrls.indexOf(url);
  if (index !== -1) {
    state.webhookUrls.splice(index, 1);
    return true;
  }
  return false;
}

/**
 * Send webhook notification
 */
async function sendWebhookNotification(result: ScheduledTaskResult): Promise<void> {
  if (state.webhookUrls.length === 0) {
    return;
  }

  const payload = {
    event: 'scheduled_detection_completed',
    timestamp: result.executionTime,
    success: result.success,
    lastRunTime: state.lastRunTime,
    nextRunTime: state.nextRunTime,
    alertsTriggered: result.alertsTriggered || 0,
    results: result.results ? {
      total: result.results.statistics.total_alerts,
      byLevel: result.results.statistics.by_level,
    } : null,
    error: result.error,
  };

  const sendPromises = state.webhookUrls.map(async (url) => {
    try {
      await axios.post(url, payload, {
        timeout: 10000,
        headers: {
          'Content-Type': 'application/json',
          'X-Event-Type': 'scheduled_detection',
        },
      });
      console.log(`Webhook notification sent to ${url}`);
    } catch (err) {
      console.error(`Failed to send webhook to ${url}:`, err instanceof Error ? err.message : 'Unknown error');
    }
  });

  await Promise.allSettled(sendPromises);
}

/**
 * Run scheduled detection task
 */
async function runScheduledDetection(): Promise<ScheduledTaskResult> {
  const executionTime = new Date().toISOString();
  console.log(`[Scheduler] Starting scheduled detection at ${executionTime}`);

  try {
    // Check if data source path is configured
    if (state.config.dataSourcePath) {
      const dataPath = path.resolve(state.config.dataSourcePath);
      if (!fs.existsSync(dataPath)) {
        throw new Error(`Data source file not found: ${dataPath}`);
      }

      const rawData = fs.readFileSync(dataPath, 'utf-8');
      const data = JSON.parse(rawData);

      // Check data format
      if (!data.records || !Array.isArray(data.records)) {
        throw new Error('Invalid data format: records array not found');
      }

      // Call detection API internally
      const records: ClinicRecord[] = data.records;
      const threshold = state.config.autoThreshold || 0.15;

      // Run detection (reuse logic from drift routes)
      const result = await runDriftDetectionInternal(records, threshold);

      const alertsTriggered = result.results.filter(r => r.alert_level !== 'normal').length;
      console.log(`[Scheduler] Detection completed: ${alertsTriggered} alerts triggered`);

      return {
        success: true,
        executionTime,
        results: result,
        alertsTriggered,
      };
    } else {
      // No data source configured, generate sample data for demo
      console.log('[Scheduler] No data source configured, using sample data for demo');
      const sampleRecords = generateSampleRecords();
      const threshold = state.config.autoThreshold || 0.15;
      const result = await runDriftDetectionInternal(sampleRecords, threshold);

      const alertsTriggered = result.results.filter(r => r.alert_level !== 'normal').length;
      console.log(`[Scheduler] Demo detection completed: ${alertsTriggered} alerts triggered`);

      return {
        success: true,
        executionTime,
        results: result,
        alertsTriggered,
      };
    }
  } catch (err) {
    const errorMessage = err instanceof Error ? err.message : 'Unknown error';
    console.error(`[Scheduler] Detection failed: ${errorMessage}`);

    return {
      success: false,
      executionTime,
      error: errorMessage,
    };
  }
}

/**
 * Run drift detection internally (simplified version for scheduler)
 */
async function runDriftDetectionInternal(
  records: ClinicRecord[],
  threshold: number
): Promise<DriftDetectResponse> {
  const results: DriftDetectResponse['results'] = [];

  // Group records by date
  const recordsByDate: Record<string, ClinicRecord[]> = {};
  for (const record of records) {
    if (!recordsByDate[record.date]) {
      recordsByDate[record.date] = [];
    }
    recordsByDate[record.date].push(record);
  }

  const dates = Object.keys(recordsByDate).sort();
  const baselineEndIndex = Math.min(7, dates.length); // Use 7 days baseline for quick detection

  // Calculate baseline distribution
  let baselineTokens: Record<string, number> = {};
  let baselineTotal = 0;

  for (let i = 0; i < baselineEndIndex; i++) {
    const dateRecords = recordsByDate[dates[i]];
    for (const record of dateRecords) {
      const tokens = extractTokens(record.chief_complaint);
      for (const token of tokens) {
        baselineTokens[token] = (baselineTokens[token] || 0) + 1;
        baselineTotal++;
      }
    }
  }

  // Normalize baseline
  const baselineDist: Record<string, number> = {};
  for (const [token, count] of Object.entries(baselineTokens)) {
    baselineDist[token] = count / baselineTotal;
  }

  // Detect drift for each subsequent day
  let ewmaValue = 0;
  const lambda = 0.3;

  for (let i = baselineEndIndex; i < dates.length; i++) {
    const date = dates[i];
    const dateRecords = recordsByDate[date];

    // Calculate current distribution
    let currentTokens: Record<string, number> = {};
    let currentTotal = 0;
    const topTerms: string[] = [];

    for (const record of dateRecords) {
      const tokens = extractTokens(record.chief_complaint);
      for (const token of tokens) {
        currentTokens[token] = (currentTokens[token] || 0) + 1;
        currentTotal++;
      }
    }

    // Get top terms
    const sortedTokens = Object.entries(currentTokens)
      .sort((a, b) => b[1] - a[1]);
    for (let j = 0; j < Math.min(5, sortedTokens.length); j++) {
      topTerms.push(sortedTokens[j][0]);
    }

    // Normalize current
    const currentDist: Record<string, number> = {};
    for (const [token, count] of Object.entries(currentTokens)) {
      currentDist[token] = count / currentTotal;
    }

    // Calculate JS divergence
    const jsDivergence = calculateJSDivergence(baselineDist, currentDist);

    // Update EWMA
    ewmaValue = lambda * jsDivergence + (1 - lambda) * ewmaValue;

    // Determine alert level
    let alertLevel: 'normal' | 'concern' | 'warning' | 'urgent' = 'normal';
    let alertMessage = `【${state.config.department || '全院'}】正常运行，EWMA=${ewmaValue.toFixed(4)}`;

    if (jsDivergence > 0.35 || ewmaValue > 0.3) {
      alertLevel = 'urgent';
      alertMessage = `【${state.config.department || '全院'}】紧急：JS-divergence=${jsDivergence.toFixed(4)}，EWMA=${ewmaValue.toFixed(4)}，请立即关注！`;
    } else if (jsDivergence > 0.25 || ewmaValue > 0.2) {
      alertLevel = 'warning';
      alertMessage = `【${state.config.department || '全院'}】警告：JS-divergence=${jsDivergence.toFixed(4)}，EWMA=${ewmaValue.toFixed(4)}`;
    } else if (jsDivergence > threshold) {
      alertLevel = 'concern';
      alertMessage = `【${state.config.department || '全院'}】关注：JS-divergence=${jsDivergence.toFixed(4)}`;
    }

    results.push({
      date,
      department: state.config.department || '全院',
      js_divergence: Math.round(jsDivergence * 10000) / 10000,
      ewma_value: Math.round(ewmaValue * 10000) / 10000,
      ewma_ucl: 0.15,
      ewma_lcl: -0.05,
      is_anomaly: alertLevel !== 'normal',
      alert_level: alertLevel,
      alert_message: alertMessage,
      drift_level: alertLevel === 'normal' ? 'none' : alertLevel === 'concern' ? 'medium' : alertLevel === 'warning' ? 'high' : 'critical',
      top_terms: topTerms,
      record_count: dateRecords.length,
    });
  }

  return {
    success: true,
    results,
    statistics: {
      total_alerts: results.length,
      by_level: {
        normal: results.filter(r => r.alert_level === 'normal').length,
        concern: results.filter(r => r.alert_level === 'concern').length,
        warning: results.filter(r => r.alert_level === 'warning').length,
        urgent: results.filter(r => r.alert_level === 'urgent').length,
      },
      current_season: 'non_flu_season',
      whitelisted_departments: 0,
    },
    vocabulary_size: Object.keys(baselineTokens).length,
    baseline_days: baselineEndIndex,
  };
}

/**
 * Extract tokens from complaint text (simple word segmentation)
 */
function extractTokens(text: string): string[] {
  const stopWords = new Set(['的', '了', '和', '与', '或', '等', '有', '无', '数', '出现', '持续', '反复', '加重', '减轻']);

  const tokens: string[] = [];
  let currentToken = '';

  for (const char of text) {
    if (/[\u4e00-\u9fa5]/.test(char)) {
      currentToken += char;
    } else if (currentToken.length >= 2) {
      if (!stopWords.has(currentToken)) {
        tokens.push(currentToken);
      }
      currentToken = '';
    } else {
      currentToken = '';
    }
  }

  if (currentToken.length >= 2 && !stopWords.has(currentToken)) {
    tokens.push(currentToken);
  }

  return tokens;
}

/**
 * Calculate Jensen-Shannon divergence between two distributions
 */
function calculateJSDivergence(p: Record<string, number>, q: Record<string, number>): number {
  const allKeys = new Set([...Object.keys(p), ...Object.keys(q)]);
  const m: Record<string, number> = {};

  for (const key of allKeys) {
    m[key] = ((p[key] || 0) + (q[key] || 0)) / 2;
  }

  let klPM = 0;
  let klQM = 0;

  for (const key of allKeys) {
    const pVal = p[key] || 0;
    const mVal = m[key];

    if (pVal > 0 && mVal > 0) {
      klPM += pVal * Math.log(pVal / mVal);
    }
    const qVal = q[key] || 0;
    if (qVal > 0 && mVal > 0) {
      klQM += qVal * Math.log(qVal / mVal);
    }
  }

  return Math.sqrt((klPM + klQM) / 2);
}

/**
 * Generate sample records for demo/testing
 */
function generateSampleRecords(): ClinicRecord[] {
  const records: ClinicRecord[] = [];
  const departments = ['内科', '儿科', '急诊科', '感染科'];
  const symptoms = [
    '发热', '咳嗽', '腹泻', '呕吐', '皮疹', '头痛', '乏力', '咽痛',
    '腹痛', '恶心', '胸闷', '气促', '关节痛', '肌肉酸痛', '流涕',
  ];

  const now = new Date();

  for (let i = 30; i >= 0; i--) {
    const date = new Date(now);
    date.setDate(date.getDate() - i);
    const dateStr = date.toISOString().split('T')[0];

    // Generate 10-30 records per day
    const recordCount = Math.floor(Math.random() * 20) + 10;

    for (let j = 0; j < recordCount; j++) {
      const dept = departments[Math.floor(Math.random() * departments.length)];
      // Random symptom combination
      const symptomCount = Math.floor(Math.random() * 3) + 1;
      const complaintTerms: string[] = [];
      for (let k = 0; k < symptomCount; k++) {
        complaintTerms.push(symptoms[Math.floor(Math.random() * symptoms.length)]);
      }
      const chiefComplaint = complaintTerms.join('、');

      records.push({
        date: dateStr,
        department: dept,
        chief_complaint: chiefComplaint,
        visit_type: Math.random() > 0.8 ? '复诊' : '门诊',
      });
    }
  }

  return records;
}

/**
 * Start the scheduler
 */
export function startScheduler(): boolean {
  if (state.isRunning) {
    console.log('[Scheduler] Already running');
    return true;
  }

  if (!state.config.enabled) {
    console.log('[Scheduler] Scheduler is disabled');
    return false;
  }

  if (!isValidCronExpression(state.config.cronExpression)) {
    console.error(`[Scheduler] Invalid cron expression: ${state.config.cronExpression}`);
    return false;
  }

  try {
    state.task = cron.schedule(state.config.cronExpression, async () => {
      console.log('[Scheduler] Triggering scheduled detection...');
      const result = await runScheduledDetection();
      state.lastRunTime = result.executionTime;

      // Calculate next run time
      if (state.task) {
        // Get cron pattern to estimate next run
        const cronParts = state.config.cronExpression.split(' ');
        if (cronParts.length === 5) {
          const [minute, hour] = cronParts;
          const now = new Date();
          const next = new Date(now);
          next.setHours(parseInt(hour), parseInt(minute), 0, 0);
          if (next <= now) {
            next.setDate(next.getDate() + 1);
          }
          state.nextRunTime = next.toISOString();
        }
      }

      // Send webhook notifications
      await sendWebhookNotification(result);

      // Push alerts to configured channels (WeChat, DingTalk, Feishu)
      if (result.success && result.results && result.results.results) {
        const nonNormalAlerts = result.results.results
          .filter(r => r.alert_level !== 'normal')
          .map(r => ({
            date: r.date,
            department: r.department,
            alert_level: r.alert_level,
            js_divergence: r.js_divergence,
            ewma_value: r.ewma_value,
            z_score: 0, // Simplified, not calculated in scheduler
            drift_level: r.drift_level,
            consecutive_count: 0,
            is_whitelisted: false,
            season: 'non_flu_season' as const,
            message: r.alert_message,
            details: {
              ucl: r.ewma_ucl,
              lcl: r.ewma_lcl,
              is_anomaly: r.is_anomaly,
              ewma_alert_level: r.alert_level,
            },
          }));

        if (nonNormalAlerts.length > 0) {
          const pushResult = await pushAlerts(nonNormalAlerts);
          console.log(`[Scheduler] Push result: ${pushResult.pushed}/${pushResult.total} alerts pushed`);
        }
      }
    }, {
      scheduled: true,
      timezone: 'Asia/Shanghai',
    });

    state.isRunning = true;
    console.log(`[Scheduler] Started with cron: ${state.config.cronExpression}`);
    return true;
  } catch (err) {
    console.error('[Scheduler] Failed to start:', err instanceof Error ? err.message : 'Unknown error');
    return false;
  }
}

/**
 * Stop the scheduler
 */
export function stopScheduler(): boolean {
  if (!state.isRunning || !state.task) {
    console.log('[Scheduler] Not running');
    return true;
  }

  try {
    state.task.stop();
    state.task = null;
    state.isRunning = false;
    state.nextRunTime = null;
    console.log('[Scheduler] Stopped');
    return true;
  } catch (err) {
    console.error('[Scheduler] Failed to stop:', err instanceof Error ? err.message : 'Unknown error');
    return false;
  }
}

/**
 * Manually trigger a scheduled detection run
 */
export async function triggerManualRun(): Promise<ScheduledTaskResult> {
  console.log('[Scheduler] Manual trigger initiated');
  const result = await runScheduledDetection();
  state.lastRunTime = result.executionTime;
  await sendWebhookNotification(result);

  // Push alerts to configured channels (WeChat, DingTalk, Feishu)
  if (result.success && result.results && result.results.results) {
    const nonNormalAlerts = result.results.results
      .filter(r => r.alert_level !== 'normal')
      .map(r => ({
        date: r.date,
        department: r.department,
        alert_level: r.alert_level,
        js_divergence: r.js_divergence,
        ewma_value: r.ewma_value,
        z_score: 0,
        drift_level: r.drift_level,
        consecutive_count: 0,
        is_whitelisted: false,
        season: 'non_flu_season' as const,
        message: r.alert_message,
        details: {
          ucl: r.ewma_ucl,
          lcl: r.ewma_lcl,
          is_anomaly: r.is_anomaly,
          ewma_alert_level: r.alert_level,
        },
      }));

    if (nonNormalAlerts.length > 0) {
      await pushAlerts(nonNormalAlerts);
    }
  }

  return result;
}
