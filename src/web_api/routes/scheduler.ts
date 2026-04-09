/**
 * Scheduler routes
 * 定时任务管理 API
 */

import { Router, Request, Response } from 'express';
import {
  getSchedulerState,
  updateSchedulerConfig,
  addWebhookUrl,
  removeWebhookUrl,
  startScheduler,
  stopScheduler,
  triggerManualRun,
  isValidCronExpression,
} from '../scheduler';
import { SchedulerConfig } from '../scheduler';

const router = Router();

/**
 * GET /api/scheduler/status
 * Get scheduler status
 */
router.get('/status', (req: Request, res: Response) => {
  const state = getSchedulerState();
  res.json({
    success: true,
    ...state,
  });
});

/**
 * POST /api/scheduler/config
 * Update scheduler configuration
 */
router.post('/config', (req: Request, res: Response) => {
  const config: Partial<SchedulerConfig> = req.body;

  // Validate cron expression if provided
  if (config.cronExpression && !isValidCronExpression(config.cronExpression)) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_CRON_EXPRESSION',
        message: `Invalid cron expression: ${config.cronExpression}`,
      },
    });
    return;
  }

  // Validate enabled flag
  if (typeof config.enabled !== 'undefined' && typeof config.enabled !== 'boolean') {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_ENABLED_FLAG',
        message: 'enabled must be a boolean',
      },
    });
    return;
  }

  const currentState = getSchedulerState();
  const wasEnabled = currentState.config.enabled;

  updateSchedulerConfig(config);

  // Handle enable/disable
  if (config.enabled === true && !wasEnabled) {
    startScheduler();
  } else if (config.enabled === false && wasEnabled) {
    stopScheduler();
  }

  const newState = getSchedulerState();
  res.json({
    success: true,
    message: 'Scheduler configuration updated',
    config: newState.config,
  });
});

/**
 * POST /api/scheduler/start
 * Start the scheduler
 */
router.post('/start', (req: Request, res: Response) => {
  const currentState = getSchedulerState();

  if (currentState.isRunning) {
    res.json({
      success: true,
      message: 'Scheduler already running',
      state: currentState,
    });
    return;
  }

  // Enable if not already
  if (!currentState.config.enabled) {
    updateSchedulerConfig({ enabled: true });
  }

  const success = startScheduler();

  if (success) {
    res.json({
      success: true,
      message: 'Scheduler started',
      state: getSchedulerState(),
    });
  } else {
    res.status(500).json({
      success: false,
      error: {
        code: 'START_FAILED',
        message: 'Failed to start scheduler',
      },
    });
  }
});

/**
 * POST /api/scheduler/stop
 * Stop the scheduler
 */
router.post('/stop', (req: Request, res: Response) => {
  const currentState = getSchedulerState();

  if (!currentState.isRunning) {
    res.json({
      success: true,
      message: 'Scheduler not running',
      state: currentState,
    });
    return;
  }

  const success = stopScheduler();

  if (success) {
    res.json({
      success: true,
      message: 'Scheduler stopped',
      state: getSchedulerState(),
    });
  } else {
    res.status(500).json({
      success: false,
      error: {
        code: 'STOP_FAILED',
        message: 'Failed to stop scheduler',
      },
    });
  }
});

/**
 * POST /api/scheduler/trigger
 * Manually trigger a detection run
 */
router.post('/trigger', async (req: Request, res: Response) => {
  try {
    const result = await triggerManualRun();

    res.json({
      success: true,
      message: 'Manual detection triggered',
      result: {
        success: result.success,
        executionTime: result.executionTime,
        alertsTriggered: result.alertsTriggered,
        error: result.error,
      },
    });
  } catch (err) {
    res.status(500).json({
      success: false,
      error: {
        code: 'TRIGGER_FAILED',
        message: err instanceof Error ? err.message : 'Unknown error',
      },
    });
  }
});

/**
 * POST /api/scheduler/webhooks
 * Add a webhook URL
 */
router.post('/webhooks', (req: Request, res: Response) => {
  const { url } = req.body;

  if (!url || typeof url !== 'string') {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_URL',
        message: 'Webhook URL is required',
      },
    });
    return;
  }

  const success = addWebhookUrl(url);

  if (success) {
    res.json({
      success: true,
      message: 'Webhook URL added',
      webhookUrls: getSchedulerState().webhookUrls,
    });
  } else {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_URL',
        message: 'Invalid webhook URL format',
      },
    });
  }
});

/**
 * DELETE /api/scheduler/webhooks/:url
 * Remove a webhook URL
 */
router.delete('/webhooks/:url', (req: Request, res: Response) => {
  const { url } = req.params;

  if (!url) {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_URL',
        message: 'Webhook URL is required',
      },
    });
    return;
  }

  // URL decode the URL
  const decodedUrl = decodeURIComponent(url);
  const success = removeWebhookUrl(decodedUrl);

  if (success) {
    res.json({
      success: true,
      message: 'Webhook URL removed',
      webhookUrls: getSchedulerState().webhookUrls,
    });
  } else {
    res.status(404).json({
      success: false,
      error: {
        code: 'URL_NOT_FOUND',
        message: 'Webhook URL not found',
      },
    });
  }
});

/**
 * GET /api/scheduler/webhooks
 * List webhook URLs
 */
router.get('/webhooks', (req: Request, res: Response) => {
  res.json({
    success: true,
    webhookUrls: getSchedulerState().webhookUrls,
  });
});

/**
 * GET /api/scheduler/cron-formats
 * Get example cron expressions
 */
router.get('/cron-formats', (req: Request, res: Response) => {
  res.json({
    success: true,
    examples: [
      { expression: '0 8 * * *', description: 'Daily at 8:00 AM' },
      { expression: '0 9 * * 1-5', description: 'Weekdays at 9:00 AM' },
      { expression: '0 */4 * * *', description: 'Every 4 hours' },
      { expression: '0 0 * * *', description: 'Daily at midnight' },
      { expression: '30 7 * * *', description: 'Daily at 7:30 AM' },
      { expression: '0 6,18 * * *', description: 'Twice daily at 6:00 AM and 6:00 PM' },
    ],
  });
});

export default router;
