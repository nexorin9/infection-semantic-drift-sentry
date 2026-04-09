/**
 * Alert history routes
 */

import { Router, Request, Response } from 'express';
import { AlertHistoryQuery, AlertRecord, AlertLevel } from '../types';

const router = Router();

// In-memory alert storage (in production, this would be a database)
let alertHistory: AlertRecord[] = [];

/**
 * POST /api/alert/history
 * Add a new alert to history (called internally after drift detection)
 */
router.post('/history', (req: Request, res: Response) => {
  const { alert } = req.body as { alert: AlertRecord };

  if (!alert) {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_ALERT',
        message: 'Alert record is required in request body',
      },
    });
    return;
  }

  alertHistory.push(alert);

  // Keep only last 10000 alerts
  if (alertHistory.length > 10000) {
    alertHistory = alertHistory.slice(-10000);
  }

  res.json({
    success: true,
    message: 'Alert added to history',
    total: alertHistory.length,
  });
});

/**
 * GET /api/alert/history
 * Query historical alerts with filters
 */
router.get('/history', (req: Request, res: Response) => {
  const query = req.validatedQuery as AlertHistoryQuery;

  let filteredAlerts = [...alertHistory];

  // Filter by department
  if (query.department) {
    filteredAlerts = filteredAlerts.filter(a => a.department === query.department);
  }

  // Filter by level
  if (query.level) {
    filteredAlerts = filteredAlerts.filter(a => a.alert_level === query.level);
  }

  // Filter by date range
  if (query.start_date) {
    filteredAlerts = filteredAlerts.filter(a => a.date >= query.start_date!);
  }
  if (query.end_date) {
    filteredAlerts = filteredAlerts.filter(a => a.date <= query.end_date!);
  }

  // Sort by date descending
  filteredAlerts.sort((a, b) => b.date.localeCompare(a.date));

  // Apply limit
  const limit = query.limit || 100;
  const pagedAlerts = filteredAlerts.slice(0, limit);

  // Calculate statistics
  const statistics = {
    total_alerts: filteredAlerts.length,
    by_level: {
      normal: filteredAlerts.filter(a => a.alert_level === 'normal').length,
      concern: filteredAlerts.filter(a => a.alert_level === 'concern').length,
      warning: filteredAlerts.filter(a => a.alert_level === 'warning').length,
      urgent: filteredAlerts.filter(a => a.alert_level === 'urgent').length,
    } as Record<AlertLevel, number>,
    current_season: 'non_flu_season' as const,
    whitelisted_departments: new Set(filteredAlerts.filter(a => a.is_whitelisted).map(a => a.department)).size,
  };

  res.json({
    success: true,
    alerts: pagedAlerts,
    total: filteredAlerts.length,
    statistics,
  });
});

/**
 * GET /api/alert/statistics
 * Get alert statistics summary
 */
router.get('/statistics', (req: Request, res: Response) => {
  const departments = [...new Set(alertHistory.map(a => a.department))];
  const byDepartment: Record<string, number> = {};

  for (const dept of departments) {
    byDepartment[dept] = alertHistory.filter(a => a.department === dept).length;
  }

  const byLevel = {
    normal: alertHistory.filter(a => a.alert_level === 'normal').length,
    concern: alertHistory.filter(a => a.alert_level === 'concern').length,
    warning: alertHistory.filter(a => a.alert_level === 'warning').length,
    urgent: alertHistory.filter(a => a.alert_level === 'urgent').length,
  };

  const urgentAlerts = alertHistory.filter(a => a.alert_level === 'urgent');
  const recentUrgent = urgentAlerts.slice(-24); // Last 24 urgent alerts

  res.json({
    success: true,
    statistics: {
      total_alerts: alertHistory.length,
      by_level: byLevel,
      by_department: byDepartment,
      departments_count: departments.length,
      recent_urgent_count: recentUrgent.length,
      current_season: 'non_flu_season',
    },
  });
});

/**
 * DELETE /api/alert/history
 * Clear alert history (admin operation)
 */
router.delete('/history', (req: Request, res: Response) => {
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

  const count = alertHistory.length;
  alertHistory = [];

  res.json({
    success: true,
    message: `Cleared ${count} alerts from history`,
  });
});

/**
 * Trend comparison query parameters
 */
export interface TrendComparisonQuery {
  department?: string;
  comparison_type?: 'yoy' | 'mom' | 'wow';  // year-over-year, month-over-month, week-over-week
  current_start?: string;
  current_end?: string;
  metric?: 'ewma' | 'js_divergence' | 'alert_count';
}

/**
 * Trend comparison result
 */
export interface TrendComparisonResult {
  success: boolean;
  comparison_type: string;
  current_period: {
    start: string;
    end: string;
    alerts: AlertRecord[];
    avg_ewma: number;
    avg_js_divergence: number;
    alert_count: number;
    by_level: Record<string, number>;
  };
  comparison_period: {
    start: string;
    end: string;
    alerts: AlertRecord[];
    avg_ewma: number;
    avg_js_divergence: number;
    alert_count: number;
    by_level: Record<string, number>;
  };
  changes: {
    ewma_change: number;
    ewma_change_percent: number;
    js_change: number;
    js_change_percent: number;
    alert_count_change: number;
    alert_count_change_percent: number;
    trend_direction: 'up' | 'down' | 'stable';
    level_distribution_change: Record<string, number>;
  };
  daily_comparison: Array<{
    date: string;
    current_value: number;
    comparison_value: number | null;
    change: number | null;
    change_percent: number | null;
  }>;
}

/**
 * Calculate average for a metric
 */
function calculateAverage(alerts: AlertRecord[], metric: 'ewma_value' | 'js_divergence'): number {
  if (alerts.length === 0) return 0;
  const sum = alerts.reduce((acc, alert) => acc + ((alert as any)[metric] || 0), 0);
  return sum / alerts.length;
}

/**
 * Calculate level distribution
 */
function calculateLevelDistribution(alerts: AlertRecord[]): Record<string, number> {
  const distribution: Record<string, number> = {
    normal: 0,
    concern: 0,
    warning: 0,
    urgent: 0,
  };
  alerts.forEach(alert => {
    const level = alert.alert_level || 'normal';
    distribution[level] = (distribution[level] || 0) + 1;
  });
  return distribution;
}

/**
 * GET /api/alert/trend-comparison
 * Get year-over-year or month-over-month trend comparison
 */
router.get('/trend-comparison', (req: Request, res: Response) => {
  const query = req.query as TrendComparisonQuery;

  const comparisonType = query.comparison_type || 'yoy';  // Default: year-over-year
  const department = query.department;
  const metric = (query.metric || 'ewma') as 'ewma' | 'js_divergence' | 'alert_count';

  // Determine date ranges
  const now = new Date();
  let currentStart: Date;
  let currentEnd: Date;
  let comparisonStart: Date;
  let comparisonEnd: Date;

  if (query.current_start && query.current_end) {
    // Use provided date range
    currentStart = new Date(query.current_start);
    currentEnd = new Date(query.current_end);
  } else {
    // Default: last 30 days
    currentEnd = new Date(now);
    currentStart = new Date(now);
    currentStart.setDate(currentStart.getDate() - 30);
  }

  // Calculate comparison period based on comparison type
  const periodDays = comparisonType === 'yoy' ? 365 : comparisonType === 'mom' ? 30 : 7;
  comparisonEnd = new Date(currentStart);
  comparisonEnd.setDate(comparisonEnd.getDate() - 1);
  comparisonStart = new Date(comparisonEnd);
  comparisonStart.setDate(comparisonStart.getDate() - periodDays);

  // Filter alerts for current period
  let currentAlerts = alertHistory.filter(a => {
    const alertDate = new Date(a.date);
    return alertDate >= currentStart && alertDate <= currentEnd;
  });

  // Filter alerts for comparison period
  let comparisonAlerts = alertHistory.filter(a => {
    const alertDate = new Date(a.date);
    return alertDate >= comparisonStart && alertDate <= comparisonEnd;
  });

  // Filter by department if specified
  if (department) {
    currentAlerts = currentAlerts.filter(a => a.department === department);
    comparisonAlerts = comparisonAlerts.filter(a => a.department === department);
  }

  // Calculate averages
  const currentAvgEwma = calculateAverage(currentAlerts, 'ewma_value');
  const currentAvgJs = calculateAverage(currentAlerts, 'js_divergence');
  const comparisonAvgEwma = calculateAverage(comparisonAlerts, 'ewma_value');
  const comparisonAvgJs = calculateAverage(comparisonAlerts, 'js_divergence');

  // Calculate changes
  const ewmaChange = currentAvgEwma - comparisonAvgEwma;
  const ewmaChangePercent = comparisonAvgEwma !== 0 ? (ewmaChange / comparisonAvgEwma) * 100 : 0;
  const jsChange = currentAvgJs - comparisonAvgJs;
  const jsChangePercent = comparisonAvgJs !== 0 ? (jsChange / comparisonAvgJs) * 100 : 0;
  const alertCountChange = currentAlerts.length - comparisonAlerts.length;
  const alertCountChangePercent = comparisonAlerts.length !== 0 ? (alertCountChange / comparisonAlerts.length) * 100 : 0;

  // Determine trend direction
  let trendDirection: 'up' | 'down' | 'stable' = 'stable';
  if (Math.abs(ewmaChangePercent) > 10) {
    trendDirection = ewmaChange > 0 ? 'up' : 'down';
  }

  // Calculate level distribution changes
  const currentLevels = calculateLevelDistribution(currentAlerts);
  const comparisonLevels = calculateLevelDistribution(comparisonAlerts);
  const levelDistributionChange: Record<string, number> = {};
  for (const level of Object.keys(currentLevels)) {
    levelDistributionChange[level] = currentLevels[level] - (comparisonLevels[level] || 0);
  }

  // Build daily comparison data
  const dailyComparison: Array<{
    date: string;
    current_value: number;
    comparison_value: number | null;
    change: number | null;
    change_percent: number | null;
  }> = [];

  // Get all unique dates in current period
  const currentDates = [...new Set(currentAlerts.map(a => a.date))].sort();

  for (const date of currentDates) {
    const dayAlerts = currentAlerts.filter(a => a.date === date);
    let currentValue: number;
    if (metric === 'alert_count') {
      currentValue = dayAlerts.length;
    } else if (metric === 'ewma') {
      currentValue = calculateAverage(dayAlerts, 'ewma_value');
    } else {
      currentValue = calculateAverage(dayAlerts, 'js_divergence');
    }

    // Find corresponding comparison date
    const comparisonDate = new Date(date);
    if (comparisonType === 'yoy') {
      comparisonDate.setFullYear(comparisonDate.getFullYear() - 1);
    } else if (comparisonType === 'mom') {
      comparisonDate.setMonth(comparisonDate.getMonth() - 1);
    } else {
      comparisonDate.setDate(comparisonDate.getDate() - 7);
    }
    const comparisonDateStr = comparisonDate.toISOString().split('T')[0];
    const comparisonDayAlerts = comparisonAlerts.filter(a => a.date === comparisonDateStr);
    let comparisonValue: number | null;
    if (comparisonDayAlerts.length === 0) {
      comparisonValue = null;
    } else if (metric === 'alert_count') {
      comparisonValue = comparisonDayAlerts.length;
    } else if (metric === 'ewma') {
      comparisonValue = calculateAverage(comparisonDayAlerts, 'ewma_value');
    } else {
      comparisonValue = calculateAverage(comparisonDayAlerts, 'js_divergence');
    }

    const change = comparisonValue !== null ? currentValue - comparisonValue : null;
    const changePercent = comparisonValue !== null && comparisonValue !== 0
      ? ((currentValue - comparisonValue) / comparisonValue) * 100
      : null;

    dailyComparison.push({
      date,
      current_value: currentValue,
      comparison_value: comparisonValue,
      change,
      change_percent: changePercent,
    });
  }

  const result: TrendComparisonResult = {
    success: true,
    comparison_type: comparisonType,
    current_period: {
      start: currentStart.toISOString().split('T')[0],
      end: currentEnd.toISOString().split('T')[0],
      alerts: currentAlerts,
      avg_ewma: currentAvgEwma,
      avg_js_divergence: currentAvgJs,
      alert_count: currentAlerts.length,
      by_level: currentLevels,
    },
    comparison_period: {
      start: comparisonStart.toISOString().split('T')[0],
      end: comparisonEnd.toISOString().split('T')[0],
      alerts: comparisonAlerts,
      avg_ewma: comparisonAvgEwma,
      avg_js_divergence: comparisonAvgJs,
      alert_count: comparisonAlerts.length,
      by_level: comparisonLevels,
    },
    changes: {
      ewma_change: ewmaChange,
      ewma_change_percent: ewmaChangePercent,
      js_change: jsChange,
      js_change_percent: jsChangePercent,
      alert_count_change: alertCountChange,
      alert_count_change_percent: alertCountChangePercent,
      trend_direction: trendDirection,
      level_distribution_change: levelDistributionChange,
    },
    daily_comparison: dailyComparison,
  };

  res.json(result);
});

/**
 * GET /api/alert/history (for internal use by other modules)
 */
export function getAlertHistory(): AlertRecord[] {
  return alertHistory;
}

/**
 * Add alert to history (for internal use by other modules)
 */
export function addAlertToHistory(alert: AlertRecord): void {
  alertHistory.push(alert);
  if (alertHistory.length > 10000) {
    alertHistory = alertHistory.slice(-10000);
  }
}

export default router;
