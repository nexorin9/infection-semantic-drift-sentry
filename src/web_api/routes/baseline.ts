/**
 * Baseline management routes
 */

import { Router, Request, Response } from 'express';
import { exec } from 'child_process';
import { promisify } from 'util';
import * as path from 'path';
import * as fs from 'fs';
import * as os from 'os';
import { BaselineUpdateRequest, BaselineUpdateResponse, ClinicRecord } from '../types';
import { addAlertToHistory } from './alerts';

const execAsync = promisify(exec);
const router = Router();

// In-memory baseline storage (in production, this would be a database)
interface BaselineStore {
  vocabulary: string[];
  baselineDist: Record<string, number>;
  baselineDays: number;
  department?: string;
  lastUpdate: string;
  season: 'flu_season' | 'non_flu_season';
  autoLearnEnabled: boolean;
}

interface BaselineVersion {
  id: string;
  name: string;
  createdAt: string;
  vocabulary: string[];
  baselineDist: Record<string, number>;
  baselineDays: number;
  department?: string;
  season: 'flu_season' | 'non_flu_season';
  recordCount: number;
}

const baselineStore: BaselineStore = {
  vocabulary: [],
  baselineDist: {},
  baselineDays: 0,
  lastUpdate: '',
  season: 'non_flu_season',
  autoLearnEnabled: true,
};

// Baseline versions storage
const baselineVersions: BaselineVersion[] = [];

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
 * Determine season based on date (flu season: Nov-Mar)
 */
function getSeason(dateStr: string): 'flu_season' | 'non_flu_season' {
  const month = new Date(dateStr).getMonth() + 1; // 1-12
  // Flu season: November (11), December (12), January (1), February (2), March (3)
  if (month === 11 || month === 12 || month === 1 || month === 2 || month === 3) {
    return 'flu_season';
  }
  return 'non_flu_season';
}

/**
 * Check if date is a Chinese holiday (simplified)
 * In production, this would use a proper Chinese holiday calendar API
 */
function isChineseHoliday(dateStr: string): boolean {
  const date = new Date(dateStr);
  const month = date.getMonth() + 1;
  const day = date.getDate();

  // Major Chinese holidays (month, day)
  const holidays: [number, number][] = [
    [1, 1],   // New Year's Day
    [1, 21],  // Chinese New Year Eve (approximate)
    [1, 22],  // Chinese New Year
    [1, 23],  // Chinese New Year
    [1, 24],  // Chinese New Year
    [4, 5],   // Qingming Festival
    [5, 1],   // Labor Day
    [5, 2],   // Labor Day
    [5, 3],   // Labor Day
    [10, 1],  // National Day
    [10, 2],  // National Day
    [10, 3],  // National Day
    [10, 4],  // National Day
    [10, 5],  // National Day
    [10, 6],  // National Day
    [10, 7],  // National Day
  ];

  for (const [holidayMonth, holidayDay] of holidays) {
    if (month === holidayMonth && day === holidayDay) {
      return true;
    }
  }

  // Check if it's a weekend (simplified)
  const dayOfWeek = date.getDay();
  if (dayOfWeek === 0 || dayOfWeek === 6) {
    return true;
  }

  return false;
}

/**
 * Generate baseline version ID
 */
function generateVersionId(): string {
  return `v_${Date.now()}_${Math.random().toString(36).substring(2, 8)}`;
}

/**
 * Save current baseline as a version
 */
function saveBaselineVersion(name: string, recordCount: number): BaselineVersion {
  const version: BaselineVersion = {
    id: generateVersionId(),
    name,
    createdAt: new Date().toISOString(),
    vocabulary: [...baselineStore.vocabulary],
    baselineDist: { ...baselineStore.baselineDist },
    baselineDays: baselineStore.baselineDays,
    department: baselineStore.department,
    season: baselineStore.season,
    recordCount,
  };

  baselineVersions.push(version);

  // Keep only last 10 versions
  if (baselineVersions.length > 10) {
    baselineVersions.shift();
  }

  return version;
}

/**
 * POST /api/baseline/update
 * Update the baseline distribution with new data
 */
router.post('/update', async (req: Request, res: Response) => {
  const request = req.validatedBody as BaselineUpdateRequest;

  try {
    const { records, department, window_size } = request;

    // Group records by date
    const recordsByDate: Record<string, ClinicRecord[]> = {};
    for (const record of records) {
      if (!recordsByDate[record.date]) {
        recordsByDate[record.date] = [];
      }
      recordsByDate[record.date].push(record);
    }

    const dates = Object.keys(recordsByDate).sort();
    const baselineDays = Math.min(window_size || 30, dates.length);

    // Build vocabulary and baseline distribution from baseline period
    const tokenCounts: Record<string, number> = {};
    let totalTokens = 0;

    for (let i = 0; i < baselineDays; i++) {
      const dateRecords = recordsByDate[dates[i]];
      for (const record of dateRecords) {
        const tokens = extractTokens(record.chief_complaint);
        for (const token of tokens) {
          tokenCounts[token] = (tokenCounts[token] || 0) + 1;
          totalTokens++;
        }
      }
    }

    // Normalize to probability distribution
    const baselineDist: Record<string, number> = {};
    const vocabulary: string[] = [];

    for (const [token, count] of Object.entries(tokenCounts)) {
      if (count >= 2) {  // Only include tokens appearing at least twice
        baselineDist[token] = count / totalTokens;
        vocabulary.push(token);
      }
    }

    // Detect season from data period
    const currentSeason = dates.length > 0 ? getSeason(dates[0]) : 'non_flu_season';

    // Update baseline store
    baselineStore.vocabulary = vocabulary;
    baselineStore.baselineDist = baselineDist;
    baselineStore.baselineDays = baselineDays;
    baselineStore.department = department;
    baselineStore.lastUpdate = new Date().toISOString();
    baselineStore.season = currentSeason;

    const response: BaselineUpdateResponse = {
      success: true,
      message: `Baseline updated successfully (${currentSeason === 'flu_season' ? '流感季' : '非流感季'}模式)`,
      vocabulary_size: vocabulary.length,
      baseline_days: baselineDays,
      department,
    };

    res.json(response);
  } catch (error) {
    console.error('Baseline update error:', error);
    res.status(500).json({
      success: false,
      error: {
        code: 'BASELINE_UPDATE_ERROR',
        message: 'Failed to update baseline',
        details: error instanceof Error ? { message: error.message } : undefined,
      },
    });
  }
});

/**
 * POST /api/baseline/auto-learn
 * Automatically learn from new data and update baseline incrementally
 */
router.post('/auto-learn', async (req: Request, res: Response) => {
  const { records, department, learning_rate } = req.body as {
    records?: ClinicRecord[];
    department?: string;
    learning_rate?: number;
  };

  if (!baselineStore.autoLearnEnabled) {
    res.status(400).json({
      success: false,
      error: {
        code: 'AUTO_LEARN_DISABLED',
        message: 'Auto-learning is disabled. Enable it first.',
      },
    });
    return;
  }

  try {
    if (!records || records.length === 0) {
      res.status(400).json({
        success: false,
        error: {
          code: 'NO_RECORDS',
          message: 'No records provided for auto-learning',
        },
      });
      return;
    }

    const rate = learning_rate || 0.1; // Default 10% weight for new data

    // Extract tokens from new records
    const tokenCounts: Record<string, number> = {};
    let totalTokens = 0;

    for (const record of records) {
      const tokens = extractTokens(record.chief_complaint);
      for (const token of tokens) {
        tokenCounts[token] = (tokenCounts[token] || 0) + 1;
        totalTokens++;
      }
    }

    // Compute new distribution
    const newDist: Record<string, number> = {};
    const newVocab: string[] = [];

    for (const [token, count] of Object.entries(tokenCounts)) {
      if (count >= 1) {
        newDist[token] = count / totalTokens;
        newVocab.push(token);
      }
    }

    // Merge with existing baseline using exponential moving average
    const mergedDist: Record<string, number> = {};
    const allTokens = new Set([...baselineStore.vocabulary, ...newVocab]);

    for (const token of allTokens) {
      const existingProb = baselineStore.baselineDist[token] || 0;
      const newProb = newDist[token] || 0;
      // EMA-style merge: existing * (1-rate) + new * rate
      mergedDist[token] = existingProb * (1 - rate) + newProb * rate;
    }

    // Update vocabulary (keep tokens with significant probability)
    const mergedVocab = Object.entries(mergedDist)
      .filter(([_, prob]) => prob > 0.001)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 500)
      .map(([token]) => token);

    // Update season
    const currentSeason = getSeason(records[0].date);

    // Save version before updating
    saveBaselineVersion(`auto-learn-${new Date().toISOString()}`, records.length);

    // Update baseline store
    baselineStore.vocabulary = mergedVocab;
    baselineStore.baselineDist = mergedDist;
    baselineStore.baselineDays = Math.min(baselineStore.baselineDays + 1, 365);
    baselineStore.department = department || baselineStore.department;
    baselineStore.lastUpdate = new Date().toISOString();
    baselineStore.season = currentSeason;

    res.json({
      success: true,
      message: `Auto-learning completed with rate=${rate}`,
      vocabulary_size: mergedVocab.length,
      baseline_days: baselineStore.baselineDays,
      season: currentSeason,
      merged_records: records.length,
    });
  } catch (error) {
    console.error('Auto-learn error:', error);
    res.status(500).json({
      success: false,
      error: {
        code: 'AUTO_LEARN_ERROR',
        message: 'Failed to perform auto-learning',
        details: error instanceof Error ? { message: error.message } : undefined,
      },
    });
  }
});

/**
 * POST /api/baseline/adjust
 * Apply seasonal adjustment to baseline thresholds
 */
router.post('/adjust', (req: Request, res: Response) => {
  const { season_override, holiday_mode } = req.body as {
    season_override?: 'flu_season' | 'non_flu_season';
    holiday_mode?: boolean;
  };

  try {
    // Determine target season
    let targetSeason = season_override;

    if (!targetSeason) {
      // Auto-detect from current date
      const now = new Date();
      targetSeason = getSeason(now.toISOString());
    }

    // Check if today is a holiday
    const today = new Date().toISOString().split('T')[0];
    const isHoliday = holiday_mode || isChineseHoliday(today);

    // Apply adjustment factor
    let adjustmentFactor = 1.0;
    if (targetSeason === 'flu_season') {
      adjustmentFactor = 1.2; // Flu season: loosen thresholds by 20%
    }
    if (isHoliday) {
      adjustmentFactor *= 1.1; // Holidays: slightly loosen thresholds
    }

    // Store adjusted season
    baselineStore.season = targetSeason;

    res.json({
      success: true,
      message: `Baseline adjusted for ${targetSeason === 'flu_season' ? '流感季' : '非流感季'}${isHoliday ? ' (节假日)' : ''}`,
      adjustment: {
        factor: adjustmentFactor,
        season: targetSeason,
        is_holiday: isHoliday,
        flu_months: [11, 12, 1, 2, 3],
      },
    });
  } catch (error) {
    console.error('Baseline adjust error:', error);
    res.status(500).json({
      success: false,
      error: {
        code: 'BASELINE_ADJUST_ERROR',
        message: 'Failed to adjust baseline',
        details: error instanceof Error ? { message: error.message } : undefined,
      },
    });
  }
});

/**
 * GET /api/baseline/season
 * Get current season information
 */
router.get('/season', (req: Request, res: Response) => {
  const today = new Date().toISOString().split('T')[0];
  const currentSeason = getSeason(today);
  const isHoliday = isChineseHoliday(today);

  res.json({
    success: true,
    season: baselineStore.season,
    detected_season: currentSeason,
    is_holiday: isHoliday,
    flu_months: [11, 12, 1, 2, 3],
    holidays: [
      { name: '元旦', date: '01-01' },
      { name: '春节', date: '01-21~24' },
      { name: '清明节', date: '04-05' },
      { name: '劳动节', date: '05-01~03' },
      { name: '国庆节', date: '10-01~07' },
    ],
  });
});

/**
 * GET /api/baseline/versions
 * List all saved baseline versions
 */
router.get('/versions', (req: Request, res: Response) => {
  const { limit } = req.query as { limit?: string };

  const maxVersions = limit ? parseInt(limit, 10) : 10;
  const versions = baselineVersions.slice(-maxVersions).reverse();

  res.json({
    success: true,
    versions: versions.map((v) => ({
      id: v.id,
      name: v.name,
      created_at: v.createdAt,
      vocabulary_size: v.vocabulary.length,
      baseline_days: v.baselineDays,
      department: v.department,
      season: v.season,
      record_count: v.recordCount,
    })),
    total: baselineVersions.length,
  });
});

/**
 * GET /api/baseline/versions/:id
 * Get specific baseline version details
 */
router.get('/versions/:id', (req: Request, res: Response) => {
  const { id } = req.params;

  const version = baselineVersions.find((v) => v.id === id);

  if (!version) {
    res.status(404).json({
      success: false,
      error: {
        code: 'VERSION_NOT_FOUND',
        message: `Baseline version ${id} not found`,
      },
    });
    return;
  }

  res.json({
    success: true,
    version: {
      id: version.id,
      name: version.name,
      created_at: version.createdAt,
      vocabulary_size: version.vocabulary.length,
      baseline_days: version.baselineDays,
      department: version.department,
      season: version.season,
      record_count: version.recordCount,
      top_terms: Object.entries(version.baselineDist)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 20)
        .map(([term, prob]) => ({ term, probability: prob })),
    },
  });
});

/**
 * POST /api/baseline/versions/:id/restore
 * Restore a specific baseline version
 */
router.post('/versions/:id/restore', (req: Request, res: Response) => {
  const { id } = req.params;

  const version = baselineVersions.find((v) => v.id === id);

  if (!version) {
    res.status(404).json({
      success: false,
      error: {
        code: 'VERSION_NOT_FOUND',
        message: `Baseline version ${id} not found`,
      },
    });
    return;
  }

  // Restore baseline from version
  baselineStore.vocabulary = [...version.vocabulary];
  baselineStore.baselineDist = { ...version.baselineDist };
  baselineStore.baselineDays = version.baselineDays;
  baselineStore.department = version.department;
  baselineStore.season = version.season;
  baselineStore.lastUpdate = new Date().toISOString();

  res.json({
    success: true,
    message: `Baseline restored to version ${version.name}`,
    restored_version: {
      id: version.id,
      name: version.name,
      created_at: version.createdAt,
    },
  });
});

/**
 * POST /api/baseline/save-version
 * Manually save current baseline as a named version
 */
router.post('/save-version', (req: Request, res: Response) => {
  const { name, record_count } = req.body as {
    name?: string;
    record_count?: number;
  };

  if (!name) {
    res.status(400).json({
      success: false,
      error: {
        code: 'NAME_REQUIRED',
        message: 'Version name is required',
      },
    });
    return;
  }

  if (baselineStore.baselineDays === 0) {
    res.status(400).json({
      success: false,
      error: {
        code: 'NO_BASELINE',
        message: 'No baseline to save. Please update baseline first.',
      },
    });
    return;
  }

  const version = saveBaselineVersion(name, record_count || 0);

  res.json({
    success: true,
    message: `Baseline saved as version: ${name}`,
    version: {
      id: version.id,
      name: version.name,
      created_at: version.createdAt,
      vocabulary_size: version.vocabulary.length,
      baseline_days: version.baselineDays,
      season: version.season,
    },
  });
});

/**
 * PUT /api/baseline/auto-learn
 * Enable or disable auto-learning
 */
router.put('/auto-learn', (req: Request, res: Response) => {
  const { enabled } = req.body as { enabled?: boolean };

  baselineStore.autoLearnEnabled = enabled !== undefined ? enabled : true;

  res.json({
    success: true,
    message: `Auto-learning ${baselineStore.autoLearnEnabled ? 'enabled' : 'disabled'}`,
    auto_learn_enabled: baselineStore.autoLearnEnabled,
  });
});

/**
 * GET /api/baseline/status
 * Get current baseline status
 */
router.get('/status', (req: Request, res: Response) => {
  res.json({
    success: true,
    baseline: {
      vocabulary_size: baselineStore.vocabulary.length,
      baseline_days: baselineStore.baselineDays,
      department: baselineStore.department,
      last_update: baselineStore.lastUpdate,
      is_initialized: baselineStore.baselineDays > 0,
    },
  });
});

/**
 * POST /api/baseline/reset
 * Reset baseline to empty state
 */
router.post('/reset', (req: Request, res: Response) => {
  const { confirm } = req.body as { confirm?: boolean };

  if (!confirm) {
    res.status(400).json({
      success: false,
      error: {
        code: 'CONFIRMATION_REQUIRED',
        message: 'Please confirm reset by setting confirm: true in request body',
      },
    });
    return;
  }

  baselineStore.vocabulary = [];
  baselineStore.baselineDist = {};
  baselineStore.baselineDays = 0;
  baselineStore.department = undefined;
  baselineStore.lastUpdate = new Date().toISOString();

  res.json({
    success: true,
    message: 'Baseline reset successfully',
  });
});

/**
 * GET /api/baseline/vocabulary
 * Get current baseline vocabulary
 */
router.get('/vocabulary', (req: Request, res: Response) => {
  const { top_n } = req.query as { top_n?: string };

  const limit = top_n ? parseInt(top_n, 10) : undefined;
  const vocab = limit ? baselineStore.vocabulary.slice(0, limit) : baselineStore.vocabulary;

  // Get top terms by frequency
  const topTerms = Object.entries(baselineStore.baselineDist)
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit || 50)
    .map(([term, prob]) => ({ term, probability: prob }));

  res.json({
    success: true,
    vocabulary_size: baselineStore.vocabulary.length,
    vocabulary: vocab,
    top_terms: topTerms,
  });
});

/**
 * Get current baseline (for internal use)
 */
export function getBaselineStore(): BaselineStore {
  return baselineStore;
}

export default router;
