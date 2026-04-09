/**
 * Drift detection routes
 */

import { Router, Request, Response } from 'express';
import { spawn } from 'child_process';
import * as path from 'path';
import * as fs from 'fs';
import * as os from 'os';
import { DriftDetectRequest, DriftDetectResponse, ClinicRecord } from '../types';
import { validateDriftDetectRequest } from '../middleware/validation';
import { pythonEngineCircuit } from '../services/circuitBreaker';

const router = Router();

// Python subprocess management
let pythonProcess: ReturnType<typeof spawn> | null = null;
let pythonReady = false;
const PYTHON_STARTUP_TIMEOUT = 10000; // 10 seconds for Python to start

/**
 * Start Python API server as subprocess
 */
function startPythonSubprocess(): Promise<void> {
  return new Promise((resolve, reject) => {
    if (pythonProcess && pythonReady) {
      resolve();
      return;
    }

    const projectRoot = path.resolve(__dirname, '../../..');
    const apiServerPath = path.join(projectRoot, 'src', 'python', 'api_server.py');

    // Check if api_server.py exists
    if (!fs.existsSync(apiServerPath)) {
      console.log('api_server.py not found, will use direct module invocation');
      pythonReady = false;
      resolve();
      return;
    }

    try {
      pythonProcess = spawn('python', [apiServerPath], {
        cwd: projectRoot,
        stdio: ['pipe', 'pipe', 'pipe'],
        env: { ...process.env, PYTHONPATH: path.join(projectRoot, 'src', 'python') },
      });

      let startupOutput = '';

      pythonProcess!.stdout?.on('data', (data: Buffer) => {
        startupOutput += data.toString();
        if (startupOutput.includes('READY')) {
          pythonReady = true;
          resolve();
        }
      });

      pythonProcess!.stderr?.on('data', (data: Buffer) => {
        console.error('Python stderr:', data.toString());
      });

      pythonProcess!.on('error', (err) => {
        console.error('Python subprocess error:', err);
        pythonReady = false;
        pythonProcess = null;
        reject(err);
      });

      pythonProcess!.on('close', (code) => {
        console.log(`Python subprocess exited with code ${code}`);
        pythonReady = false;
        pythonProcess = null;
      });

      // Timeout for startup
      setTimeout(() => {
        if (!pythonReady) {
          console.log('Python subprocess startup timeout, continuing without it');
          pythonProcess?.kill();
          pythonProcess = null;
          resolve();
        }
      }, PYTHON_STARTUP_TIMEOUT);

    } catch (err) {
      console.error('Failed to start Python subprocess:', err);
      pythonReady = false;
      pythonProcess = null;
      resolve();
    }
  });
}

/**
 * Call Python engine via subprocess with JSON stdin/stdout
 */
async function callPythonEngine(request: DriftDetectRequest): Promise<DriftDetectResponse | null> {
  const projectRoot = path.resolve(__dirname, '../../..');

  return new Promise((resolve) => {
    try {
      // Build command to run api_wrapper directly via python -c
      const pythonScript = `
import sys
sys.path.insert(0, r'${path.join(projectRoot, 'src', 'python').replace(/\\/g, '\\\\')}')
import json
from api_wrapper import get_engine, EngineConfig

config = EngineConfig(
    drift_window_size=${request.window_size || 30},
    drift_threshold=${request.alert_threshold || 0.15},
    ewma_lambda=${request.lambda || 0.3},
    js_concern_threshold=${request.alert_threshold || 0.15},
    js_warning_threshold=${(request.alert_threshold || 0.15) * 1.67},
    js_urgent_threshold=${(request.alert_threshold || 0.15) * 2.33},
)
engine = get_engine(config)

records = json.loads('''${JSON.stringify(request.records).replace(/'/g, "\\'")}''')
complaints = [r['chief_complaint'] for r in records]
dates = [r['date'] for r in records]
departments = [r['department'] for r in records]

result = engine.process_complaints(complaints, dates, departments)
print(json.dumps(result.to_dict(), ensure_ascii=False))
`;

      const proc = spawn('python', ['-c', pythonScript], {
        cwd: projectRoot,
        stdio: ['pipe', 'pipe', 'pipe'],
        timeout: 60000,
      });

      let stdout = '';
      let stderr = '';

      proc.stdout?.on('data', (data: Buffer) => {
        stdout += data.toString();
      });

      proc.stderr?.on('data', (data: Buffer) => {
        stderr += data.toString();
      });

      proc.on('error', (err) => {
        console.error('Python engine call error:', err);
        resolve(null);
      });

      proc.on('close', (code) => {
        if (code === 0 && stdout) {
          try {
            const result = JSON.parse(stdout);
            const apiResponse = result.data || result;
            resolve({
              success: true,
              results: apiResponse.results || [],
              statistics: {
                total_alerts: apiResponse.processed_records || 0,
                by_level: {
                  normal: (apiResponse.results || []).filter((r: any) => r.alert_level === 'normal').length,
                  concern: (apiResponse.results || []).filter((r: any) => r.alert_level === 'concern').length,
                  warning: (apiResponse.results || []).filter((r: any) => r.alert_level === 'warning').length,
                  urgent: (apiResponse.results || []).filter((r: any) => r.alert_level === 'urgent').length,
                },
                current_season: 'non_flu_season',
                whitelisted_departments: 0,
              },
              vocabulary_size: Array.isArray(apiResponse.vocabulary) ? apiResponse.vocabulary.length : 0,
              baseline_days: request.baseline_days || 30,
            });
          } catch (parseErr) {
            console.error('Failed to parse Python output:', parseErr, stdout);
            resolve(null);
          }
        } else {
          console.error('Python engine failed:', stderr || `exit code ${code}`);
          resolve(null);
        }
      });

      // Handle timeout
      setTimeout(() => {
        proc.kill();
        resolve(null);
      }, 55000);

    } catch (err) {
      console.error('Failed to call Python engine:', err);
      resolve(null);
    }
  });
}

/**
 * Python engine wrapper for drift detection
 */
async function runPythonDriftDetection(request: DriftDetectRequest): Promise<DriftDetectResponse> {
  // Use circuit breaker to wrap the Python engine call
  // If Python fails repeatedly, the circuit breaker will open and use fallback
  return pythonEngineCircuit.execute(
    async () => {
      await startPythonSubprocess();
      const result = await callPythonEngine(request);
      if (!result) {
        throw new Error('Python engine returned null result');
      }
      return result;
    },
    // Fallback: simulate detection results if Python engine not available
    async () => {
      console.log('Circuit breaker fallback: Using JavaScript simulation for drift detection');
      return simulateDriftDetection(request);
    }
  );
}

/**
 * Simulate drift detection when Python engine is not available
 */
function simulateDriftDetection(request: DriftDetectRequest): DriftDetectResponse {
  const results: DriftDetectResponse['results'] = [];
  const records = request.records;

  // Group records by date
  const recordsByDate: Record<string, ClinicRecord[]> = {};
  for (const record of records) {
    if (!recordsByDate[record.date]) {
      recordsByDate[record.date] = [];
    }
    recordsByDate[record.date].push(record);
  }

  const dates = Object.keys(recordsByDate).sort();
  const baselineEndIndex = Math.min(request.baseline_days || 30, dates.length);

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
  const lambda = request.lambda || 0.3;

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
    const threshold = request.alert_threshold || 0.15;
    let alertLevel: 'normal' | 'concern' | 'warning' | 'urgent' = 'normal';
    let alertMessage = `【${request.department || '全院'}】正常运行，EWMA=${ewmaValue.toFixed(4)}`;

    if (jsDivergence > 0.35 || ewmaValue > 0.3) {
      alertLevel = 'urgent';
      alertMessage = `【${request.department || '全院'}】紧急：JS-divergence=${jsDivergence.toFixed(4)}，EWMA=${ewmaValue.toFixed(4)}，请立即关注！`;
    } else if (jsDivergence > 0.25 || ewmaValue > 0.2) {
      alertLevel = 'warning';
      alertMessage = `【${request.department || '全院'}】警告：JS-divergence=${jsDivergence.toFixed(4)}，EWMA=${ewmaValue.toFixed(4)}，超出预期波动`;
    } else if (jsDivergence > threshold) {
      alertLevel = 'concern';
      alertMessage = `【${request.department || '全院'}】关注：JS-divergence=${jsDivergence.toFixed(4)}，请持续观察`;
    }

    results.push({
      date,
      department: request.department || '全院',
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

  // Simple character-based tokenization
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

  const pArr = allKeys.size;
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
 * POST /api/drift/detect
 * Upload clinic records and get drift detection results
 */
router.post('/detect', validateDriftDetectRequest, async (req: Request, res: Response) => {
  const request = req.validatedBody as DriftDetectRequest;

  try {
    const result = await runPythonDriftDetection(request);
    res.json(result);
  } catch (error) {
    console.error('Drift detection error:', error);
    res.status(500).json({
      success: false,
      error: {
        code: 'DETECTION_ERROR',
        message: 'Failed to run drift detection',
        details: error instanceof Error ? { message: error.message } : undefined,
      },
    });
  }
});

export default router;
