/**
 * Express Web API Service Entry Point
 * 门诊主诉语义漂移院感先行预警系统 - Web API
 */

// Load environment variables from .env file
import * as dotenv from 'dotenv';
dotenv.config();

import express, { Express, Request, Response, NextFunction } from 'express';
import cors from 'cors';
import helmet from 'helmet';
import * as path from 'path';
import { spawn } from 'child_process';
import * as fs from 'fs';
import { validateDriftDetectRequest, validateAlertHistoryQuery, validateBaselineUpdateRequest, errorHandler } from './middleware/validation';
import { apiKeyAuth } from './middleware/auth';
import { createRateLimiter } from './middleware/rateLimiter';
import { enhancedErrorHandler, asyncHandler, ErrorCategory } from './middleware/errorHandler';
import { pythonEngineCircuit, databaseCircuit, pushNotificationCircuit, getAllCircuitBreakerStatus, CircuitState } from './services/circuitBreaker';
import driftRoutes from './routes/drift';
import alertRoutes from './routes/alerts';
import baselineRoutes from './routes/baseline';
import schedulerRoutes from './routes/scheduler';
import pushRoutes from './routes/push';
import { HealthCheckResponse } from './types';
import { startScheduler, getSchedulerState } from './scheduler';

// Create Express app
const app: Express = express();

// Get port from environment or default
const PORT = process.env.PORT || 3000;
const API_VERSION = '1.0.0';

// ─────────────────────────────────────────────────────────────
// Middleware
// ─────────────────────────────────────────────────────────────

// Security middleware
app.use(helmet());

// Rate limiting (applied before other routes, skips health check)
app.use(createRateLimiter());

// CORS
app.use(cors({
  origin: process.env.CORS_ORIGIN || '*',
  methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
  allowedHeaders: ['Content-Type', 'Authorization', 'X-API-Key'],
}));

// Body parsing
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ extended: true }));

// Request logging
app.use((req: Request, res: Response, next: NextFunction) => {
  const start = Date.now();
  res.on('finish', () => {
    const duration = Date.now() - start;
    console.log(`${new Date().toISOString()} ${req.method} ${req.path} ${res.statusCode} ${duration}ms`);
  });
  next();
});

// ─────────────────────────────────────────────────────────────
// Routes
// ─────────────────────────────────────────────────────────────

// API Key authentication (applied to all /api routes except health)
app.use('/api', apiKeyAuth);

// Health check endpoint
app.get('/api/health', async (req: Request, res: Response) => {
  const pythonAvailable = await checkPythonEngineAsync();

  // Check database connection and get record counts
  const dbInfo = await checkDatabaseConnection();

  // Check baseline status
  const baselineStatus = await getBaselineStatus();

  // Get last detection time
  const lastDetectionTime = await getLastDetectionTime();

  // Get circuit breaker status
  const circuitBreakerStatus = getAllCircuitBreakerStatus();

  // Determine overall status
  let status: 'healthy' | 'degraded' | 'unhealthy' = 'healthy';

  // Check if any critical circuit breakers are open
  const pythonBreakerState = circuitBreakerStatus['python_engine']?.state;
  if (pythonBreakerState === CircuitState.OPEN) {
    status = 'degraded';
  }

  if (!pythonAvailable || dbInfo.connection === 'disconnected') {
    status = 'unhealthy';
  } else if (!baselineStatus.has_baseline || dbInfo.connection === 'error') {
    status = 'degraded';
  }

  const health: HealthCheckResponse & { circuit_breakers?: Record<string, unknown> } = {
    status,
    timestamp: new Date().toISOString(),
    version: API_VERSION,
    python_engine_available: pythonAvailable,
    baseline_initialized: baselineStatus.has_baseline,
    last_detection_time: lastDetectionTime,
    data_source_connection: dbInfo.connection,
    db_record_counts: dbInfo.recordCounts,
    baseline_status: baselineStatus,
    circuit_breakers: circuitBreakerStatus,
  };

  res.json(health);
});

/**
 * Check database connection and get record counts
 */
async function checkDatabaseConnection(): Promise<{
  connection: 'connected' | 'disconnected' | 'error';
  recordCounts?: {
    detection_results: number;
    alert_history: number;
    baselines: number;
  };
}> {
  const projectRoot = path.resolve(__dirname, '../../..');
  const pythonPath = path.join(projectRoot, 'src', 'python');

  return new Promise((resolve) => {
    try {
      const checkScript = `
import sys
sys.path.insert(0, r'${pythonPath.replace(/\\/g, '\\\\')}')
import json
try:
    from persistence import get_db_info
    info = get_db_info()
    print(json.dumps({
        'connected': True,
        'detection_results': info.get('detection_results_count', 0),
        'alert_history': info.get('alert_history_count', 0),
        'baselines': info.get('baselines_count', 0)
    }, ensure_ascii=False))
except Exception as e:
    print(json.dumps({'connected': False, 'error': str(e)}, ensure_ascii=False))
`;

      const proc = spawn('python', ['-c', checkScript], {
        cwd: projectRoot,
        stdio: ['pipe', 'pipe', 'pipe'],
        timeout: 10000,
      });

      let stdout = '';
      let stderr = '';
      let resolved = false;

      const timeoutId = setTimeout(() => {
        if (!resolved) {
          proc.kill();
          resolved = true;
          resolve({ connection: 'error' });
        }
      }, 8000);

      proc.stdout?.on('data', (data: Buffer) => {
        stdout += data.toString();
      });

      proc.stderr?.on('data', (data: Buffer) => {
        stderr += data.toString();
      });

      proc.on('error', (err) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          resolve({ connection: 'error' });
        }
      });

      proc.on('close', (code) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          if (code === 0 && stdout) {
            try {
              const result = JSON.parse(stdout.trim());
              if (result.connected) {
                resolve({
                  connection: 'connected',
                  recordCounts: {
                    detection_results: result.detection_results || 0,
                    alert_history: result.alert_history || 0,
                    baselines: result.baselines || 0,
                  },
                });
              } else {
                resolve({ connection: 'disconnected' });
              }
            } catch {
              resolve({ connection: 'error' });
            }
          } else {
            resolve({ connection: 'error' });
          }
        }
      });
    } catch (err) {
      resolve({ connection: 'error' });
    }
  });
}

/**
 * Get baseline status from Python engine
 */
async function getBaselineStatus(): Promise<{
  has_baseline: boolean;
  departments_with_baseline: number;
  vocabulary_size: number;
}> {
  const projectRoot = path.resolve(__dirname, '../../..');
  const pythonPath = path.join(projectRoot, 'src', 'python');

  return new Promise((resolve) => {
    try {
      const checkScript = `
import sys
sys.path.insert(0, r'${pythonPath.replace(/\\/g, '\\\\')}')
import json
try:
    from api_wrapper import get_engine
    engine = get_engine()
    stats = engine.get_statistics()
    dept_count = stats.get('department_count', 0)
    dept_baselines = stats.get('department_baselines', {})
    has_baseline = any(b.get('has_baseline', False) for b in dept_baselines.values()) if dept_baselines else False
    vocab_size = 0
    for b in dept_baselines.values():
        if b.get('has_baseline'):
            vocab_size = max(vocab_size, b.get('feature_count', 0))
    print(json.dumps({
        'has_baseline': has_baseline,
        'departments_with_baseline': sum(1 for b in dept_baselines.values() if b.get('has_baseline', False)),
        'vocabulary_size': vocab_size
    }, ensure_ascii=False))
except Exception as e:
    print(json.dumps({'has_baseline': False, 'departments_with_baseline': 0, 'vocabulary_size': 0, 'error': str(e)}, ensure_ascii=False))
`;

      const proc = spawn('python', ['-c', checkScript], {
        cwd: projectRoot,
        stdio: ['pipe', 'pipe', 'pipe'],
        timeout: 10000,
      });

      let stdout = '';
      let stderr = '';
      let resolved = false;

      const timeoutId = setTimeout(() => {
        if (!resolved) {
          proc.kill();
          resolved = true;
          resolve({ has_baseline: false, departments_with_baseline: 0, vocabulary_size: 0 });
        }
      }, 8000);

      proc.stdout?.on('data', (data: Buffer) => {
        stdout += data.toString();
      });

      proc.stderr?.on('data', (data: Buffer) => {
        stderr += data.toString();
      });

      proc.on('error', (err) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          resolve({ has_baseline: false, departments_with_baseline: 0, vocabulary_size: 0 });
        }
      });

      proc.on('close', (code) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          if (code === 0 && stdout) {
            try {
              const result = JSON.parse(stdout.trim());
              resolve({
                has_baseline: result.has_baseline || false,
                departments_with_baseline: result.departments_with_baseline || 0,
                vocabulary_size: result.vocabulary_size || 0,
              });
            } catch {
              resolve({ has_baseline: false, departments_with_baseline: 0, vocabulary_size: 0 });
            }
          } else {
            resolve({ has_baseline: false, departments_with_baseline: 0, vocabulary_size: 0 });
          }
        }
      });
    } catch (err) {
      resolve({ has_baseline: false, departments_with_baseline: 0, vocabulary_size: 0 });
    }
  });
}

/**
 * Get last detection time from database
 */
async function getLastDetectionTime(): Promise<string | undefined> {
  const projectRoot = path.resolve(__dirname, '../../..');
  const pythonPath = path.join(projectRoot, 'src', 'python');

  return new Promise((resolve) => {
    try {
      const checkScript = `
import sys
sys.path.insert(0, r'${pythonPath.replace(/\\/g, '\\\\')}')
import json
try:
    from persistence import get_persistence_manager
    pm = get_persistence_manager()
    results = pm.get_detection_results(limit=1)
    if results:
        print(json.dumps({'last_time': results[0].get('date', '')}, ensure_ascii=False))
    else:
        print(json.dumps({'last_time': None}, ensure_ascii=False))
except Exception as e:
    print(json.dumps({'last_time': None, 'error': str(e)}, ensure_ascii=False))
`;

      const proc = spawn('python', ['-c', checkScript], {
        cwd: projectRoot,
        stdio: ['pipe', 'pipe', 'pipe'],
        timeout: 10000,
      });

      let stdout = '';
      let stderr = '';
      let resolved = false;

      const timeoutId = setTimeout(() => {
        if (!resolved) {
          proc.kill();
          resolved = true;
          resolve(undefined);
        }
      }, 8000);

      proc.stdout?.on('data', (data: Buffer) => {
        stdout += data.toString();
      });

      proc.stderr?.on('data', (data: Buffer) => {
        stderr += data.toString();
      });

      proc.on('error', (err) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          resolve(undefined);
        }
      });

      proc.on('close', (code) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          if (code === 0 && stdout) {
            try {
              const result = JSON.parse(stdout.trim());
              resolve(result.last_time || undefined);
            } catch {
              resolve(undefined);
            }
          } else {
            resolve(undefined);
          }
        }
      });
    } catch (err) {
      resolve(undefined);
    }
  });
}

// API info
app.get('/api', (req: Request, res: Response) => {
  const authEnabled = process.env.API_AUTH_ENABLED === 'true';
  res.json({
    name: 'infection-semantic-drift-sentry API',
    version: API_VERSION,
    authentication: {
      enabled: authEnabled,
      type: authEnabled ? 'API Key' : 'None',
      header: authEnabled ? (process.env.API_KEY_HEADER || 'X-API-Key') : null,
    },
    rateLimit: {
      windowMs: parseInt(process.env.RATE_LIMIT_WINDOW_MS || '60000', 10),
      maxRequests: parseInt(process.env.RATE_LIMIT_MAX_REQUESTS || '100', 10),
    },
    endpoints: {
      drift: {
        'POST /api/drift/detect': 'Detect semantic drift in clinic records',
      },
      alert: {
        'GET /api/alert/history': 'Query alert history',
        'POST /api/alert/history': 'Add alert to history',
        'GET /api/alert/statistics': 'Get alert statistics',
        'DELETE /api/alert/history': 'Clear alert history',
      },
      baseline: {
        'POST /api/baseline/update': 'Update baseline distribution',
        'GET /api/baseline/status': 'Get baseline status',
        'POST /api/baseline/reset': 'Reset baseline',
        'GET /api/baseline/vocabulary': 'Get baseline vocabulary',
        'POST /api/baseline/auto-learn': 'Auto-learn from new records (EMA-style merge)',
        'PUT /api/baseline/auto-learn': 'Enable/disable auto-learning',
        'POST /api/baseline/adjust': 'Apply seasonal/holiday adjustment',
        'GET /api/baseline/season': 'Get current season info',
        'GET /api/baseline/versions': 'List saved baseline versions',
        'GET /api/baseline/versions/:id': 'Get specific version details',
        'POST /api/baseline/versions/:id/restore': 'Restore a baseline version',
        'POST /api/baseline/save-version': 'Save current baseline as named version',
      },
      health: {
        'GET /api/health': 'Health check (no auth required)',
      },
      scheduler: {
        'GET /api/scheduler/status': 'Get scheduler status',
        'POST /api/scheduler/config': 'Update scheduler configuration',
        'POST /api/scheduler/start': 'Start scheduler',
        'POST /api/scheduler/stop': 'Stop scheduler',
        'POST /api/scheduler/trigger': 'Manually trigger detection',
        'GET /api/scheduler/webhooks': 'List webhook URLs',
        'POST /api/scheduler/webhooks': 'Add webhook URL',
        'DELETE /api/scheduler/webhooks/:url': 'Remove webhook URL',
        'GET /api/scheduler/cron-formats': 'Get example cron expressions',
      },
      push: {
        'GET /api/push/configs': 'List all push configurations',
        'POST /api/push/configs': 'Add push configuration',
        'PUT /api/push/configs/:id': 'Update push configuration',
        'DELETE /api/push/configs/:id': 'Delete push configuration',
        'DELETE /api/push/configs-all': 'Clear all push configurations',
        'GET /api/push/status': 'Get push status',
        'POST /api/push/test/:id': 'Test push configuration',
        'POST /api/push/send': 'Push a single alert',
        'POST /api/push/send-batch': 'Push multiple alerts',
        'GET /api/push/channels': 'List supported push channels',
      },
    },
  });
});

// Drift detection routes
app.use('/api/drift', driftRoutes);

// Alert history routes
app.get('/api/alert/history', validateAlertHistoryQuery, alertRoutes);
app.post('/api/alert/history', alertRoutes);
app.get('/api/alert/statistics', alertRoutes);
app.delete('/api/alert/history', alertRoutes);

// Baseline management routes
app.post('/api/baseline/update', validateBaselineUpdateRequest, baselineRoutes);
app.get('/api/baseline/status', baselineRoutes);
app.post('/api/baseline/reset', baselineRoutes);
app.get('/api/baseline/vocabulary', baselineRoutes);
app.post('/api/baseline/auto-learn', baselineRoutes);
app.put('/api/baseline/auto-learn', baselineRoutes);
app.post('/api/baseline/adjust', baselineRoutes);
app.get('/api/baseline/season', baselineRoutes);
app.get('/api/baseline/versions', baselineRoutes);
app.get('/api/baseline/versions/:id', baselineRoutes);
app.post('/api/baseline/versions/:id/restore', baselineRoutes);
app.post('/api/baseline/save-version', baselineRoutes);

// Scheduler management routes
app.use('/api/scheduler', schedulerRoutes);

// Push notification management routes
app.use('/api/push', pushRoutes);

// ─────────────────────────────────────────────────────────────
// Error handling
// ─────────────────────────────────────────────────────────────

// 404 handler
app.use((req: Request, res: Response) => {
  res.status(404).json({
    success: false,
    error: {
      category: ErrorCategory.PERSISTENT,
      code: 'NOT_FOUND',
      message: `Route ${req.method} ${req.path} not found`,
      details: { path: req.path },
      isOperational: true,
      timestamp: new Date().toISOString(),
    },
  });
});

// Global error handler - enhanced with error categorization
app.use(enhancedErrorHandler);

// ─────────────────────────────────────────────────────────────
// Server startup
// ─────────────────────────────────────────────────────────────

// Cached Python engine availability
let _pythonEngineAvailable: boolean | null = null;
let _pythonEngineCheckTime: number = 0;
const PYTHON_CHECK_CACHE_TTL = 60000; // Cache Python check for 1 minute

/**
 * Check if Python engine is available by attempting to invoke it
 * This actually tests if Python can be called and the api_wrapper can be imported
 */
async function checkPythonEngineAsync(): Promise<boolean> {
  // Return cached value if still valid
  const now = Date.now();
  if (_pythonEngineAvailable !== null && (now - _pythonEngineCheckTime) < PYTHON_CHECK_CACHE_TTL) {
    return _pythonEngineAvailable;
  }

  return new Promise((resolve) => {
    try {
      const projectRoot = path.resolve(__dirname, '../../..');
      const pythonPath = path.join(projectRoot, 'src', 'python');

      // Check if Python is available by running a simple test
      const testScript = `
import sys
sys.path.insert(0, r'${pythonPath.replace(/\\/g, '\\\\')}')
try:
    from api_wrapper import get_engine, EngineConfig
    print('OK')
except Exception as e:
    print(f'ERROR: {e}')
    sys.exit(1)
`;

      const proc = spawn('python', ['-c', testScript], {
        cwd: projectRoot,
        stdio: ['pipe', 'pipe', 'pipe'],
        timeout: 15000,
      });

      let stdout = '';
      let stderr = '';
      let resolved = false;

      const timeoutId = setTimeout(() => {
        if (!resolved) {
          proc.kill();
          if (!_pythonEngineAvailable) {
            console.log('Python engine check: timeout');
          }
          _pythonEngineAvailable = false;
          _pythonEngineCheckTime = Date.now();
          resolve(false);
        }
      }, 12000);

      proc.stdout?.on('data', (data: Buffer) => {
        stdout += data.toString();
      });

      proc.stderr?.on('data', (data: Buffer) => {
        stderr += data.toString();
      });

      proc.on('error', (err) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          console.log(`Python engine check: failed - ${err.message}`);
          _pythonEngineAvailable = false;
          _pythonEngineCheckTime = now;
          resolve(false);
        }
      });

      proc.on('close', (code) => {
        if (!resolved) {
          resolved = true;
          clearTimeout(timeoutId);
          if (code === 0 && stdout.includes('OK')) {
            console.log('Python engine check: available');
            _pythonEngineAvailable = true;
          } else {
            console.log(`Python engine check: failed (code ${code}) - ${stderr.substring(0, 200)}`);
            _pythonEngineAvailable = false;
          }
          _pythonEngineCheckTime = now;
          resolve(_pythonEngineAvailable);
        }
      });

    } catch (err) {
      console.log(`Python engine check: exception - ${err}`);
      _pythonEngineAvailable = false;
      _pythonEngineCheckTime = now;
      resolve(false);
    }
  });
}

/**
 * Synchronous check for Python engine (uses cached value)
 */
function checkPythonEngine(): boolean {
  if (_pythonEngineAvailable !== null) {
    return _pythonEngineAvailable;
  }
  // If not checked yet, assume available until async check completes
  // The health endpoint will use the async version
  return true;
}

/**
 * Register circuit breakers for the application
 * Note: Default circuit breakers are auto-registered in circuitBreaker.ts
 * This function logs the registration for visibility
 */
function registerCircuitBreakers(): void {
  console.log('Circuit breakers registered:');
  console.log(`  - python_engine: failure_threshold=5, recovery_timeout=60s`);
  console.log(`  - database: failure_threshold=3, recovery_timeout=30s`);
  console.log(`  - push_notification: failure_threshold=5, recovery_timeout=60s`);
}

async function startServer(): Promise<void> {
  // Register circuit breakers
  registerCircuitBreakers();

  // Check Python engine availability at startup
  const pythonAvailable = await checkPythonEngineAsync();

  // Auto-start scheduler if enabled
  const schedulerState = getSchedulerState();
  if (schedulerState.config.enabled) {
    startScheduler();
  }

  app.listen(PORT, () => {
    const authEnabled = process.env.API_AUTH_ENABLED === 'true';
    const rateLimitMax = process.env.RATE_LIMIT_MAX_REQUESTS || '100';
    const rateLimitWindow = (parseInt(process.env.RATE_LIMIT_WINDOW_MS || '60000', 10) / 1000).toString();

    // Get circuit breaker summary
    const cbStatus = getAllCircuitBreakerStatus();
    const cbSummary = Object.entries(cbStatus)
      .map(([name, cb]) => `${name}:${cb.state}`)
      .join(', ');

    console.log('═'.repeat(60));
    console.log('  门诊主诉语义漂移院感先行预警系统 - Web API');
    console.log(`  Server running on http://localhost:${PORT}`);
    console.log(`  API Version: ${API_VERSION}`);
    console.log(`  Python Engine: ${pythonAvailable ? 'Available' : 'Not Available (using JS fallback)'}`);
    console.log(`  API Auth: ${authEnabled ? 'Enabled (API Key required)' : 'Disabled'}`);
    console.log(`  Rate Limit: ${rateLimitMax} requests / ${rateLimitWindow}s`);
    console.log(`  Circuit Breakers: [${cbSummary}]`);
    console.log('═'.repeat(60));
    console.log('Available endpoints:');
    console.log('  POST   /api/drift/detect          - Detect semantic drift');
    console.log('  GET    /api/alert/history         - Query alert history');
    console.log('  POST   /api/baseline/update        - Update baseline');
    console.log('  GET    /api/baseline/status        - Get baseline status');
    console.log('  POST   /api/baseline/reset        - Reset baseline');
    console.log('  POST   /api/baseline/auto-learn   - Auto-learn from new records');
    console.log('  PUT    /api/baseline/auto-learn   - Enable/disable auto-learn');
    console.log('  POST   /api/baseline/adjust        - Seasonal/holiday adjustment');
    console.log('  GET    /api/baseline/season       - Get season info');
    console.log('  GET    /api/baseline/versions     - List baseline versions');
    console.log('  POST   /api/baseline/save-version - Save current baseline');
    console.log('  GET    /api/health                 - Health check (no auth required)');
    console.log('  GET    /api/scheduler/status      - Scheduler status');
    console.log('  POST   /api/scheduler/config      - Update scheduler config');
    console.log('  POST   /api/scheduler/start       - Start scheduler');
    console.log('  POST   /api/scheduler/stop        - Stop scheduler');
    console.log('  POST   /api/scheduler/trigger     - Trigger manual detection');
    console.log('  GET    /api/push/configs          - List push configurations');
    console.log('  POST   /api/push/configs          - Add push configuration');
    console.log('  PUT    /api/push/configs/:id     - Update push configuration');
    console.log('  DELETE /api/push/configs/:id     - Delete push configuration');
    console.log('  GET    /api/push/status          - Get push status');
    console.log('  POST   /api/push/test/:id        - Test push');
    console.log('  POST   /api/push/send            - Push alert');
    console.log('  POST   /api/push/send-batch      - Push alerts batch');
    console.log('═'.repeat(60));
  });
}

// Start server if this is the main module
startServer();

export { app, PORT };
