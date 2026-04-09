/**
 * Enhanced Error Handler Middleware
 * Provides comprehensive error handling, categorization, and recovery
 */

import { Request, Response, NextFunction } from 'express';
import { CircuitBreakerOpenError } from '../services/circuitBreaker';

export enum ErrorCategory {
  TRANSIENT = 'transient',           // Temporary errors (timeout, connection refused)
  PERSISTENT = 'persistent',          // Persistent errors (config, syntax)
  RESOURCE = 'resource',              // Resource errors (memory, disk)
  EXTERNAL = 'external',             // External dependency errors
  VALIDATION = 'validation',         // Input validation errors
  AUTHENTICATION = 'authentication', // Auth errors
  RATE_LIMIT = 'rate_limit',         // Rate limiting
  UNKNOWN = 'unknown',
}

export interface CategorizedError {
  category: ErrorCategory;
  code: string;
  message: string;
  details?: Record<string, unknown>;
  isOperational: boolean; // True if this is an expected/operational error
  timestamp: string;
}

export interface ErrorResponse {
  success: false;
  error: CategorizedError;
}

/**
 * Categorize an error based on its type and message
 */
export function categorizeError(error: Error, context: string = ''): CategorizedError {
  const errorStr = error.message.toLowerCase();
  const errorName = error.name || error.constructor.name;
  const timestamp = new Date().toISOString();

  // Validation errors
  if (errorName.includes('Validation') || errorName.includes('Validator')) {
    return {
      category: ErrorCategory.VALIDATION,
      code: 'VALIDATION_ERROR',
      message: error.message,
      details: { context },
      isOperational: true,
      timestamp,
    };
  }

  // Rate limiting
  if (errorName.includes('RateLimit') || errorStr.includes('rate limit') || errorStr.includes('too many requests')) {
    return {
      category: ErrorCategory.RATE_LIMIT,
      code: 'RATE_LIMIT_EXCEEDED',
      message: 'Rate limit exceeded. Please slow down your requests.',
      details: { context },
      isOperational: true,
      timestamp,
    };
  }

  // Authentication errors
  if (errorName.includes('Auth') || errorStr.includes('unauthorized') || errorStr.includes('forbidden') || errorStr.includes('api key')) {
    return {
      category: ErrorCategory.AUTHENTICATION,
      code: 'AUTH_ERROR',
      message: 'Authentication failed or unauthorized access.',
      details: { context },
      isOperational: true,
      timestamp,
    };
  }

  // Circuit breaker open
  if (error instanceof CircuitBreakerOpenError || errorName.includes('CircuitBreakerOpen')) {
    return {
      category: ErrorCategory.TRANSIENT,
      code: 'SERVICE_DEGRADED',
      message: 'Service temporarily degraded. Please retry later.',
      details: { context, retryAfter: 60 },
      isOperational: true,
      timestamp,
    };
  }

  // Transient errors (timeout, connection issues)
  if (
    errorStr.includes('timeout') ||
    errorStr.includes('timed out') ||
    errorStr.includes('connection refused') ||
    errorStr.includes('econnrefused') ||
    errorStr.includes('temporarily unavailable') ||
    errorStr.includes('network')
  ) {
    return {
      category: ErrorCategory.TRANSIENT,
      code: 'TRANSIENT_ERROR',
      message: 'Temporary service issue. Please retry.',
      details: { context, originalError: error.message },
      isOperational: true,
      timestamp,
    };
  }

  // Resource errors
  if (
    errorStr.includes('memory') ||
    errorStr.includes('disk') ||
    errorStr.includes('space') ||
    errorStr.includes('quota') ||
    errorStr.includes('limit')
  ) {
    return {
      category: ErrorCategory.RESOURCE,
      code: 'RESOURCE_ERROR',
      message: 'Resource limitation. Please try a smaller request.',
      details: { context },
      isOperational: true,
      timestamp,
    };
  }

  // External dependency errors
  if (
    errorName.includes('Python') ||
    errorName.includes('Spawn') ||
    errorStr.includes('python') ||
    errorStr.includes('subprocess') ||
    errorName.includes('ImportError') ||
    errorName.includes('ModuleNotFoundError')
  ) {
    return {
      category: ErrorCategory.EXTERNAL,
      code: 'EXTERNAL_SERVICE_ERROR',
      message: 'External service error. System is running in fallback mode.',
      details: { context },
      isOperational: true,
      timestamp,
    };
  }

  // Persistent errors
  if (
    errorStr.includes('syntax') ||
    errorStr.includes('parse') ||
    errorStr.includes('invalid') ||
    errorStr.includes('not found') ||
    errorStr.includes('does not exist')
  ) {
    return {
      category: ErrorCategory.PERSISTENT,
      code: 'PERSISTENT_ERROR',
      message: 'Configuration or data error.',
      details: { context },
      isOperational: false,
      timestamp,
    };
  }

  // Unknown
  return {
    category: ErrorCategory.UNKNOWN,
    code: 'INTERNAL_ERROR',
    message: process.env.NODE_ENV === 'production'
      ? 'An internal server error occurred'
      : error.message,
    details: { context },
    isOperational: false,
    timestamp,
  };
}

/**
 * Determine HTTP status code based on error category
 */
export function getHttpStatusCode(categorized: CategorizedError): number {
  switch (categorized.category) {
    case ErrorCategory.VALIDATION:
      return 400;
    case ErrorCategory.AUTHENTICATION:
      return 401;
    case ErrorCategory.RATE_LIMIT:
      return 429;
    case ErrorCategory.TRANSIENT:
    case ErrorCategory.EXTERNAL:
      return 503; // Service Unavailable (temporary)
    case ErrorCategory.RESOURCE:
      return 507; // Insufficient Storage
    case ErrorCategory.PERSISTENT:
      return 500; // Internal Server Error
    default:
      return 500;
  }
}

/**
 * Enhanced error handler middleware
 */
export function enhancedErrorHandler(
  err: Error,
  req: Request,
  res: Response,
  next: NextFunction
): void {
  console.error(`[ERROR] ${req.method} ${req.path}:`, err);

  const categorized = categorizeError(err, `${req.method} ${req.path}`);
  const statusCode = getHttpStatusCode(categorized);

  const response: ErrorResponse = {
    success: false,
    error: categorized,
  };

  // Add retry-after header for transient errors
  if (categorized.category === ErrorCategory.TRANSIENT) {
    res.setHeader('Retry-After', '60');
  }

  res.status(statusCode).json(response);
}

/**
 * Async handler wrapper to catch promise rejections
 */
export function asyncHandler(
  fn: (req: Request, res: Response, next: NextFunction) => Promise<unknown>
) {
  return (req: Request, res: Response, next: NextFunction) => {
    Promise.resolve(fn(req, res, next)).catch(next);
  };
}

/**
 * Create a not found handler for specific routes
 */
export function notFoundHandler(resource: string) {
  return (req: Request, res: Response) => {
    res.status(404).json({
      success: false,
      error: {
        category: ErrorCategory.PERSISTENT,
        code: 'NOT_FOUND',
        message: `${resource} not found`,
        details: { path: req.path },
        isOperational: true,
        timestamp: new Date().toISOString(),
      },
    });
  };
}

/**
 * Recovery handler for circuit breaker open states
 */
export function circuitBreakerRecoveryHandler(breakerName: string) {
  return (req: Request, res: Response) => {
    res.status(503).json({
      success: false,
      error: {
        category: ErrorCategory.TRANSIENT,
        code: 'SERVICE_DEGRADED',
        message: `Service ${breakerName} is temporarily unavailable. Please retry later.`,
        details: {
          breaker: breakerName,
          retryAfter: 60,
        },
        isOperational: true,
        timestamp: new Date().toISOString(),
      },
    });
  };
}
