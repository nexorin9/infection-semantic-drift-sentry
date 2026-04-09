/**
 * Request validation middleware
 */

import { Request, Response, NextFunction } from 'express';
import { ClinicRecord, DriftDetectRequest, AlertHistoryQuery, BaselineUpdateRequest, AlertLevel } from '../types';

// Extend Express Request to include validated body
declare global {
  namespace Express {
    interface Request {
      validatedBody?: DriftDetectRequest | BaselineUpdateRequest;
      validatedQuery?: AlertHistoryQuery;
    }
  }
}

/**
 * Validate date format (YYYY-MM-DD)
 */
function isValidDate(dateStr: string): boolean {
  const regex = /^\d{4}-\d{2}-\d{2}$/;
  if (!regex.test(dateStr)) return false;
  const date = new Date(dateStr);
  return date instanceof Date && !isNaN(date.getTime());
}

/**
 * Validate clinic record structure
 */
function isValidClinicRecord(record: unknown): record is ClinicRecord {
  if (!record || typeof record !== 'object') return false;
  const r = record as Record<string, unknown>;

  return (
    typeof r.date === 'string' &&
    isValidDate(r.date) &&
    typeof r.department === 'string' &&
    r.department.length > 0 &&
    typeof r.chief_complaint === 'string' &&
    r.chief_complaint.length > 0 &&
    typeof r.visit_type === 'string' &&
    r.visit_type.length > 0
  );
}

/**
 * Validate alert level
 */
function isValidAlertLevel(level: string): level is AlertLevel {
  return ['normal', 'concern', 'warning', 'urgent'].includes(level);
}

/**
 * Middleware to validate drift detection request body
 */
export function validateDriftDetectRequest(req: Request, res: Response, next: NextFunction): void {
  const body = req.body as DriftDetectRequest | undefined;

  // Check if body exists
  if (!body) {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_BODY',
        message: 'Request body is required',
      },
    });
    return;
  }

  // Validate records array
  if (!Array.isArray(body.records)) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_RECORDS',
        message: 'Field "records" must be an array of clinic records',
      },
    });
    return;
  }

  if (body.records.length === 0) {
    res.status(400).json({
      success: false,
      error: {
        code: 'EMPTY_RECORDS',
        message: 'Field "records" cannot be empty',
      },
    });
    return;
  }

  // Validate each record
  const invalidRecords: number[] = [];
  for (let i = 0; i < body.records.length; i++) {
    if (!isValidClinicRecord(body.records[i])) {
      invalidRecords.push(i);
    }
  }

  if (invalidRecords.length > 0) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_RECORD_FORMAT',
        message: `Invalid record format at indices: ${invalidRecords.join(', ')}`,
        details: {
          invalid_indices: invalidRecords,
          expected_fields: ['date (YYYY-MM-DD)', 'department', 'chief_complaint', 'visit_type'],
        },
      },
    });
    return;
  }

  // Validate optional parameters
  if (body.baseline_days !== undefined) {
    if (!Number.isInteger(body.baseline_days) || body.baseline_days < 1 || body.baseline_days > 365) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_BASELINE_DAYS',
          message: 'Field "baseline_days" must be an integer between 1 and 365',
        },
      });
      return;
    }
  }

  if (body.alert_threshold !== undefined) {
    if (typeof body.alert_threshold !== 'number' || body.alert_threshold < 0 || body.alert_threshold > 1) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_ALERT_THRESHOLD',
          message: 'Field "alert_threshold" must be a number between 0 and 1',
        },
      });
      return;
    }
  }

  if (body.window_size !== undefined) {
    if (!Number.isInteger(body.window_size) || body.window_size < 1 || body.window_size > 365) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_WINDOW_SIZE',
          message: 'Field "window_size" must be an integer between 1 and 365',
        },
      });
      return;
    }
  }

  if (body.lambda !== undefined) {
    if (typeof body.lambda !== 'number' || body.lambda <= 0 || body.lambda > 1) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_LAMBDA',
          message: 'Field "lambda" must be a number between 0 (exclusive) and 1',
        },
      });
      return;
    }
  }

  // Attach validated body to request
  req.validatedBody = body;
  next();
}

/**
 * Middleware to validate alert history query parameters
 */
export function validateAlertHistoryQuery(req: Request, res: Response, next: NextFunction): void {
  const query = req.query as Record<string, unknown>;

  const validatedQuery: AlertHistoryQuery = {
    limit: 100, // Default
  };

  // Validate department
  if (query.department !== undefined) {
    if (typeof query.department !== 'string' || query.department.length === 0) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_DEPARTMENT',
          message: 'Query parameter "department" must be a non-empty string',
        },
      });
      return;
    }
    validatedQuery.department = query.department;
  }

  // Validate level
  if (query.level !== undefined) {
    if (typeof query.level !== 'string' || !isValidAlertLevel(query.level)) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_LEVEL',
          message: 'Query parameter "level" must be one of: normal, concern, warning, urgent',
        },
      });
      return;
    }
    validatedQuery.level = query.level;
  }

  // Validate limit
  if (query.limit !== undefined) {
    const limit = parseInt(query.limit as string, 10);
    if (isNaN(limit) || limit < 1 || limit > 1000) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_LIMIT',
          message: 'Query parameter "limit" must be an integer between 1 and 1000',
        },
      });
      return;
    }
    validatedQuery.limit = limit;
  }

  // Validate start_date
  if (query.start_date !== undefined) {
    if (typeof query.start_date !== 'string' || !isValidDate(query.start_date)) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_START_DATE',
          message: 'Query parameter "start_date" must be in YYYY-MM-DD format',
        },
      });
      return;
    }
    validatedQuery.start_date = query.start_date;
  }

  // Validate end_date
  if (query.end_date !== undefined) {
    if (typeof query.end_date !== 'string' || !isValidDate(query.end_date)) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_END_DATE',
          message: 'Query parameter "end_date" must be in YYYY-MM-DD format',
        },
      });
      return;
    }
    validatedQuery.end_date = query.end_date;
  }

  // Attach validated query to request
  req.validatedQuery = validatedQuery;
  next();
}

/**
 * Middleware to validate baseline update request body
 */
export function validateBaselineUpdateRequest(req: Request, res: Response, next: NextFunction): void {
  const body = req.body as BaselineUpdateRequest | undefined;

  // Check if body exists
  if (!body) {
    res.status(400).json({
      success: false,
      error: {
        code: 'MISSING_BODY',
        message: 'Request body is required',
      },
    });
    return;
  }

  // Validate records array
  if (!Array.isArray(body.records)) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_RECORDS',
        message: 'Field "records" must be an array of clinic records',
      },
    });
    return;
  }

  if (body.records.length < 10) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INSUFFICIENT_RECORDS',
        message: 'Baseline update requires at least 10 records',
      },
    });
    return;
  }

  // Validate each record
  const invalidRecords: number[] = [];
  for (let i = 0; i < body.records.length; i++) {
    if (!isValidClinicRecord(body.records[i])) {
      invalidRecords.push(i);
    }
  }

  if (invalidRecords.length > 0) {
    res.status(400).json({
      success: false,
      error: {
        code: 'INVALID_RECORD_FORMAT',
        message: `Invalid record format at indices: ${invalidRecords.join(', ')}`,
      },
    });
    return;
  }

  // Validate optional parameters
  if (body.window_size !== undefined) {
    if (!Number.isInteger(body.window_size) || body.window_size < 1 || body.window_size > 365) {
      res.status(400).json({
        success: false,
        error: {
          code: 'INVALID_WINDOW_SIZE',
          message: 'Field "window_size" must be an integer between 1 and 365',
        },
      });
      return;
    }
  }

  // Attach validated body to request
  req.validatedBody = body;
  next();
}

/**
 * Generic error handling middleware
 */
export function errorHandler(err: Error, req: Request, res: Response, next: NextFunction): void {
  console.error('Unhandled error:', err);

  res.status(500).json({
    success: false,
    error: {
      code: 'INTERNAL_ERROR',
      message: 'An internal server error occurred',
      details: process.env.NODE_ENV === 'development' ? { message: err.message } : undefined,
    },
  });
}
