/**
 * Rate Limiting Middleware
 * Provides request rate limiting to prevent API abuse
 */

import rateLimit from 'express-rate-limit';

// Rate limit configuration interface
export interface RateLimitConfig {
  windowMs: number;       // Time window in milliseconds
  maxRequests: number;    // Maximum requests per window
  message: string;        // Error message when limit exceeded
  standardHeaders: boolean; // Return rate limit info in headers
  legacyHeaders: boolean;  // Disable X-RateLimit-* headers
}

/**
 * Load rate limit configuration from environment variables
 */
function loadRateLimitConfig(): RateLimitConfig {
  return {
    windowMs: parseInt(process.env.RATE_LIMIT_WINDOW_MS || '60000', 10), // Default: 1 minute
    maxRequests: parseInt(process.env.RATE_LIMIT_MAX_REQUESTS || '100', 10), // Default: 100 requests per window
    message: process.env.RATE_LIMIT_MESSAGE || 'Too many requests, please try again later.',
    standardHeaders: true,
    legacyHeaders: false,
  };
}

// Singleton config instance
let _rateLimitConfig: RateLimitConfig | null = null;

/**
 * Get or create rate limit configuration
 */
function getRateLimitConfig(): RateLimitConfig {
  if (!_rateLimitConfig) {
    _rateLimitConfig = loadRateLimitConfig();
  }
  return _rateLimitConfig;
}

/**
 * Refresh rate limit configuration
 */
export function refreshRateLimitConfig(): void {
  _rateLimitConfig = loadRateLimitConfig();
}

/**
 * Create rate limiter middleware
 * Applied to all API routes except health check
 */
export function createRateLimiter() {
  const config = getRateLimitConfig();

  return rateLimit({
    windowMs: config.windowMs,
    max: config.maxRequests,
    message: {
      success: false,
      error: {
        code: 'RATE_LIMIT_EXCEEDED',
        message: config.message,
        retryAfter: Math.ceil(config.windowMs / 1000),
      },
    },
    standardHeaders: config.standardHeaders,
    legacyHeaders: config.legacyHeaders,
    // Skip rate limiting for health check
    skip: (req) => req.path === '/api/health' || req.path === '/api',
    // Use IP address as key
    keyGenerator: (req) => {
      return req.ip || 'unknown';
    },
  });
}

/**
 * Stricter rate limiter for authentication-related endpoints
 * (e.g., login attempts)
 */
export function createAuthRateLimiter() {
  const config = getRateLimitConfig();

  // Stricter limits: 10 requests per minute for auth operations
  return rateLimit({
    windowMs: 60000, // 1 minute
    max: 10,
    message: {
      success: false,
      error: {
        code: 'AUTH_RATE_LIMIT_EXCEEDED',
        message: 'Too many authentication attempts, please try again later.',
        retryAfter: 60,
      },
    },
    standardHeaders: true,
    legacyHeaders: false,
    keyGenerator: (req) => {
      return req.ip || 'unknown';
    },
  });
}
