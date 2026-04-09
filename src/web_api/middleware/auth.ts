/**
 * API Key Authentication Middleware
 * Provides API Key based authentication for protecting API endpoints
 */

import { Request, Response, NextFunction } from 'express';

// API Key configuration interface
export interface AuthConfig {
  enabled: boolean;
  validApiKeys: Set<string>;
  headerName: string;
}

// Load configuration from environment variables
function loadAuthConfig(): AuthConfig {
  const enabled = process.env.API_AUTH_ENABLED === 'true';
  const apiKeysEnv = process.env.API_KEYS || '';

  // Support multiple API keys separated by comma
  const validApiKeys = new Set(
    apiKeysEnv
      .split(',')
      .map(k => k.trim())
      .filter(k => k.length > 0)
  );

  const headerName = process.env.API_KEY_HEADER || 'X-API-Key';

  return {
    enabled,
    validApiKeys,
    headerName,
  };
}

// Singleton config instance
let _authConfig: AuthConfig | null = null;

/**
 * Get or create auth configuration
 */
function getAuthConfig(): AuthConfig {
  if (!_authConfig) {
    _authConfig = loadAuthConfig();
  }
  return _authConfig;
}

/**
 * Refresh auth configuration (useful when env vars change)
 */
export function refreshAuthConfig(): void {
  _authConfig = loadAuthConfig();
}

/**
 * API Key authentication middleware
 * Checks for valid API Key in request headers
 *
 * Authentication is skipped if API_AUTH_ENABLED is not 'true'
 */
export function apiKeyAuth(req: Request, res: Response, next: NextFunction): void {
  const config = getAuthConfig();

  // Skip authentication if disabled
  if (!config.enabled) {
    next();
    return;
  }

  // Skip health check endpoint
  if (req.path === '/api/health' || req.path === '/api') {
    next();
    return;
  }

  const apiKey = req.headers[config.headerName.toLowerCase()] as string | undefined;

  // Check if API Key is provided
  if (!apiKey) {
    res.status(401).json({
      success: false,
      error: {
        code: 'MISSING_API_KEY',
        message: `API Key is required. Please provide it in the "${config.headerName}" header.`,
      },
    });
    return;
  }

  // Validate API Key
  if (!config.validApiKeys.has(apiKey)) {
    res.status(403).json({
      success: false,
      error: {
        code: 'INVALID_API_KEY',
        message: 'Invalid API Key. Please check your credentials.',
      },
    });
    return;
  }

  // Authentication successful
  next();
}

/**
 * Simple API Key management utilities
 */
export const apiKeyUtils = {
  /**
   * Validate if an API Key format is acceptable
   * (minimum 32 characters, alphanumeric + basic symbols)
   */
  isValidKeyFormat(key: string): boolean {
    return key.length >= 32 && /^[a-zA-Z0-9_-]+$/.test(key);
  },

  /**
   * Generate a new random API Key
   */
  generateKey(length: number = 48): string {
    const chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-';
    let result = '';
    for (let i = 0; i < length; i++) {
      result += chars.charAt(Math.floor(Math.random() * chars.length));
    }
    return result;
  },
};
