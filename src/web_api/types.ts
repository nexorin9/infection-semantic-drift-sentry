/**
 * TypeScript type definitions for Web API
 */

/**
 * Clinic record data structure
 */
export interface ClinicRecord {
  date: string;           // Format: YYYY-MM-DD
  department: string;      // e.g., "内科", "儿科", "急诊科"
  chief_complaint: string; // Patient's chief complaint text
  visit_type: string;     // e.g., "门诊", "复诊", "急诊"
  patient_id?: string;     // Optional patient identifier
}

/**
 * Drift detection request payload
 */
export interface DriftDetectRequest {
  records: ClinicRecord[];
  department?: string;     // Optional department filter
  baseline_days?: number;  // Number of baseline days (default: 30)
  alert_threshold?: number; // JS-divergence alert threshold (default: 0.15)
  window_size?: number;     // Sliding window size (default: 30)
  lambda?: number;         // EWMA smoothing factor (default: 0.3)
}

/**
 * Drift detection result for a single day
 */
export interface DriftResultItem {
  date: string;
  department: string;
  js_divergence: number;
  ewma_value: number;
  ewma_ucl: number;
  ewma_lcl: number;
  is_anomaly: boolean;
  alert_level: AlertLevel;
  alert_message: string;
  drift_level: string;
  top_terms: string[];
  record_count: number;
}

/**
 * Alert level enum
 */
export type AlertLevel = 'normal' | 'concern' | 'warning' | 'urgent';

/**
 * Drift detection response
 */
export interface DriftDetectResponse {
  success: boolean;
  results: DriftResultItem[];
  statistics: AlertStatistics;
  vocabulary_size: number;
  baseline_days: number;
  errors?: string[];
}

/**
 * Alert statistics
 */
export interface AlertStatistics {
  total_alerts: number;
  by_level: {
    normal: number;
    concern: number;
    warning: number;
    urgent: number;
  };
  current_season: 'flu_season' | 'non_flu_season';
  whitelisted_departments: number;
}

/**
 * Alert history query parameters
 */
export interface AlertHistoryQuery {
  department?: string;
  level?: AlertLevel;
  limit?: number;  // Default: 100
  start_date?: string;
  end_date?: string;
}

/**
 * Single alert record
 */
export interface AlertRecord {
  date: string;
  department: string;
  alert_level: AlertLevel;
  js_divergence: number;
  ewma_value: number;
  z_score: number;
  drift_level: string;
  consecutive_count: number;
  is_whitelisted: boolean;
  season: 'flu_season' | 'non_flu_season';
  message: string;
  details: {
    ucl: number;
    lcl: number;
    is_anomaly: boolean;
    ewma_alert_level: string;
  };
}

/**
 * Alert history response
 */
export interface AlertHistoryResponse {
  success: boolean;
  alerts: AlertRecord[];
  total: number;
  statistics: AlertStatistics;
}

/**
 * Baseline update request
 */
export interface BaselineUpdateRequest {
  records: ClinicRecord[];
  department?: string;
  window_size?: number;
}

/**
 * Baseline update response
 */
export interface BaselineUpdateResponse {
  success: boolean;
  message: string;
  vocabulary_size: number;
  baseline_days: number;
  department?: string;
}

/**
 * Health check response
 */
export interface HealthCheckResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  timestamp: string;
  version: string;
  python_engine_available: boolean;
  baseline_initialized: boolean;
  last_detection_time?: string;
  data_source_connection: 'connected' | 'disconnected' | 'error';
  db_record_counts?: {
    detection_results: number;
    alert_history: number;
    baselines: number;
  };
  baseline_status?: {
    has_baseline: boolean;
    departments_with_baseline: number;
    vocabulary_size: number;
  };
}

/**
 * API error response
 */
export interface ApiError {
  success: false;
  error: {
    code: string;
    message: string;
    details?: Record<string, unknown>;
  };
}
