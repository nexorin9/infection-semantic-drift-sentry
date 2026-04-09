/**
 * Circuit Breaker Service
 * Implements the circuit breaker pattern for fault tolerance
 */

export class CircuitBreakerOpenError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CircuitBreakerOpenError';
  }
}

export enum CircuitState {
  CLOSED = 'closed',
  OPEN = 'open',
  HALF_OPEN = 'half_open',
}

export interface CircuitBreakerConfig {
  name: string;
  failureThreshold: number;
  recoveryTimeout: number; // in milliseconds
  halfOpenMaxCalls: number;
}

export interface CircuitBreakerStatus {
  name: string;
  state: CircuitState;
  failureCount: number;
  successCount: number;
  lastFailureTime: string | null;
  openedTime: string | null;
}

export class CircuitBreaker {
  private state: CircuitState = CircuitState.CLOSED;
  private failureCount: number = 0;
  private successCount: number = 0;
  private lastFailureTime: Date | null = null;
  private openedTime: Date | null = null;
  private halfOpenCalls: number = 0;

  constructor(private config: CircuitBreakerConfig) {}

  get currentState(): CircuitState {
    if (this.state === CircuitState.OPEN) {
      // Check if we should transition to half-open
      if (this.openedTime && Date.now() - this.openedTime.getTime() >= this.config.recoveryTimeout) {
        this.state = CircuitState.HALF_OPEN;
        this.halfOpenCalls = 0;
        console.log(`CircuitBreaker [${this.config.name}]: OPEN -> HALF_OPEN (recovery timeout reached)`);
      }
    }
    return this.state;
  }

  canExecute(): boolean {
    return this.currentState !== CircuitState.OPEN;
  }

  recordSuccess(): void {
    if (this.state === CircuitState.HALF_OPEN) {
      this.successCount++;
      if (this.successCount >= this.config.halfOpenMaxCalls) {
        this.state = CircuitState.CLOSED;
        this.failureCount = 0;
        this.successCount = 0;
        console.log(`CircuitBreaker [${this.config.name}]: HALF_OPEN -> CLOSED (recovery successful)`);
      }
    } else if (this.state === CircuitState.CLOSED) {
      // Decay failure count on success
      this.failureCount = Math.max(0, this.failureCount - 1);
    }
  }

  recordFailure(error?: Error): void {
    this.failureCount++;
    this.lastFailureTime = new Date();

    if (this.state === CircuitState.HALF_OPEN) {
      // Failure in half-open immediately opens the breaker
      this.state = CircuitState.OPEN;
      this.openedTime = new Date();
      this.halfOpenCalls = 0;
      console.warn(`CircuitBreaker [${this.config.name}]: HALF_OPEN -> OPEN (call failed: ${error?.message || 'unknown'})`);
    } else if (this.state === CircuitState.CLOSED) {
      if (this.failureCount >= this.config.failureThreshold) {
        this.state = CircuitState.OPEN;
        this.openedTime = new Date();
        console.warn(`CircuitBreaker [${this.config.name}]: CLOSED -> OPEN (failure threshold reached: ${this.failureCount})`);
      }
    }
  }

  getStatus(): CircuitBreakerStatus {
    return {
      name: this.config.name,
      state: this.currentState,
      failureCount: this.failureCount,
      successCount: this.successCount,
      lastFailureTime: this.lastFailureTime?.toISOString() || null,
      openedTime: this.openedTime?.toISOString() || null,
    };
  }

  /**
   * Execute a function with circuit breaker protection
   */
  async execute<T>(
    fn: () => Promise<T>,
    fallback?: () => Promise<T>
  ): Promise<T> {
    if (!this.canExecute()) {
      console.warn(`CircuitBreaker [${this.config.name}]: OPEN - rejecting call`);
      if (fallback) {
        console.info(`CircuitBreaker [${this.config.name}]: Calling fallback`);
        return fallback();
      }
      throw new Error(`Circuit breaker ${this.config.name} is OPEN`);
    }

    try {
      const result = await fn();
      this.recordSuccess();
      return result;
    } catch (error) {
      this.recordFailure(error instanceof Error ? error : undefined);
      if (fallback) {
        console.info(`CircuitBreaker [${this.config.name}]: Calling fallback after failure`);
        return fallback();
      }
      throw error;
    }
  }
}

// Circuit breaker instances for different services
export const pythonEngineCircuit = new CircuitBreaker({
  name: 'python_engine',
  failureThreshold: 5,
  recoveryTimeout: 60000, // 1 minute
  halfOpenMaxCalls: 3,
});

export const databaseCircuit = new CircuitBreaker({
  name: 'database',
  failureThreshold: 3,
  recoveryTimeout: 30000, // 30 seconds
  halfOpenMaxCalls: 2,
});

export const pushNotificationCircuit = new CircuitBreaker({
  name: 'push_notification',
  failureThreshold: 5,
  recoveryTimeout: 60000, // 1 minute
  halfOpenMaxCalls: 3,
});

// Global circuit breaker registry
const circuitBreakers: Map<string, CircuitBreaker> = new Map();

// Auto-register default circuit breakers
circuitBreakers.set('python_engine', pythonEngineCircuit);
circuitBreakers.set('database', databaseCircuit);
circuitBreakers.set('push_notification', pushNotificationCircuit);

export function registerCircuitBreaker(name: string, cb: CircuitBreaker): void {
  circuitBreakers.set(name, cb);
}

export function getCircuitBreaker(name: string): CircuitBreaker | undefined {
  return circuitBreakers.get(name);
}

export function getAllCircuitBreakerStatus(): Record<string, CircuitBreakerStatus> {
  const status: Record<string, CircuitBreakerStatus> = {};
  circuitBreakers.forEach((cb, name) => {
    status[name] = cb.getStatus();
  });
  return status;
}
