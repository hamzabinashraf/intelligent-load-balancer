# servers/utils.py
# ─────────────────────────────────────────────
# Shared utilities for all three FastAPI servers
# Tracks live metrics that the RL agent reads
# ─────────────────────────────────────────────

import time
import psutil
import threading
from collections import deque

class ServerMetrics:
    """
    Tracks live performance metrics for one server.
    The RL agent reads these via the /metrics endpoint.
    """

    def __init__(self, server_id: int, window: int = 50):
        self.server_id     = server_id
        self.window        = window        # rolling window size
        self._lock         = threading.Lock()

        # Rolling history (last N requests)
        self._latencies    = deque(maxlen=window)
        self._errors       = deque(maxlen=window)
        self._active       = 0             # requests being processed right now
        self._total        = 0             # all-time total requests
        self._error_total  = 0             # all-time total errors

    # ── Called at start of every request ─────────
    def request_start(self):
        with self._lock:
            self._active += 1
            self._total  += 1

    # ── Called at end of every request ───────────
    def request_end(self, latency_ms: float, is_error: bool):
        with self._lock:
            self._active = max(0, self._active - 1)
            self._latencies.append(latency_ms)
            self._errors.append(1 if is_error else 0)
            if is_error:
                self._error_total += 1

    # ── Snapshot for /metrics endpoint ───────────
    def snapshot(self) -> dict:
        with self._lock:
            lats  = list(self._latencies)
            errs  = list(self._errors)

            avg_latency  = sum(lats) / len(lats) if lats else 0.0
            error_rate   = sum(errs) / len(errs) if errs else 0.0
            cpu_load     = psutil.cpu_percent(interval=None) / 100.0
            mem_usage    = psutil.virtual_memory().percent / 100.0
            queue_depth  = self._active

        return {
            "server_id"   : self.server_id,
            "avg_latency" : round(avg_latency, 2),
            "error_rate"  : round(error_rate, 4),
            "cpu_load"    : round(cpu_load, 4),
            "queue_depth" : queue_depth,
            "memory"      : round(mem_usage, 4),
            "total_reqs"  : self._total,
            "total_errors": self._error_total,
        }