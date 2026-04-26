"""
backend/services/metrics.py
Thread-safe in-process metrics store + Prometheus counters.
"""
import time
from collections import deque, defaultdict
from threading import Lock


class SystemMetrics:
    def __init__(self, history: int = 2000):
        self._lock          = Lock()
        self._start         = time.time()
        self._total         = 0
        self._errors        = 0
        self._latencies     = deque(maxlen=history)
        self._predictions   = deque(maxlen=history)   # store predicted prices
        self._loc_counts    = defaultdict(int)

    def record(self, latency_ms: float, price: float = 0, location: str = "", error: bool = False):
        with self._lock:
            self._total += 1
            self._latencies.append(latency_ms)
            if error:
                self._errors += 1
            else:
                self._predictions.append(price)
                if location:
                    self._loc_counts[location] += 1

    def snapshot(self) -> dict:
        with self._lock:
            lats  = list(self._latencies)
            preds = list(self._predictions)
            uptime = time.time() - self._start
            return {
                "uptime_seconds":        round(uptime, 1),
                "total_requests":        self._total,
                "successful_predictions": len(preds),
                "error_count":           self._errors,
                "error_rate_pct":        round(100 * self._errors / max(self._total, 1), 2),
                "avg_latency_ms":        round(sum(lats) / len(lats), 1) if lats else 0,
                "p95_latency_ms":        round(sorted(lats)[int(len(lats) * 0.95)], 1) if lats else 0,
                "avg_predicted_price":   round(sum(preds) / len(preds)) if preds else 0,
                "location_distribution": dict(self._loc_counts),
            }


# Singleton
metrics = SystemMetrics()
