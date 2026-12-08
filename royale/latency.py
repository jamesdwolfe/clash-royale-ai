"""Bounded stage distributions; capture timestamps are never moved forward."""
from collections import defaultdict, deque
import math
from statistics import median
import threading

from royale.competitive_benchmark import percentiles


class Latency:
    def __init__(self, capacity=2048):
        self.capacity = capacity
        self.values = defaultdict(lambda: deque(maxlen=capacity))
        self.counts = defaultdict(int)
        self.lock = threading.Lock()

    def add(self, stage, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds < 0:
            return
        with self.lock:
            self.values[stage].append(float(milliseconds))
            self.counts[stage] += 1

    def report(self):
        with self.lock:
            return {k: {**percentiles(list(v)), "total_samples": self.counts[k]}
                    for k, v in self.values.items()}

    def recent_median(self, stage, fallback, limit=20):
        with self.lock:
            values = list(self.values.get(stage, ()))[-limit:]
        return float(median(values)) if values else fallback
