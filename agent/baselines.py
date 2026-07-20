# agent/baselines.py
# Three classical load balancing algorithms.
# These are the traditional methods that the
# RL agents must outperform to justify the
# complexity of the DRL approach.
#
# All three follow the same interface:
#   router = RoundRobin(ports)
#   port   = router.select(metrics)


import sys
import os
sys.path.insert(0, os.getcwd())
import config


class RoundRobin:
    """
    Rotates through servers in fixed sequence.
    0 → 1 → 2 → 0 → 1 → 2 ...

    Completely ignores server health.
    This is the most common default algorithm
    used by real-world load balancers.
    """

    def __init__(self, ports=None):
        self.ports   = ports or config.SERVER_PORTS
        self._index  = 0
        self.name    = "Round-Robin"

    def select(self, metrics=None):
        """Pick next server — ignores metrics entirely."""
        port = self.ports[self._index % len(self.ports)]
        self._index += 1
        return port

    def reset(self):
        self._index = 0


class LeastConnections:
    """
    Always routes to whichever server has the
    fewest active requests (queue_depth).

    Smarter than Round-Robin but only looks at
    connection count — ignores latency, CPU,
    error rate, and memory.
    """

    def __init__(self, ports=None):
        self.ports = ports or config.SERVER_PORTS
        self.name  = "Least-Connections"

    def select(self, metrics: dict):
        """
        Pick server with lowest queue_depth.

        metrics format:
        {
            8001: {"queue_depth": 2, "avg_latency": 35, ...},
            8002: {"queue_depth": 0, "avg_latency": 70, ...},
            8003: {"queue_depth": 1, "avg_latency": 150, ...},
        }
        """
        best_port  = self.ports[0]
        best_queue = float("inf")

        for port in self.ports:
            m     = metrics.get(port, {})
            queue = m.get("queue_depth", 0)
            if queue < best_queue:
                best_queue = queue
                best_port  = port

        return best_port

    def reset(self):
        pass


class WeightedRoundRobin:
    """
    Distributes traffic based on pre-configured
    server capacity weights.

    Higher weight = more traffic sent to that server.
    Weights are FIXED at startup — cannot adapt
    if a server degrades mid-session.

    Default weights reflect server personalities:
    Server 1 (fast)   → weight 5
    Server 2 (medium) → weight 3
    Server 3 (slow)   → weight 2
    """

    def __init__(self, ports=None, weights=None):
        self.ports   = ports   or config.SERVER_PORTS
        self.weights = weights or [5, 3, 2]
        self.name    = "Weighted-Round-Robin"

        # Build weighted sequence
        # e.g. weights [5,3,2] → [0,0,0,0,0,1,1,1,2,2]
        self._sequence = []
        for i, w in enumerate(self.weights):
            self._sequence.extend([i] * w)
        self._index = 0

    def select(self, metrics=None):
        """Pick server based on weight sequence."""
        idx  = self._sequence[self._index % len(self._sequence)]
        port = self.ports[idx]
        self._index += 1
        return port

    def reset(self):
        self._index = 0