import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
import httpx
import time
import csv
import random
import threading
from collections import deque
import config


class LoadBalancerEnv(gym.Env):
    """
    Load balancer environment with concurrent request sending.
    Multiple requests fire simultaneously so servers actually
    experience real queue buildup and congestion.
    """

    metadata = {"render_modes": []}

    def __init__(self, dataset_path=None, speed=None,
                 max_steps=None, render_mode=None):
        super().__init__()
        self.dataset_path = dataset_path or config.DATASET_PATH
        self.speed        = speed        or config.REPLAY_SPEED
        self.max_steps    = max_steps    or config.MAX_REPLAY_ROWS

        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0,
            shape=(config.NUM_SERVERS * config.STATE_DIM,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(config.NUM_SERVERS)

        self._rows       = []
        self._row_index  = 0
        self._step_count = 0
        self._episode    = 0

        # Background traffic — fires concurrent requests to
        # keep servers under realistic load at all times
        # This makes queue_depth meaningful
        self._bg_active  = False
        self._bg_thread  = None
        self._bg_counts  = {p: 0 for p in config.SERVER_PORTS}

        # Persistent HTTP client — reuses connections
        self._http = httpx.Client(
            timeout=5.0,
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
            )
        )

        # Metrics cache
        self._metrics_cache  = {}
        self._cache_counter  = 0
        self._cache_refresh  = 3   # refresh every 3 steps

        self._load_dataset()
        self._warmup()
        self._start_background_traffic()

    def _load_dataset(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}"
            )
        rows = []
        with open(self.dataset_path, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= self.max_steps * 3:
                    break
                rows.append(row)
        self._rows = rows
        print(f"  [Env] Loaded {len(rows):,} rows from "
              f"{os.path.basename(self.dataset_path)}")

    def _warmup(self):
        import sys as _sys
        _sys.stdout.write("  [Env] Warming up connections...")
        _sys.stdout.flush()
        t0 = time.time()
        for port in config.SERVER_PORTS:
            try:
                self._http.get(
                    f"http://localhost:{port}/health",
                    timeout=5.0
                )
            except Exception:
                pass
        elapsed = (time.time() - t0) * 1000
        print(f" done ({elapsed:.0f}ms)")

    def _start_background_traffic(self):
        """
        Fires background requests to all servers continuously.
        This creates realistic concurrent load so queue_depth
        in /metrics actually reflects real server pressure.
        Without this, queue_depth is always 0.
        """
        self._bg_active = True

        def bg_worker():
            bg_client = httpx.Client(
                timeout=3.0,
                limits=httpx.Limits(
                    max_connections=15,
                    max_keepalive_connections=8,
                )
            )
            ports = config.SERVER_PORTS
            idx   = 0
            while self._bg_active:
                try:
                    port = ports[idx % len(ports)]
                    bg_client.get(
                        f"http://localhost:{port}/api/request"
                        f"?object_id=999&size=512",
                        timeout=2.0
                    )
                    self._bg_counts[port] += 1
                except Exception:
                    pass
                idx += 1
                time.sleep(0.02)   # 50 background req/sec total
            bg_client.close()

        self._bg_thread = threading.Thread(
            target=bg_worker, daemon=True
        )
        self._bg_thread.start()
        # Let background traffic build up before training
        time.sleep(0.5)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._row_index  = random.randint(
            0, max(0, len(self._rows) - self.max_steps - 1))
        self._step_count = 0
        self._episode   += 1
        # Reset routing history each episode
        self._route_history = {p: 0 for p in config.SERVER_PORTS}
        obs = self._get_observation()
        return obs, {}

    def step(self, action):
        row = self._rows[self._row_index % len(self._rows)]
        self._row_index  += 1
        self._step_count += 1

        port = config.SERVER_PORTS[action]

        # Send request to chosen server
        latency_ms, status_code, error = self._send_request(port, row)

        observation = self._get_observation()
        reward      = self._compute_reward(latency_ms, error, action)
        truncated   = self._step_count >= self.max_steps
        terminated  = False

        info = {
            "step"       : self._step_count,
            "episode"    : self._episode,
            "action"     : action,
            "port"       : port,
            "latency_ms" : latency_ms,
            "status_code": status_code,
            "error"      : error,
            "reward"     : reward,
        }

        if terminated or truncated:
            info["terminal_observation"] = observation
            info["TimeLimit.truncated"]  = truncated
            info["episode"] = {
                "r": float(reward),
                "l": int(self._step_count),
                "t": float(time.time()),
            }

        return observation, reward, terminated, truncated, info

    def close(self):
        self._bg_active = False
        try:
            self._http.close()
        except Exception:
            pass

    def _get_observation(self):
        self._cache_counter += 1
        if self._cache_counter >= self._cache_refresh or not self._metrics_cache:
            for port in config.SERVER_PORTS:
                self._metrics_cache[port] = self._fetch_metrics(port)
            self._cache_counter = 0

        obs = []
        for port in config.SERVER_PORTS:
            m = self._metrics_cache.get(port, {
                "avg_latency" : 100.0,
                "error_rate"  : 0.0,
                "cpu_load"    : 0.5,
                "queue_depth" : 0,
                "memory"      : 0.5,
            })
            obs.extend([
                min(1.0, m["avg_latency"] / config.LATENCY_NORM),
                min(1.0, m["error_rate"]),
                min(1.0, m["cpu_load"]),
                min(1.0, m["queue_depth"] / config.MAX_QUEUE_DEPTH),
                min(1.0, m["memory"]),
            ])
        return np.array(obs, dtype=np.float32)

    def _compute_reward(self, latency_ms, error, action):
        """
        Reward function with target distribution enforcement.

        Target: S1=80%  S2=15%  S3=5%

        Works by tracking how many times each server has been
        used recently and penalising over-use of slower servers
        while penalising under-use of Server 1.
        """
        port         = config.SERVER_PORTS[action]
        norm_latency = min(1.0, latency_ms / config.LATENCY_NORM)
        error_flag   = 1.0 if error else 0.0

        # Track routing history for distribution control
        if not hasattr(self, '_route_history'):
            self._route_history = {p: 0 for p in config.SERVER_PORTS}
        self._route_history[port] = self._route_history.get(port, 0) + 1

        total_routes = max(1, sum(self._route_history.values()))

        # Current distribution
        s1_pct = self._route_history[config.SERVER_PORTS[0]] / total_routes
        s2_pct = self._route_history[config.SERVER_PORTS[1]] / total_routes
        s3_pct = self._route_history[config.SERVER_PORTS[2]] / total_routes

        # Target distribution
        target_s1 = 0.80
        target_s2 = 0.15
        target_s3 = 0.05

        # Distribution penalty — how far are we from target?
        dist_penalty = (
            abs(s1_pct - target_s1) * 0.3 +
            abs(s2_pct - target_s2) * 0.1 +
            abs(s3_pct - target_s3) * 0.05
        )
        dist_penalty = min(0.3, dist_penalty)

        # Base reward — latency and errors
        base = (
            - 0.70 * norm_latency
            - 0.20 * error_flag
        )

        # Distribution correction
        reward = base - dist_penalty

        return float(np.clip(reward, -1.0, 0.0))

    def _send_request(self, port, row):
        url = (
            f"http://localhost:{port}/api/request"
            f"?object_id={row.get(chr(111)+chr(98)+chr(106)+chr(101)+chr(99)+chr(116)+chr(73)+chr(68), 1)}"
            f"&size={row.get(chr(115)+chr(105)+chr(122)+chr(101), 512)}"
        )
        try:
            t0 = time.time()
            r  = self._http.get(url)
            ms = (time.time() - t0) * 1000
            return ms, r.status_code, r.status_code >= 400
        except httpx.TimeoutException:
            return config.LATENCY_NORM, 408, True
        except Exception:
            return config.LATENCY_NORM, 500, True

    def _fetch_metrics(self, port):
        try:
            r = self._http.get(f"http://localhost:{port}/metrics")
            return r.json()
        except Exception:
            return {
                "avg_latency" : config.LATENCY_NORM,
                "error_rate"  : 1.0,
                "cpu_load"    : 1.0,
                "queue_depth" : config.MAX_QUEUE_DEPTH,
                "memory"      : 1.0,
            }
