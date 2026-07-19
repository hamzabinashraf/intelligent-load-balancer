# rewrite_env.py — complete clean rewrite of the environment
content = '''import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
import httpx
import time
import csv
import random
from collections import deque
import config


class LoadBalancerEnv(gym.Env):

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

        self._rows               = []
        self._row_index          = 0
        self._step_count         = 0
        self._episode            = 0
        self._recent_latencies   = deque(maxlen=100)
        self._recent_errors      = deque(maxlen=100)

        self._http = httpx.Client(
            timeout=5.0,
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
            )
        )

        self._load_dataset()
        self._warmup()

    def _load_dataset(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}\\n"
                f"Run: python data/download_datasets.py"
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

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._row_index  = random.randint(
            0, max(0, len(self._rows) - self.max_steps - 1))
        self._step_count = 0
        self._episode   += 1
        self._recent_latencies.clear()
        self._recent_errors.clear()
        obs = self._get_observation()
        return obs, {}

    def step(self, action):
        row = self._rows[self._row_index % len(self._rows)]
        self._row_index  += 1
        self._step_count += 1

        port = config.SERVER_PORTS[action]
        latency_ms, status_code, error = self._send_request(port, row)

        self._recent_latencies.append(latency_ms)
        self._recent_errors.append(1 if error else 0)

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
        return observation, reward, terminated, truncated, info

    def close(self):
        try:
            self._http.close()
        except Exception:
            pass

    def _get_observation(self):
        obs = []
        for port in config.SERVER_PORTS:
            m = self._fetch_metrics(port)
            obs.extend([
                min(1.0, m["avg_latency"] / config.LATENCY_NORM),
                min(1.0, m["error_rate"]),
                min(1.0, m["cpu_load"]),
                min(1.0, m["queue_depth"] / config.MAX_QUEUE_DEPTH),
                min(1.0, m["memory"]),
            ])
        return np.array(obs, dtype=np.float32)

    def _compute_reward(self, latency_ms, error, action):
        norm_latency = min(1.0, latency_ms / config.LATENCY_NORM)
        error_flag   = 1.0 if error else 0.0
        m            = self._fetch_metrics(config.SERVER_PORTS[action])
        overload     = min(1.0, m["queue_depth"] / config.MAX_QUEUE_DEPTH)
        reward = (
            - config.ALPHA * norm_latency
            - config.BETA  * error_flag
            - config.GAMMA * overload
        )
        return float(np.clip(reward, -1.0, 0.0))

    def _send_request(self, port, row):
        url = (
            f"http://localhost:{port}/api/request"
            f"?object_id={row.get(\'objectID\', 1)}"
            f"&size={row.get(\'size\', 512)}"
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
'''

with open("env/load_balancer_env.py", "w", encoding="utf-8") as f:
    f.write(content)

import os
size = os.path.getsize("env/load_balancer_env.py")
print(f"Written: {size} bytes")
print("Run: python test_env.py")