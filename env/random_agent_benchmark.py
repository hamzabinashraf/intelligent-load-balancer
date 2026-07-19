# env/random_agent_benchmark.py
# ─────────────────────────────────────────────
# Measures the random agent's performance.
# This is our absolute baseline —
# the RL agent must beat this to be useful.
#
# Run: python env/random_agent_benchmark.py
# ─────────────────────────────────────────────

import sys
import os

from env.sanity_check import LoadBalancerEnv
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location(
    "load_balancer_env",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "load_balancer_env.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
LoadBalancerEnv = mod.LoadBalancerEnv

def benchmark_random(n_episodes=3, steps_per_episode=100):
    print("\n" + "="*55)
    print("  RANDOM AGENT BENCHMARK")
    print("  (Baseline to beat with DQN and PPO)")
    print("="*55)

    env = LoadBalancerEnv(max_steps=steps_per_episode)
    all_rewards   = []
    all_latencies = []
    action_counts = {0: 0, 1: 0, 2: 0}

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        ep_rewards   = []
        ep_latencies = []

        for _ in range(steps_per_episode):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            ep_rewards.append(reward)
            ep_latencies.append(info["latency_ms"])
            action_counts[action] += 1
            if terminated or truncated:
                break

        all_rewards.extend(ep_rewards)
        all_latencies.extend(ep_latencies)

        lats = sorted(ep_latencies)
        p50  = lats[int(len(lats)*0.50)]
        p99  = lats[int(len(lats)*0.99)]
        print(f"\n  Episode {ep+1}:")
        print(f"    Avg reward  : {np.mean(ep_rewards):.4f}")
        print(f"    Avg latency : {np.mean(ep_latencies):.1f} ms")
        print(f"    P50 latency : {p50:.1f} ms")
        print(f"    P99 latency : {p99:.1f} ms")

    total = sum(action_counts.values())
    lats_sorted = sorted(all_latencies)
    p50_all = lats_sorted[int(len(lats_sorted)*0.50)]
    p95_all = lats_sorted[int(len(lats_sorted)*0.95)]
    p99_all = lats_sorted[int(len(lats_sorted)*0.99)]

    print(f"\n  {'═'*48}")
    print(f"  OVERALL RANDOM AGENT BASELINE")
    print(f"  {'─'*48}")
    print(f"  Avg reward  : {np.mean(all_rewards):.4f}")
    print(f"  Avg latency : {np.mean(all_latencies):.1f} ms")
    print(f"  P50 latency : {p50_all:.1f} ms")
    print(f"  P95 latency : {p95_all:.1f} ms")
    print(f"  P99 latency : {p99_all:.1f} ms")
    print(f"  {'─'*48}")
    print(f"  Server distribution (random):")
    for a, port in enumerate([8001, 8002, 8003]):
        pct = 100 * action_counts[a] / total
        print(f"    Server {a+1} (port {port}): "
              f"{action_counts[a]} requests ({pct:.1f}%)")
    print(f"  {'─'*48}")
    print(f"  ← DQN and PPO must beat these numbers")
    print(f"  {'═'*48}\n")

    env.close()

if __name__ == "__main__":
    benchmark_random(n_episodes=3, steps_per_episode=100)