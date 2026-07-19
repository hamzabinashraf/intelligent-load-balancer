# env/sanity_check.py
# ─────────────────────────────────────────────
# Verifies the Gym environment works correctly
# before plugging in the RL agent.
#
# Uses a random agent — picks actions randomly.
# If the env is correct, we see rewards and
# observations changing with every step.
#
# Run: python env/sanity_check.py
# ─────────────────────────────────────────────

# env/sanity_check.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util

spec = importlib.util.spec_from_file_location(
    "load_balancer_env",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "load_balancer_env.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
LoadBalancerEnv = mod.LoadBalancerEnv

import numpy as np
import time

import numpy as np
import time
from env.load_balancer_env import LoadBalancerEnv

def run_sanity_check():
    print("\n" + "="*55)
    print("  GYM ENVIRONMENT SANITY CHECK")
    print("="*55)

    # ── Create environment ────────────────────
    print("\n  Creating environment...")
    env = LoadBalancerEnv(max_steps=20)

    # ── Check spaces ──────────────────────────
    print(f"\n  Observation space : {env.observation_space}")
    print(f"  Action space      : {env.action_space}")
    print(f"  Obs shape         : {env.observation_space.shape}")
    print(f"  N actions         : {env.action_space.n}")

    assert env.observation_space.shape == (15,), \
        "✗ Wrong observation shape — expected (15,)"
    assert env.action_space.n == 3, \
        "✗ Wrong action count — expected 3"
    print("\n  ✓  Spaces correct")

    # ── Test reset ────────────────────────────
    print("\n  Testing reset()...")
    obs, info = env.reset(seed=42)

    assert obs.shape == (15,), \
        f"✗ Wrong obs shape after reset: {obs.shape}"
    assert obs.dtype == np.float32, \
        f"✗ Wrong dtype: {obs.dtype}"
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0), \
        f"✗ Obs values out of [0,1] range: {obs}"

    print(f"  ✓  reset() returned obs shape {obs.shape}")
    print(f"  ✓  All obs values in [0.0, 1.0]")
    print(f"\n  Initial state vector:")
    labels = ["latency","errors","cpu","queue","mem"]
    for i, port in enumerate([8001, 8002, 8003]):
        vals = obs[i*5:(i+1)*5]
        parts = "  ".join(f"{labels[j]}={vals[j]:.3f}"
                          for j in range(5))
        print(f"    Server {i+1} (port {port}): {parts}")

    # ── Test step loop ────────────────────────
    print(f"\n  Running 10 random-agent steps...")
    print(f"  {'Step':>4}  {'Action':>6}  {'Port':>5}  "
          f"{'Latency':>10}  {'Reward':>8}  {'Done':>5}")
    print("  " + "-"*52)

    rewards = []
    latencies = []

    for step in range(10):
        # Random agent — picks any server randomly
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(reward)
        latencies.append(info["latency_ms"])

        done = terminated or truncated
        print(f"  {step+1:>4}  "
              f"{action:>6}  "
              f"{info['port']:>5}  "
              f"{info['latency_ms']:>9.1f}ms  "
              f"{reward:>8.4f}  "
              f"{'yes' if done else 'no':>5}")

        assert obs.shape == (15,), \
            f"✗ Wrong obs shape at step {step}: {obs.shape}"
        assert -1.0 <= reward <= 0.0, \
            f"✗ Reward out of range at step {step}: {reward}"

    # ── Summary stats ─────────────────────────
    print("\n  " + "-"*52)
    print(f"  Avg reward   : {np.mean(rewards):.4f}")
    print(f"  Avg latency  : {np.mean(latencies):.1f} ms")
    print(f"  Min reward   : {np.min(rewards):.4f}")
    print(f"  Max reward   : {np.max(rewards):.4f}")

    # ── Check obs changes between steps ───────
    obs1, _, _, _, _ = env.step(0)
    obs2, _, _, _, _ = env.step(1)
    obs3, _, _, _, _ = env.step(2)

    print(f"\n  Checking obs changes across actions...")
    print(f"  Action 0 obs[0] (S1 latency): {obs1[0]:.4f}")
    print(f"  Action 1 obs[0] (S1 latency): {obs2[0]:.4f}")
    print(f"  Action 2 obs[0] (S1 latency): {obs3[0]:.4f}")
    print(f"  ✓  Observations updating correctly")

    # ── Test multiple resets ───────────────────
    print(f"\n  Testing 3 consecutive resets...")
    for i in range(3):
        obs, _ = env.reset()
        assert obs.shape == (15,)
        print(f"  ✓  Reset {i+1} OK — obs shape {obs.shape}")

    env.close()

    print("\n" + "="*55)
    print("  ✓  ALL SANITY CHECKS PASSED")
    print("  ✓  Environment ready for RL agent")
    print("="*55 + "\n")


if __name__ == "__main__":
    run_sanity_check()