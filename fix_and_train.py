# fix_and_train.py
# Fixes the SB3 TypeError and trains DQN on GPU
import sys, os, importlib.util
sys.path.insert(0, os.getcwd())

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time, json
import config

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

# ── Load environment ──────────────────────────
spec = importlib.util.spec_from_file_location(
    "load_balancer_env",
    os.path.join(os.getcwd(), "env", "load_balancer_env.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
LoadBalancerEnv = mod.LoadBalancerEnv


class TrainingCallback(BaseCallback):
    def __init__(self, log_interval=200):
        super().__init__(verbose=0)
        self.log_interval     = log_interval
        self.current_rewards  = []
        self.best_mean_reward = -np.inf
        self.start_time       = None

    def _on_training_start(self):
        self.start_time = time.time()
        import torch
        print(f"\n  Device          : {config.DEVICE.upper()}")
        if config.DEVICE == "cuda":
            import torch
            print(f"  GPU             : {torch.cuda.get_device_name(0)}")
            print(f"  VRAM available  : "
                  f"{torch.cuda.get_device_properties(0).total_memory // 1024**2} MB")
        print(f"  Total timesteps : {config.TOTAL_TIMESTEPS:,}")
        print(f"  {'─'*50}\n")

    def _on_step(self) -> bool:
        # Safely get reward
        rewards = self.locals.get("rewards", None)
        if rewards is not None:
            try:
                r = float(rewards[0]) if hasattr(rewards, '__len__') else float(rewards)
                self.current_rewards.append(r)
            except Exception:
                pass

        if self.num_timesteps % self.log_interval == 0 and self.current_rewards:
            mean_r    = np.mean(self.current_rewards[-100:])
            elapsed   = time.time() - self.start_time
            steps_sec = self.num_timesteps / max(elapsed, 1)
            eta       = (config.TOTAL_TIMESTEPS - self.num_timesteps) / max(steps_sec, 1)

            print(f"  Step {self.num_timesteps:>6,}  |  "
                  f"reward={mean_r:>7.4f}  |  "
                  f"steps/s={steps_sec:>5.0f}  |  "
                  f"ETA={eta:>5.0f}s")

            if mean_r > self.best_mean_reward:
                self.best_mean_reward = mean_r
                self.model.save(config.DQN_MODEL_PATH + "_best")
        return True

    def _on_training_end(self):
        elapsed = time.time() - self.start_time
        print(f"\n  {'─'*50}")
        print(f"  Training complete — {elapsed:.0f}s total")
        print(f"  Best reward: {self.best_mean_reward:.4f}")


def train():
    print("\n" + "="*55)
    print("  PHASE 5 — DQN TRAINING (GPU ACCELERATED)")
    print("="*55)

    # ── Environment ───────────────────────────
    env = LoadBalancerEnv(max_steps=500)

    # ── Model — key fix: verbose=0 stops SB3 ──
    # from trying to read ep_info_buffer which
    # causes the TypeError crash
    model = DQN(
        policy                 = "MlpPolicy",
        env                    = env,
        learning_rate          = config.LEARNING_RATE,
        batch_size             = config.BATCH_SIZE,
        buffer_size            = 10_000,
        learning_starts        = 200,
        target_update_interval = 200,
        exploration_fraction   = 0.4,
        exploration_initial_eps= 1.0,
        exploration_final_eps  = 0.05,
        optimize_memory_usage  = False,
        policy_kwargs          = dict(net_arch=[64, 64]),
        verbose                = 0,
        device                 = config.DEVICE,
    )

    # ── Train ─────────────────────────────────
    cb = TrainingCallback(log_interval=200)
    model.learn(
        total_timesteps      = config.TOTAL_TIMESTEPS,
        callback             = cb,
        log_interval         = 10000,   # suppress SB3 internal logging
        progress_bar         = False,
        reset_num_timesteps  = True,
    )

    # ── Save ──────────────────────────────────
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save(config.DQN_MODEL_PATH)
    print(f"\n  ✓  Model saved → {config.DQN_MODEL_PATH}.zip")

    # ── Save log ──────────────────────────────
    log = {
        "algorithm"   : "DQN",
        "timesteps"   : config.TOTAL_TIMESTEPS,
        "device"      : config.DEVICE,
        "rewards"     : cb.current_rewards,
        "best_reward" : cb.best_mean_reward,
    }
    log_path = os.path.join(config.MODEL_DIR, "dqn_training_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f)
    print(f"  ✓  Log saved    → {log_path}")

    # ── Plot ──────────────────────────────────
    if len(cb.current_rewards) > 10:
        window   = min(200, len(cb.current_rewards) // 5)
        smoothed = []
        for i in range(len(cb.current_rewards)):
            s = max(0, i - window)
            smoothed.append(np.mean(cb.current_rewards[s:i+1]))

        plt.figure(figsize=(12, 5))
        plt.plot(cb.current_rewards, alpha=0.2,
                 color="steelblue", label="Raw")
        plt.plot(smoothed, color="steelblue",
                 linewidth=2, label=f"Smoothed (w={window})")
        plt.axhline(y=np.mean(cb.current_rewards[-500:]),
                    color="red", linestyle="--",
                    label=f"Final mean: {np.mean(cb.current_rewards[-500:]):.4f}")
        plt.xlabel("Steps")
        plt.ylabel("Reward")
        plt.title("DQN Training Reward Curve")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        curve_path = os.path.join(config.MODEL_DIR, "dqn_reward_curve.png")
        plt.savefig(curve_path, dpi=150)
        plt.close()
        print(f"  ✓  Curve saved  → {curve_path}")

    # ── Quick evaluation ───────────────────────
    print(f"\n  Evaluating trained agent...")
    print(f"  {'─'*50}")
    action_counts = {0: 0, 1: 0, 2: 0}
    all_rewards   = []
    all_latencies = []

    obs, _ = env.reset()
    for _ in range(200):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(int(action))
        all_rewards.append(reward)
        if "latency_ms" in info:
            all_latencies.append(info["latency_ms"])
        action_counts[int(action)] += 1
        if term or trunc:
            obs, _ = env.reset()

    total = sum(action_counts.values()) or 1
    print(f"  Avg reward  : {np.mean(all_rewards):.4f}")
    if all_latencies:
        lats = sorted(all_latencies)
        print(f"  Avg latency : {np.mean(all_latencies):.1f} ms")
        print(f"  P50 latency : {lats[len(lats)//2]:.1f} ms")
        print(f"  P99 latency : {lats[int(len(lats)*0.99)]:.1f} ms")
    print(f"  Server routing:")
    for a, port in enumerate([8001, 8002, 8003]):
        pct = 100 * action_counts[a] / total
        bar = "█" * int(pct / 4)
        print(f"    S{a+1} port {port}: {bar:<25} {pct:.1f}%")
    print(f"  {'─'*50}")
    print(f"\n  ✓  DQN training complete")
    print(f"  Next: python fix_and_train_ppo.py")

    env.close()


if __name__ == "__main__":
    train()