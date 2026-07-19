# agent/train_dqn.py

# Trains a DQN agent on the load balancing env.
#
# DQN = Deep Q-Network
# Learns by trial and error with a memory
# of past decisions (experience replay).
#
# Run: python agent/train_dqn.py

import sys
import os
sys.path.insert(0, os.getcwd())

import importlib.util
import numpy as np
import matplotlib.pyplot as plt
import time
import json
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
import config

# Load environment
spec = importlib.util.spec_from_file_location(
    "load_balancer_env",
    os.path.join(os.getcwd(), "env", "load_balancer_env.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
LoadBalancerEnv = mod.LoadBalancerEnv

#  Custom callback — logs reward every N steps

class TrainingCallback(BaseCallback):
    """
    Logs training progress and saves reward history.
    Called by Stable-Baselines3 after every step.
    """

    def __init__(self, log_interval=500, verbose=1):
        super().__init__(verbose)
        self.log_interval   = log_interval
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_rewards = []
        self.best_mean_reward = -np.inf
        self.start_time      = None

    def _on_training_start(self):
        self.start_time = time.time()
        print(f"\n  {'─'*52}")
        print(f"  DQN Training Started")
        print(f"  Total timesteps : {self.model.num_timesteps}")
        print(f"  Log interval    : every {self.log_interval} steps")
        print(f"  {'─'*52}\n")

    def _on_step(self) -> bool:
        # Collect reward from this step
        reward = self.locals.get("rewards", [0])[0]
        self.current_rewards.append(reward)

        # Log every N steps
        if self.num_timesteps % self.log_interval == 0:
            if self.current_rewards:
                mean_r = np.mean(self.current_rewards[-100:])
                elapsed = time.time() - self.start_time
                steps_per_sec = self.num_timesteps / elapsed

                print(f"  Step {self.num_timesteps:>7,}  |  "
                      f"mean_reward={mean_r:>8.4f}  |  "
                      f"steps/sec={steps_per_sec:>6.0f}  |  "
                      f"elapsed={elapsed:>5.0f}s")

                # Track best reward
                if mean_r > self.best_mean_reward:
                    self.best_mean_reward = mean_r
                    self.model.save(config.DQN_MODEL_PATH + "_best")

        return True  # return False to stop training early

    def _on_training_end(self):
        elapsed = time.time() - self.start_time
        print(f"\n  {'─'*52}")
        print(f"  DQN Training Complete")
        print(f"  Total time      : {elapsed:.0f}s")
        print(f"  Best mean reward: {self.best_mean_reward:.4f}")
        print(f"  {'─'*52}\n")


#  Training function

def train_dqn():
    print("\n" + "="*55)
    print("  PHASE 5 — DQN AGENT TRAINING")
    print("="*55)

    # Create environment
    print("\n  Creating environment...")
    env = LoadBalancerEnv(max_steps=500)

    # Create DQN model
    print("  Building DQN model...")
    model = DQN(
        policy              = "MlpPolicy",
        env                 = env,

        # Learning settings
        learning_rate       = config.LEARNING_RATE,
        batch_size          = config.BATCH_SIZE,

        # Experience replay buffer
        buffer_size         = 50_000,
        learning_starts     = 500,    # explore before learning

        # Target network update
        target_update_interval = 200,

        # Exploration — starts random, becomes smart
        exploration_fraction   = 0.3,   # explore for 30% of training
        exploration_initial_eps= 1.0,   # start 100% random
        exploration_final_eps  = 0.05,  # end 5% random

        # Neural network
        policy_kwargs = dict(
            net_arch=[128, 128]         # 2 hidden layers, 128 neurons each
        ),

        verbose = 0,
        device  = config.DEVICE,
    )

    print(f"  Policy    : {model.policy}")
    print(f"  Device    : {model.device}")
    print(f"  Timesteps : {config.TOTAL_TIMESTEPS:,}")

    # Train
    callback = TrainingCallback(log_interval=500)

    model.learn(
        total_timesteps = config.TOTAL_TIMESTEPS,
        callback        = callback,
        progress_bar    = False,
    )

    # Save final model
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save(config.DQN_MODEL_PATH)
    print(f"  ✓  Model saved → {config.DQN_MODEL_PATH}.zip")

    # Save reward history
    reward_log = {
        "algorithm"    : "DQN",
        "timesteps"    : config.TOTAL_TIMESTEPS,
        "rewards"      : callback.current_rewards,
        "best_reward"  : callback.best_mean_reward,
    }
    log_path = os.path.join(config.MODEL_DIR, "dqn_training_log.json")
    with open(log_path, "w") as f:
        json.dump(reward_log, f)
    print(f"  ✓  Training log saved → {log_path}")

    # Plot reward curve
    plot_rewards(callback.current_rewards, "DQN")

    # Quick evaluation
    evaluate_agent(model, env, "DQN")

    env.close()
    return model, callback.current_rewards


def plot_rewards(rewards, label):
    """Plots the reward curve and saves it."""
    if len(rewards) < 10:
        return

    # Smooth with rolling average
    window = min(200, len(rewards) // 10)
    smoothed = []
    for i in range(len(rewards)):
        start = max(0, i - window)
        smoothed.append(np.mean(rewards[start:i+1]))

    plt.figure(figsize=(12, 5))
    plt.plot(rewards,  alpha=0.2, color="steelblue", label="Raw reward")
    plt.plot(smoothed, alpha=0.9, color="steelblue",
             linewidth=2, label=f"Smoothed (window={window})")
    plt.axhline(y=np.mean(rewards[-1000:]),
                color="red", linestyle="--",
                label=f"Final mean: {np.mean(rewards[-1000:]):.4f}")
    plt.xlabel("Training steps")
    plt.ylabel("Reward")
    plt.title(f"{label} Training Reward Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(config.MODEL_DIR, f"{label.lower()}_reward_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓  Reward curve saved → {path}")


def evaluate_agent(model, env, label, n_episodes=3):
    """Quick evaluation of trained agent."""
    print(f"\n  Quick evaluation ({n_episodes} episodes)...")

    all_rewards   = []
    all_latencies = []
    action_counts = {0: 0, 1: 0, 2: 0}

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_rewards = []

        for _ in range(100):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(int(action))
            ep_rewards.append(reward)

            # info may be wrapped by Monitor
            if isinstance(info, dict) and "latency_ms" in info:
                all_latencies.append(info["latency_ms"])
                action_counts[int(action)] += 1

            all_rewards.append(reward)
            if term or trunc:
                break

    total = sum(action_counts.values()) or 1
    print(f"\n  {'─'*48}")
    print(f"  {label} Evaluation Results")
    print(f"  {'─'*48}")
    print(f"  Avg reward    : {np.mean(all_rewards):.4f}")
    if all_latencies:
        lats = sorted(all_latencies)
        p50 = lats[int(len(lats)*0.50)]
        p99 = lats[int(len(lats)*0.99)]
        print(f"  Avg latency   : {np.mean(all_latencies):.1f} ms")
        print(f"  P50 latency   : {p50:.1f} ms")
        print(f"  P99 latency   : {p99:.1f} ms")
    print(f"  Server routing:")
    for a, port in enumerate([8001, 8002, 8003]):
        pct = 100 * action_counts[a] / total
        bar = "█" * int(pct / 5)
        print(f"    Server {a+1} (port {port}): "
              f"{bar:<20} {pct:.1f}%")
    print(f"  {'─'*48}")
    print(f"  ← Agent should prefer Server 1 (fastest)")


if __name__ == "__main__":
    train_dqn()