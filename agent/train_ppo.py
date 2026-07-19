# agent/train_ppo.py
# ─────────────────────────────────────────────
# Trains a PPO agent on the load balancing env.
#
# PPO = Proximal Policy Optimisation
# More stable than DQN — better for noisy
# reward environments like load balancing.
#
# Run: python agent/train_ppo.py
# ─────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.getcwd())

import importlib.util
import numpy as np
import matplotlib.pyplot as plt
import time
import json
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
import config

# ── Load environment ──────────────────────────
spec = importlib.util.spec_from_file_location(
    "load_balancer_env",
    os.path.join(os.getcwd(), "env", "load_balancer_env.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
LoadBalancerEnv = mod.LoadBalancerEnv


# ══════════════════════════════════════════════
#  Custom callback
# ══════════════════════════════════════════════

class TrainingCallback(BaseCallback):

    def __init__(self, log_interval=500, verbose=1):
        super().__init__(verbose)
        self.log_interval     = log_interval
        self.current_rewards  = []
        self.best_mean_reward = -np.inf
        self.start_time       = None

    def _on_training_start(self):
        self.start_time = time.time()
        print(f"\n  {'─'*52}")
        print(f"  PPO Training Started")
        print(f"  Total timesteps : {config.TOTAL_TIMESTEPS:,}")
        print(f"  Log interval    : every {self.log_interval} steps")
        print(f"  {'─'*52}\n")

    def _on_step(self) -> bool:
        reward = self.locals.get("rewards", [0])[0]
        self.current_rewards.append(reward)

        if self.num_timesteps % self.log_interval == 0:
            mean_r = np.mean(self.current_rewards[-100:])
            elapsed = time.time() - self.start_time
            steps_per_sec = self.num_timesteps / max(elapsed, 1)

            print(f"  Step {self.num_timesteps:>7,}  |  "
                  f"mean_reward={mean_r:>8.4f}  |  "
                  f"steps/sec={steps_per_sec:>6.0f}  |  "
                  f"elapsed={elapsed:>5.0f}s")

            if mean_r > self.best_mean_reward:
                self.best_mean_reward = mean_r
                self.model.save(config.PPO_MODEL_PATH + "_best")

        return True

    def _on_training_end(self):
        elapsed = time.time() - self.start_time
        print(f"\n  {'─'*52}")
        print(f"  PPO Training Complete")
        print(f"  Total time      : {elapsed:.0f}s")
        print(f"  Best mean reward: {self.best_mean_reward:.4f}")
        print(f"  {'─'*52}\n")


# ══════════════════════════════════════════════
#  Training function
# ══════════════════════════════════════════════

def train_ppo():
    print("\n" + "="*55)
    print("  PHASE 5 — PPO AGENT TRAINING")
    print("="*55)

    # ── Create environment ────────────────────
    print("\n  Creating environment...")
    env = LoadBalancerEnv(max_steps=500)
    env = Monitor(env, filename=None)

    # ── Create PPO model ──────────────────────
    print("  Building PPO model...")
    model = PPO(
        policy      = "MlpPolicy",
        env         = env,

        # Learning settings
        learning_rate = config.LEARNING_RATE,
        batch_size    = config.BATCH_SIZE,

        # PPO specific — how many steps to collect
        # before each update
        n_steps     = 1024,
        n_epochs    = 10,

        # Clipping — how much the policy can change
        # per update (key PPO feature)
        clip_range  = 0.2,

        # Entropy bonus — encourages exploration
        ent_coef    = 0.01,

        # Neural network
        policy_kwargs = dict(
            net_arch=[128, 128]
        ),

        verbose = 0,
        device  = config.DEVICE,
    )

    print(f"  Policy    : {model.policy}")
    print(f"  Device    : {model.device}")
    print(f"  Timesteps : {config.TOTAL_TIMESTEPS:,}")

    # ── Train ─────────────────────────────────
    callback = TrainingCallback(log_interval=500)

    model.learn(
        total_timesteps = config.TOTAL_TIMESTEPS,
        callback        = callback,
        progress_bar    = False,
    )

    # ── Save final model ───────────────────────
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save(config.PPO_MODEL_PATH)
    print(f"  ✓  Model saved → {config.PPO_MODEL_PATH}.zip")

    # ── Save reward history ────────────────────
    reward_log = {
        "algorithm"   : "PPO",
        "timesteps"   : config.TOTAL_TIMESTEPS,
        "rewards"     : callback.current_rewards,
        "best_reward" : callback.best_mean_reward,
    }
    log_path = os.path.join(config.MODEL_DIR, "ppo_training_log.json")
    with open(log_path, "w") as f:
        json.dump(reward_log, f)
    print(f"  ✓  Training log saved → {log_path}")

    # ── Plot reward curve ──────────────────────
    from agent.train_dqn import plot_rewards, evaluate_agent
    plot_rewards(callback.current_rewards, "PPO")
    evaluate_agent(model, env, "PPO")

    env.close()
    return model, callback.current_rewards


if __name__ == "__main__":
    train_ppo()