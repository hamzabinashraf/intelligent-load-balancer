#  config.py  —  project-wide settings
#  Change values here to control the whole project
# ── Device settings ───────────────────────────
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Server settings
NUM_SERVERS = 3
SERVER_PORTS = [8001, 8002, 8003]
SERVER_BASE_URL = "http://localhost"

# Traffic mode
# "dataset" = replay real-world CSV trace
# "locust"  = synthetic Locust profiles
TRAFFIC_MODE = "dataset"

DATASET_PATH = "data/worldcup98.csv"
REPLAY_SPEED = 50.0          # 50x faster than real time
MAX_REPLAY_ROWS = 10000      # use first 10k rows for training

# RL environment settings
STATE_DIM = 5               # per server: latency, error, cpu, queue, mem
MAX_QUEUE_DEPTH = 100       # threshold for overload penalty
LATENCY_NORM = 1000.0       # normalise latency to 0-1 (ms)

# Reward function weights
ALPHA = 0.6                 # latency penalty weight
BETA  = 0.3                 # error rate penalty weight
GAMMA = 0.1                 # overload penalty weight

# Training settings
TOTAL_TIMESTEPS = 10_000
LEARNING_RATE   = 3e-4
BATCH_SIZE      = 64
N_EVAL_RUNS     = 10        # independent evaluation trials

# Paths
MODEL_DIR      = "models/"
DQN_MODEL_PATH = "models/dqn_agent"
PPO_MODEL_PATH = "models/ppo_agent"
RESULTS_PATH   = "evaluation/results.csv"