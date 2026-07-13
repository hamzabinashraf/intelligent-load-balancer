# Intelligent API Load Balancer — Deep Reinforcement Learning

MSc Final Year Project

## Project Overview
An intelligent HTTP API load balancer that uses Deep Reinforcement Learning
(DQN and PPO) to route requests across three backend servers, outperforming
classical methods (Round-Robin, Least-Connections, Weighted Round-Robin).

## Setup
```bash
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

## Project Structure
- `servers/`     — FastAPI mock backend servers (ports 8001–8003)
- `traffic/`     — Trace replayer + Locust traffic generator
- `data/`        — Real-world traffic datasets (WorldCup98, ClarkNet, NASA)
- `env/`         — Custom OpenAI Gymnasium environment
- `agent/`       — DQN and PPO training scripts + classical baselines
- `models/`      — Saved trained agents
- `evaluation/`  — Evaluation runner + results
- `dashboard/`   — Streamlit real-time dashboard
- `config.py`    — All project-wide settings

## Run order
1. Start servers: `uvicorn servers.server1:app --port 8001`
2. Start traffic: `python traffic/trace_replayer.py`
3. Train agent:   `python agent/train_dqn.py`
4. Evaluate:      `python evaluation/run_eval.py`
5. Dashboard:     `streamlit run dashboard/app.py`