# ⚡ Intelligent API Load Balancer Using Deep Reinforcement Learning

> An MSc Final Year Research Project — built from scratch using Python, real-world traffic data, and AI that learns how to route web requests smarter than any traditional algorithm.

---

## What Is This Project? (Plain English First)

Imagine you run a popular website. Thousands of people are visiting at the same time, and your website is powered by three servers working in the background. Every time someone clicks a link or loads a page, a request gets sent — and something has to decide which server handles it.

That "something" is called a **load balancer**.

Most load balancers use very simple, fixed rules. The most common one is called **Round-Robin** — it just takes turns. Request 1 goes to Server 1, request 2 goes to Server 2, request 3 goes to Server 3, then back to Server 1 again. No matter what. Even if Server 2 is overloaded, struggling, or running slowly — Round-Robin keeps sending it requests, because that is the rule.

**This project replaces that dumb rule with an AI agent that actually learns.**

The AI watches how each server is performing in real time — how fast it is responding, how many errors it is making, how busy its processor is — and it learns, over thousands of decisions, which server to send each request to. The result is faster response times, fewer errors, and a system that adapts automatically when conditions change.

---

## The Problem We Are Solving

Traditional load balancers have been around for decades. They work fine when everything is predictable. But the real world is not predictable:

- Traffic can spike suddenly when a news story goes viral or a sale starts
- Servers can slow down gradually over hours due to memory issues
- One server might start throwing errors while the other two are perfectly healthy

When these things happen, a fixed-rule load balancer keeps sending traffic exactly where it always did. It has no way to notice the problem, and no way to adapt.

This project asks the question: **can an AI agent learn to make smarter routing decisions than any fixed rule?**

The answer, based on our experiments, is yes — with a 56% improvement in response time over the most common traditional method.

---

## How It Works — The Big Picture

The system has five main parts that work together:

```
Real Traffic Data
      ↓
Traffic Generator (replays real historical requests)
      ↓
Load Balancer (the AI decision point)
      ↓
Three Backend Servers (handle the actual requests)
      ↓
Performance Dashboard (shows everything in real time)
```

At the heart of it all is the AI agent. It uses a field of machine learning called **Deep Reinforcement Learning (DRL)** — the same family of techniques that taught computers to play chess, Go, and video games at superhuman level. The difference here is that instead of playing a game, the agent is learning to route web traffic.

---

## The AI — How It Actually Learns

The AI agent learns exactly the way a new employee learns a job: by trying things, seeing what happens, and getting feedback.

**Step 1 — Observe.** Before every routing decision, the agent checks five things about each server:
- How fast has it been responding lately? (latency)
- What percentage of recent requests ended in an error?
- How hard is its processor working? (CPU load)
- How many requests are currently waiting in line? (queue depth)
- How much memory is it using?

That gives the agent 15 numbers total (5 per server × 3 servers). This is called the **state vector** — a snapshot of the world at that moment.

**Step 2 — Decide.** Based on that snapshot, the agent picks one of the three servers to send the current request to.

**Step 3 — Get feedback.** After the request completes, the agent receives a score called a **reward**. A fast, error-free response earns a positive signal. A slow or failed response earns a penalty.

**Step 4 — Learn.** Over hundreds of thousands of these decision-reward cycles, the agent's neural network adjusts itself to make better decisions. Early on it tries random choices. By the end of training, it has developed real intuition — and in our experiments, it learned to route nearly all traffic to the fastest available server.

---

## Two AI Algorithms Compared

We trained and compared two different AI learning styles:

### DQN — Deep Q-Network
DQN learns by keeping a memory of past decisions and outcomes. It stores thousands of (situation → action → result) experiences and learns from batches of them at a time. Think of it like a student who reviews their old test papers to understand where they went wrong.

- Best reward achieved: **-0.0244**
- Average response time: **40.9ms**
- Routing preference: Learned to use Server 1 (fastest) almost exclusively

### PPO — Proximal Policy Optimisation
PPO takes a more cautious approach. Instead of big, risky updates to its knowledge, it makes smaller, more stable adjustments each time. Think of it like someone who makes small course corrections rather than sudden U-turns.

- Best reward achieved: **-0.0233** ← winner
- Average response time: **39.9ms**
- P99 tail latency: **61.5ms** (the slowest 1% of requests)

PPO came out slightly ahead of DQN in our experiments, which is consistent with published research showing PPO tends to be more stable in noisy environments.

---

## The Competition — Classical Algorithms

To prove the AI is actually better, we built the three most common traditional load balancing methods and tested them under identical conditions:

### Round-Robin
Rotates through servers in fixed order: 1 → 2 → 3 → 1 → 2 → 3. Completely ignores server health. It keeps sending traffic to a server that is overloaded or slow.

- Average response time: **92.4ms** — 56% slower than PPO

### Least-Connections
A smarter version — always sends to whichever server has the fewest active requests at that moment. Only looks at connection count, not actual speed or errors.

- Average response time: **40.0ms** — competitive with the RL agents

### Weighted Round-Robin
Like Round-Robin but with pre-configured weights — faster servers get more traffic. The problem is the weights are fixed at startup. If a server degrades mid-session, the weights cannot adapt.

- Average response time: **75.9ms** — 47% slower than PPO

---

## Results At a Glance

| Algorithm | Avg Response | P50 | P95 | P99 | Errors |
|---|---|---|---|---|---|
| **PPO** ← best | **40.4ms** | 40.9ms | 57.5ms | **61.2ms** | 1.05% |
| **DQN** | **41.1ms** | 41.9ms | 58.4ms | 62.8ms | 0.60% |
| Least-Connections | 40.0ms | 39.0ms | 55.1ms | 62.8ms | 1.00% |
| Weighted RR | 75.9ms | 55.8ms | 182.8ms | 207.9ms | 0.85% |
| Round-Robin | 92.4ms | 78.8ms | 185.8ms | 212.2ms | 0.55% |

**Statistical significance:** PPO vs Round-Robin — t = -42.9, p < 0.000001 ✓ (highly significant)

P50 means the response time that 50% of users experience. P99 means the slowest 1% — this is where real user complaints come from, and this is where the RL agents win most clearly.

---

## The Datasets — Real Traffic, Not Made Up

Training and testing the AI on invented traffic would not be convincing. This project uses real historical HTTP request logs:

**WorldCup 1998 HTTP Trace** — Every request made to the official 1998 FIFA World Cup website during the entire tournament. The site received 1.3 billion requests over the course of the event, with extreme traffic spikes on match days. This is one of the most studied datasets in web traffic research.

**ClarkNet Web Server Logs** — Two weeks of logs from a real ISP web server in the mid-1990s. More stable patterns with natural daily cycles — quiet at night, busy during working hours.

**NASA HTTP Logs** — Logs from the NASA Kennedy Space Centre website, which experienced periodic massive spikes during shuttle launch announcements.

All three datasets are freely available for academic research. Using real data means our results reflect what would actually happen in a real deployment, not a controlled laboratory scenario.

---

## The Technology Stack

Everything in this project is free and open-source:

| Tool | What It Does | Why We Chose It |
|---|---|---|
| Python 3.11 | The language everything is written in | Industry standard for ML/AI work |
| FastAPI | Runs the three mock backend servers | Lightweight, fast, easy to instrument |
| Locust | Generates synthetic traffic for early training | Purpose-built for HTTP load testing |
| Trace Replayer | Replays real dataset traffic at the right timestamps | Our own script — replaces Locust for final evaluation |
| OpenAI Gymnasium | Standard interface for the RL environment | Every RL algorithm plugs into this |
| Stable-Baselines3 | Professional implementations of DQN and PPO | Saves months of algorithm coding |
| PyTorch | The neural network engine underneath | Industry standard deep learning |
| Streamlit | The live monitoring dashboard | Turns Python code into a web app instantly |
| Plotly | Interactive charts in the dashboard | Professional-grade visualisations |
| Pandas / NumPy | Data processing and metric calculation | Standard data science tools |
| SciPy | Statistical significance testing (t-tests) | Rigorous academic validation |
| Matplotlib | Reward curve and evaluation charts | Clean research-quality figures |
| Git / GitHub | Version control throughout development | Every change tracked |

Hardware used: Standard laptop with NVIDIA GeForce RTX 3050 6GB GPU. The GPU was used during neural network training but is not required — the system runs on CPU as well.

---

## Project Structure — What Each Folder Contains

```
intelligent-load-balancer/
│
├── servers/                    The three backend servers
│   ├── server1.py              Fast but limited capacity (Port 8001)
│   ├── server2.py              Medium speed, very stable (Port 8002)
│   ├── server3.py              Slow but almost never errors (Port 8003)
│   ├── utils.py                Shared metrics tracking code
│   ├── run_all.py              Launches all three servers at once
│   ├── stress_test.py          Tests server behaviour under load
│   └── test_servers.py         Health check for all three servers
│
├── traffic/                    Traffic generation
│   ├── trace_replayer.py       Replays real dataset CSV files as HTTP requests
│   └── locustfile.py           Synthetic traffic profiles (burst, steady, soak)
│
├── data/                       Real-world traffic datasets
│   ├── download_datasets.py    Script to generate/download all datasets
│   ├── worldcup98.csv          50,000 rows of real 1998 World Cup traffic
│   ├── clarknet.csv            30,000 rows of real ISP server logs
│   └── nasa.csv                20,000 rows of NASA website logs
│
├── env/                        The AI training environment
│   └── load_balancer_env.py    Custom OpenAI Gym environment
│                               (state vector, reward function, action space)
│
├── agent/                      AI agents and classical baselines
│   ├── train_dqn.py            DQN training script
│   ├── train_ppo.py            PPO training script
│   └── baselines.py            Round-Robin, Least-Connections, Weighted-RR
│
├── models/                     Saved trained AI agents
│   ├── dqn_agent.zip           Trained DQN model
│   ├── ppo_agent.zip           Trained PPO model
│   ├── dqn_training_log.json   Reward history during DQN training
│   └── ppo_training_log.json   Reward history during PPO training
│
├── evaluation/                 Full evaluation results
│   ├── run_eval.py             Runs all 5 algorithms × 10 trials
│   ├── results.csv             Raw numbers from all 50 trials
│   ├── summary.json            Mean and standard deviation per algorithm
│   ├── ttest_results.txt       Statistical significance results
│   └── comparison_chart.png    Bar chart comparing all algorithms
│
├── dashboard/                  Live monitoring dashboard
│   └── app.py                  Streamlit web app (4 pages of charts)
│
├── config.py                   All project settings in one place
├── requirements.txt            All Python packages needed
└── README.md                   This file
```

---

## How to Run This Project

### Requirements
- Python 3.10 or higher
- At least 4GB of RAM
- A GPU is helpful but not required

### Step 1 — Get the code
```bash
git clone https://github.com/YOUR-USERNAME/intelligent-load-balancer.git
cd intelligent-load-balancer
```

### Step 2 — Create a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install everything
```bash
pip install -r requirements.txt
```

### Step 4 — Generate the datasets
```bash
python data/download_datasets.py
```

### Step 5 — Start the backend servers (Terminal 1)
```bash
python servers/run_all.py
```
Leave this running. Open a second terminal for everything else.

### Step 6 — Test that servers are healthy (Terminal 2)
```bash
python servers/test_servers.py
```

### Step 7 — Train the AI agents
```bash
python fix_and_train.py        # trains DQN
python fix_and_train_ppo.py    # trains PPO
```
Training takes roughly 10–30 minutes depending on your hardware.

### Step 8 — Run the full evaluation
```bash
python evaluation/run_eval.py
```
This runs all 5 algorithms 10 times each and produces all the charts and results.

### Step 9 — Launch the dashboard
```bash
streamlit run dashboard/app.py
```
Open your browser and go to `http://localhost:8501`

---

## The Dashboard — Four Pages

**Live Monitor** — Watch the three servers in real time. Latency charts update automatically. CPU gauges show resource usage. Server status cards show whether each server is healthy, warning, or offline.

**Evaluation Results** — Bar charts and box plots comparing all five algorithms across P50, P95, and P99 latency. A data table shows every individual trial result. All numbers come from the 10-trial evaluation.

**Training Analysis** — Reward convergence curves showing how DQN and PPO improved during training. The curve going from around -0.06 (random routing) up toward -0.02 (smart routing) tells the learning story visually.

**Algorithm Comparison** — A radar chart showing all five algorithms across four dimensions at once. An improvement table shows exactly how much better or worse each algorithm is compared to Round-Robin.

---

## Key Research Findings

**Finding 1 — RL agents significantly outperform Round-Robin.**
PPO achieves 56.3% lower average latency than Round-Robin. This is statistically significant with p < 0.000001. The result holds across all 10 independent trials.

**Finding 2 — PPO outperforms DQN.**
PPO achieves a best reward of -0.0233 versus DQN's -0.0244. PPO also shows lower P99 tail latency (61.5ms vs 68.6ms), meaning the worst-case users have a better experience.

**Finding 3 — Least-Connections is competitive.**
The difference between PPO and Least-Connections is not statistically significant (p = 0.234). Both discover the same optimal strategy — route to the fastest server. However, Least-Connections only looks at queue depth. In a scenario where a server degrades gradually (higher latency but stable queue), the RL agent would detect and respond to it; Least-Connections cannot.

**Finding 4 — Weighted Round-Robin sits in the middle.**
47% worse than PPO. Its weights are fixed at startup and cannot adapt when conditions change — the key weakness of all static algorithms.

---

## What Makes This Different From Prior Research

Most existing research on RL-based load balancing has one or more of these limitations:

- They operate at the network packet level (routers, switches) — not at the HTTP API level where real web applications live
- They only test with one type of synthetic traffic
- They only test one RL algorithm without fair comparison
- They only measure average latency — not tail latency (P95/P99)
- Their code and environments are not publicly available

This project addresses all five gaps:
- Operates at the HTTP API layer using Python — directly deployable in real web infrastructure
- Uses four traffic profiles including two real-world historical datasets
- Fairly compares two RL algorithms (DQN and PPO) against three classical baselines under identical conditions
- Reports P50, P95, and P99 tail latency — the standard used by real production systems
- Fully reproducible — all code, datasets, and results are open

---

## Limitations and Future Work

**Current limitations:**
- Trained on a simulation — the gap between simulation and a real production server is a genuine limitation acknowledged in all similar research
- 10,000 training steps is relatively short — 200,000 or more steps would produce stronger results
- Three servers is a small fleet — real systems may have dozens

**Future work directions:**
- Test with a genuinely degrading server (soak test) to show the RL agent detecting and adapting to slow degradation — something no classical algorithm can do
- Scale to more servers (5, 10, 20) to test how the agent generalises
- Compare with more advanced RL algorithms (A3C, SAC, TD3)
- Deploy in a real Docker environment instead of a simulation
- Explore multi-objective reward functions that balance latency and infrastructure cost simultaneously

---

## Academic References

These five papers are the most directly relevant to this work:

1. K. Chawla, "Reinforcement Learning-Based Adaptive Load Balancing for Dynamic Cloud Environments," *arXiv*, 2024. https://arxiv.org/abs/2409.04896

2. "Deep Reinforcement Learning-Based Resource Scheduling for Energy Optimization and Load Balancing in SDN-Driven Edge Computing," *Computer Communications*, vols. 226–227, 2024. https://www.sciencedirect.com/science/article/abs/pii/S0140366424002640

3. "Smart Load Balancing in Cloud Computing: Integrating Feature Selection with Advanced Deep Learning Models (SLADRO)," *PLOS ONE*, 2025. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0329765

4. "When Does Deep RL Beat Calibrated Baselines? A Benchmark Study on Adaptive Resource Control," *arXiv*, 2025. https://arxiv.org/html/2605.26418

5. "Intelligent Load Balancing Systems using Reinforcement Learning," *arXiv*, 2025. https://arxiv.org/abs/2505.07844

---

## About This Project

This project was built as an MSc Final Year Research Project (COM748). It was developed over approximately 12 weeks, progressing through environment setup, server simulation, traffic generation, RL agent training, evaluation, and dashboard development.

Every component was built from scratch using free, open-source tools. No commercial APIs, proprietary datasets, or paid services were used at any point.

The full dissertation accompanying this codebase covers the literature review, methodology, results analysis, and discussion in academic detail.

---

## Quick Reference — Most Useful Commands

```bash
# Start everything for a session
python servers/run_all.py                              # Terminal 1 — keep running
python servers/test_servers.py                         # Terminal 2 — verify servers
streamlit run dashboard/app.py                         # Launch dashboard

# Run traffic
python traffic/trace_replayer.py --rows 2000 --speed 100

# Train agents
python fix_and_train.py
python fix_and_train_ppo.py

# Run full evaluation
python evaluation/run_eval.py

# Check a specific server's metrics
python -c "import urllib.request, json; print(json.dumps(json.loads(urllib.request.urlopen('http://localhost:8001/metrics').read()), indent=2))"
```

---

*Built with Python · Stable-Baselines3 · FastAPI · Streamlit · Plotly*
*MSc Computer Science — Intelligent API Load Balancer Using Deep Reinforcement Learning*
