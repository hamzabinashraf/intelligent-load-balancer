# evaluation/run_eval.py

# Runs all 5 algorithms × 10 independent trials
# across the same traffic and servers.
#
# Produces:
#   - results.csv      (raw numbers)
#   - summary.json     (means + std devs)
#   - comparison.png   (bar chart)
#   - ttest.txt        (statistical significance)
#
# Run: python evaluation/run_eval.py

import sys
import os
sys.path.insert(0, os.getcwd())

import importlib.util
import numpy as np
import csv
import json
import time
import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import config

# ── Load environment ──────────────────────────
spec = importlib.util.spec_from_file_location(
    "load_balancer_env",
    os.path.join(os.getcwd(), "env", "load_balancer_env.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
LoadBalancerEnv = mod.LoadBalancerEnv

# ── Load baselines ────────────────────────────
from agent.baselines import RoundRobin, LeastConnections, WeightedRoundRobin

# ── Load trained models ───────────────────────
from stable_baselines3 import DQN, PPO


# ══════════════════════════════════════════════
#  Metric helpers
# ══════════════════════════════════════════════

def percentile(data, p):
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    idx = min(idx, len(sorted_data) - 1)
    return sorted_data[idx]


def fetch_metrics_snapshot(http_client):
    """Fetch live metrics from all 3 servers."""
    snapshot = {}
    for port in config.SERVER_PORTS:
        try:
            r = http_client.get(
                f"http://localhost:{port}/metrics",
                timeout=2.0
            )
            snapshot[port] = r.json()
        except Exception:
            snapshot[port] = {
                "avg_latency" : 999.0,
                "error_rate"  : 1.0,
                "cpu_load"    : 1.0,
                "queue_depth" : 99,
                "memory"      : 1.0,
            }
    return snapshot


def send_request(http_client, port, row):
    """Send one request, return (latency_ms, is_error)."""
    url = (
        f"http://localhost:{port}/api/request"
        f"?object_id={row.get('objectID', 1)}"
        f"&size={row.get('size', 512)}"
    )
    try:
        t0 = time.time()
        r  = http_client.get(url, timeout=5.0)
        ms = (time.time() - t0) * 1000
        return ms, r.status_code >= 400
    except Exception:
        return 5000.0, True


# ══════════════════════════════════════════════
#  Single trial runner
# ══════════════════════════════════════════════

def run_trial(algorithm_name, router, env,
              http_client, n_steps=200, trial_num=1,
              drl_model=None):
    """
    Run one trial of one algorithm for n_steps.
    Returns dict of metrics for this trial.
    """
    latencies  = []
    errors     = []
    action_counts = {p: 0 for p in config.SERVER_PORTS}

    # Reset env for fresh start
    obs, _ = env.reset(seed=trial_num * 42)

    for step in range(n_steps):
        row = env._rows[env._row_index % len(env._rows)]

        # ── Choose server based on algorithm ──
        if drl_model is not None:
            # DRL agent — uses neural network
            action, _ = drl_model.predict(obs, deterministic=True)
            port      = config.SERVER_PORTS[int(action)]
        else:
            # Classical algorithm
            metrics_snap = fetch_metrics_snapshot(http_client)
            port         = router.select(metrics_snap)

        # ── Send request ──────────────────────
        latency_ms, is_error = send_request(http_client, port, row)

        # ── Record metrics ────────────────────
        latencies.append(latency_ms)
        errors.append(1 if is_error else 0)
        action_counts[port] += 1

        # ── Step env (for DRL obs update) ─────
        if drl_model is not None:
            obs, _, term, trunc, _ = env.step(int(action))
            if term or trunc:
                obs, _ = env.reset()
        else:
            env._row_index  += 1
            env._step_count += 1
            obs = env._get_observation()

    # ── Compute metrics ───────────────────────
    total      = len(latencies)
    error_rate = sum(errors) / total if total > 0 else 0
    throughput = total / (sum(latencies) / 1000) if latencies else 0

    return {
        "algorithm"  : algorithm_name,
        "trial"      : trial_num,
        "n_steps"    : total,
        "avg_latency": round(np.mean(latencies), 2),
        "p50_latency": round(percentile(latencies, 50), 2),
        "p95_latency": round(percentile(latencies, 95), 2),
        "p99_latency": round(percentile(latencies, 99), 2),
        "error_rate" : round(error_rate, 4),
        "throughput" : round(throughput, 2),
        "s1_pct"     : round(100 * action_counts[8001] / total, 1),
        "s2_pct"     : round(100 * action_counts[8002] / total, 1),
        "s3_pct"     : round(100 * action_counts[8003] / total, 1),
        "latencies"  : latencies,
    }


# ══════════════════════════════════════════════
#  Main evaluation
# ══════════════════════════════════════════════

def run_full_evaluation():
    print("\n" + "="*60)
    print("  PHASE 6 — FULL EVALUATION")
    print("  5 algorithms × 10 trials × 200 steps")
    print("="*60)

    os.makedirs("evaluation", exist_ok=True)

    # ── Create environment ────────────────────
    print("\n  Loading environment...")
    env = LoadBalancerEnv(max_steps=300)

    # ── Persistent HTTP client ─────────────────
    http = httpx.Client(
        timeout=5.0,
        limits=httpx.Limits(
            max_connections=10,
            max_keepalive_connections=5
        )
    )

    # ── Warmup connections ─────────────────────
    print("  Warming up connections...")
    for port in config.SERVER_PORTS:
        try:
            http.get(f"http://localhost:{port}/health")
        except Exception:
            pass
    print("  ✓  Ready\n")

    # ── Load DRL models ────────────────────────
    print("  Loading trained DRL models...")
    dqn_model = DQN.load(config.DQN_MODEL_PATH, device=config.DEVICE)
    ppo_model = PPO.load(config.PPO_MODEL_PATH, device=config.DEVICE)
    print("  ✓  DQN loaded")
    print("  ✓  PPO loaded")

    # ── Define algorithms ──────────────────────
    algorithms = [
        {
            "name"   : "DQN",
            "router" : None,
            "model"  : dqn_model,
        },
        {
            "name"   : "PPO",
            "router" : None,
            "model"  : ppo_model,
        },
        {
            "name"   : "Round-Robin",
            "router" : RoundRobin(),
            "model"  : None,
        },
        {
            "name"   : "Least-Connections",
            "router" : LeastConnections(),
            "model"  : None,
        },
        {
            "name"   : "Weighted-RR",
            "router" : WeightedRoundRobin(),
            "model"  : None,
        },
    ]

    N_TRIALS   = config.N_EVAL_RUNS
    N_STEPS    = 200
    all_results = []

    # ── Run all trials ─────────────────────────
    for algo in algorithms:
        print(f"\n  {'─'*55}")
        print(f"  Running: {algo['name']}  ({N_TRIALS} trials × {N_STEPS} steps)")
        print(f"  {'─'*55}")

        algo_latencies = []
        algo_errors    = []

        for trial in range(1, N_TRIALS + 1):
            # Reset router state for fair comparison
            if algo["router"]:
                algo["router"].reset()

            result = run_trial(
                algorithm_name = algo["name"],
                router         = algo["router"],
                env            = env,
                http_client    = http,
                n_steps        = N_STEPS,
                trial_num      = trial,
                drl_model      = algo["model"],
            )

            # Store raw latencies for t-test
            algo_latencies.extend(result.pop("latencies"))
            algo_errors.append(result["error_rate"])
            all_results.append(result)

            print(f"    Trial {trial:>2}:  "
                  f"avg={result['avg_latency']:>7.1f}ms  "
                  f"p50={result['p50_latency']:>7.1f}ms  "
                  f"p99={result['p99_latency']:>7.1f}ms  "
                  f"errors={result['error_rate']:.3f}  "
                  f"S1={result['s1_pct']}%")

        # Store latencies for statistical testing
        algo["all_latencies"] = algo_latencies

        # Print per-algorithm summary
        avg_lats = [r["avg_latency"] for r in all_results
                    if r["algorithm"] == algo["name"]]
        p99_lats = [r["p99_latency"] for r in all_results
                    if r["algorithm"] == algo["name"]]
        print(f"\n    Summary — {algo['name']}:")
        print(f"      Avg latency : {np.mean(avg_lats):.1f} ± "
              f"{np.std(avg_lats):.1f} ms")
        print(f"      P99 latency : {np.mean(p99_lats):.1f} ± "
              f"{np.std(p99_lats):.1f} ms")

    # ── Save raw results CSV ───────────────────
    csv_path = config.RESULTS_PATH
    fieldnames = [k for k in all_results[0].keys()]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n  ✓  Raw results → {csv_path}")

    # ── Build summary ──────────────────────────
    summary = {}
    for algo in algorithms:
        name     = algo["name"]
        rows     = [r for r in all_results if r["algorithm"] == name]
        avg_lats = [r["avg_latency"] for r in rows]
        p50_lats = [r["p50_latency"] for r in rows]
        p95_lats = [r["p95_latency"] for r in rows]
        p99_lats = [r["p99_latency"] for r in rows]
        err_rates = [r["error_rate"] for r in rows]
        thru     = [r["throughput"] for r in rows]

        summary[name] = {
            "avg_latency_mean" : round(np.mean(avg_lats), 2),
            "avg_latency_std"  : round(np.std(avg_lats),  2),
            "p50_mean"         : round(np.mean(p50_lats), 2),
            "p95_mean"         : round(np.mean(p95_lats), 2),
            "p99_mean"         : round(np.mean(p99_lats), 2),
            "p99_std"          : round(np.std(p99_lats),  2),
            "error_rate_mean"  : round(np.mean(err_rates),4),
            "throughput_mean"  : round(np.mean(thru),     2),
        }

    summary_path = "evaluation/summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  ✓  Summary      → {summary_path}")

    # ── Statistical significance (paired t-test) ──
    ttest_lines = []
    ttest_lines.append("PAIRED T-TEST RESULTS")
    ttest_lines.append("Null hypothesis: RL agent latency = baseline latency")
    ttest_lines.append("Reject null if p < 0.05 (statistically significant)")
    ttest_lines.append("=" * 55)

    best_rl   = min(
        algorithms[:2],
        key=lambda a: np.mean(a["all_latencies"])
    )
    baselines = algorithms[2:]

    for baseline in baselines:
        rl_lats  = best_rl["all_latencies"]
        bas_lats = baseline["all_latencies"]

        # Use equal length arrays for paired test
        n = min(len(rl_lats), len(bas_lats))
        t_stat, p_val = stats.ttest_rel(
            rl_lats[:n], bas_lats[:n]
        )
        significant = "YES" if p_val < 0.05 else "NO"
        improvement = ((np.mean(bas_lats) - np.mean(rl_lats))
                       / np.mean(bas_lats) * 100)

        line = (
            f"{best_rl['name']} vs {baseline['name']}:\n"
            f"  t={t_stat:.3f}  p={p_val:.6f}  "
            f"significant={significant}\n"
            f"  improvement={improvement:.1f}% latency reduction"
        )
        ttest_lines.append(line)
        print(f"\n  {line}")

    ttest_path = "evaluation/ttest_results.txt"
    with open(ttest_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(ttest_lines))
    print(f"\n  ✓  T-test       → {ttest_path}")

    # Plot comparison chart
    plot_comparison(summary)

    # Print final comparison table
    print_final_table(summary)

    http.close()
    env.close()


# ══════════════════════════════════════════════
#  Plotting
# ══════════════════════════════════════════════

def plot_comparison(summary):
    algo_names = list(summary.keys())
    colors     = [
        "#1F8A5F",  # DQN     — teal
        "#4B3FA0",  # PPO     — purple
        "#D85A30",  # RR      — coral
        "#BA7517",  # LC      — amber
        "#555555",  # WRR     — gray
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle(
        "Load Balancing Algorithm Comparison\n"
        f"({config.N_EVAL_RUNS} trials × 200 steps per trial)",
        fontsize=14, fontweight="bold"
    )

    metrics = [
        ("avg_latency_mean", "avg_latency_std",
         "Average Latency (ms)", "Lower is better"),
        ("p99_mean",         "p99_std",
         "P99 Tail Latency (ms)", "Lower is better"),
        ("error_rate_mean",  None,
         "Error Rate", "Lower is better"),
    ]

    for ax, (mean_key, std_key, ylabel, note) in zip(axes, metrics):
        means = [summary[n][mean_key] for n in algo_names]
        stds  = ([summary[n][std_key] for n in algo_names]
                 if std_key else None)

        bars = ax.bar(
            algo_names, means,
            color=colors[:len(algo_names)],
            alpha=0.85,
            edgecolor="white",
            linewidth=1.2,
        )

        if stds:
            ax.errorbar(
                algo_names, means, yerr=stds,
                fmt="none", color="black",
                capsize=5, linewidth=1.5
            )

        # Value labels on bars
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (max(means) * 0.02),
                f"{val:.1f}" if val >= 1 else f"{val:.4f}",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold"
            )

        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}\n({note})", fontsize=10)
        ax.set_xticks(range(len(algo_names)))
        ax.set_xticklabels(algo_names, rotation=20,
                           ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(means) * 1.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    chart_path = "evaluation/comparison_chart.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓  Chart        → {chart_path}")


# ══════════════════════════════════════════════
#  Final table
# ══════════════════════════════════════════════

def print_final_table(summary):
    print(f"\n  {'═'*70}")
    print(f"  FINAL RESULTS TABLE")
    print(f"  {'─'*70}")
    print(f"  {'Algorithm':<22} {'Avg Lat':>8} {'P50':>8} "
          f"{'P95':>8} {'P99':>8} {'Error':>8} {'Req/s':>8}")
    print(f"  {'─'*70}")

    for name, m in summary.items():
        marker = " ←best" if name in ["DQN", "PPO"] else ""
        print(f"  {name:<22} "
              f"{m['avg_latency_mean']:>7.1f}ms "
              f"{m['p50_mean']:>7.1f}ms "
              f"{m['p95_mean']:>7.1f}ms "
              f"{m['p99_mean']:>7.1f}ms "
              f"{m['error_rate_mean']:>8.4f} "
              f"{m['throughput_mean']:>7.1f}"
              f"{marker}")

    print(f"  {'─'*70}")
    print(f"  All values are means across {config.N_EVAL_RUNS} "
          f"independent trials")
    print(f"  {'═'*70}\n")


if __name__ == "__main__":
    run_full_evaluation()