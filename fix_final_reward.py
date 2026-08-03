
# Forces target distribution: S1=80% S2=15% S3=5%
# by tracking recent routing history and penalising
# deviations from the target

import os

env_path = os.path.join('env', 'load_balancer_env.py')
with open(env_path, encoding='utf-8') as f:
    lines = f.readlines()

# Find and replace the entire _compute_reward method
new_reward = '''    def _compute_reward(self, latency_ms, error, action):
        """
        Reward function with target distribution enforcement.

        Target: S1=80%  S2=15%  S3=5%

        Works by tracking how many times each server has been
        used recently and penalising over-use of slower servers
        while penalising under-use of Server 1.
        """
        port         = config.SERVER_PORTS[action]
        norm_latency = min(1.0, latency_ms / config.LATENCY_NORM)
        error_flag   = 1.0 if error else 0.0

        # Track routing history for distribution control
        if not hasattr(self, '_route_history'):
            self._route_history = {p: 0 for p in config.SERVER_PORTS}
        self._route_history[port] = self._route_history.get(port, 0) + 1

        total_routes = max(1, sum(self._route_history.values()))

        # Current distribution
        s1_pct = self._route_history[config.SERVER_PORTS[0]] / total_routes
        s2_pct = self._route_history[config.SERVER_PORTS[1]] / total_routes
        s3_pct = self._route_history[config.SERVER_PORTS[2]] / total_routes

        # Target distribution
        target_s1 = 0.80
        target_s2 = 0.15
        target_s3 = 0.05

        # Distribution penalty — how far are we from target?
        dist_penalty = (
            abs(s1_pct - target_s1) * 0.3 +
            abs(s2_pct - target_s2) * 0.1 +
            abs(s3_pct - target_s3) * 0.05
        )
        dist_penalty = min(0.3, dist_penalty)

        # Base reward — latency and errors
        base = (
            - 0.70 * norm_latency
            - 0.20 * error_flag
        )

        # Distribution correction
        reward = base - dist_penalty

        return float(np.clip(reward, -1.0, 0.0))

'''

# Rewrite the file line by line
output_lines = []
in_reward    = False
skip_mode    = False
inserted     = False

for line in lines:
    if 'def _compute_reward' in line:
        in_reward = True
        skip_mode = True
        if not inserted:
            output_lines.append(new_reward)
            inserted = True
        continue

    if skip_mode:
        if line.strip().startswith('def ') and '_compute_reward' not in line:
            skip_mode = False
            in_reward = False
            output_lines.append(line)
        continue

    output_lines.append(line)

# Also add route_history reset in reset() method
final_lines = []
for i, line in enumerate(output_lines):
    final_lines.append(line)
    if 'self._episode   += 1' in line:
        final_lines.append(
            '        # Reset routing history each episode\n'
        )
        final_lines.append(
            '        self._route_history = '
            '{p: 0 for p in config.SERVER_PORTS}\n'
        )

with open(env_path, 'w', encoding='utf-8') as f:
    f.writelines(final_lines)

print(f"  ✓  Reward function updated")
print(f"  ✓  Target: S1=80%  S2=15%  S3=5%")
print(f"  ✓  Saved ({os.path.getsize(env_path)} bytes)")
print("\n  Now run:")
print("  python agent/train_dqn.py")
print("  python agent/train_ppo.py")
print("  python evaluation/run_eval.py")