# traffic/trace_replayer.py
# ─────────────────────────────────────────────
# Reads real dataset CSV files row by row and
# fires actual HTTP requests at the load balancer
# at the correct relative timestamps.
#
# This replaces Locust for final evaluation.
# The RL agent never sees this file directly —
# it just sees incoming HTTP requests arriving
# at the servers.
#
# Run: python traffic/trace_replayer.py
# ─────────────────────────────────────────────

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import time
import asyncio
import httpx
import random
import argparse
from collections import defaultdict
import config

# ── Simple round-robin used during Phase 3 testing ──
# The RL agent will replace this in Phase 5
_rr_index = 0
def round_robin_route():
    global _rr_index
    port = config.SERVER_PORTS[_rr_index % config.NUM_SERVERS]
    _rr_index += 1
    return port


class TraceReplayer:
    """
    Replays a CSV traffic trace by firing real HTTP requests.

    Key parameters
    ──────────────
    dataset_path  : path to the CSV file
    speed         : replay speed multiplier
                    1.0  = real time (original timestamps)
                    50.0 = 50× faster (recommended for training)
    max_rows      : stop after this many rows (None = all)
    router        : function(row) → port number
                    defaults to round-robin during Phase 3
                    replaced by RL agent in Phase 5
    """

    def __init__(
        self,
        dataset_path : str  = None,
        speed        : float = None,
        max_rows     : int   = None,
        router       = None,
        verbose      : bool  = True,
    ):
        self.dataset_path = dataset_path or config.DATASET_PATH
        self.speed        = speed        or config.REPLAY_SPEED
        self.max_rows     = max_rows     or config.MAX_REPLAY_ROWS
        self.router       = router       or (lambda row: round_robin_route())
        self.verbose      = verbose

        # Live stats
        self.stats = defaultdict(int)
        self.latencies = []
        self._start_time = None

    # ── Load CSV into memory ──────────────────────
    def _load_trace(self):
        rows = []
        with open(self.dataset_path, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if self.max_rows and i >= self.max_rows:
                    break
                rows.append(row)
        return rows

    # ── Fire one HTTP request ──────────────────────
    async def _send_request(self, client: httpx.AsyncClient,
                             port: int, row: dict, req_id: int):
        url = (f"http://localhost:{port}/api/request"
               f"?object_id={row['objectID']}&size={row['size']}")
        try:
            t0 = time.time()
            r  = await client.get(url, timeout=3.0)
            ms = (time.time() - t0) * 1000

            self.stats["ok"]   += 1
            self.stats[f"s{port}"] += 1
            self.latencies.append(ms)

            if self.verbose and req_id % 500 == 0:
                avg = sum(self.latencies[-100:]) / min(100, len(self.latencies))
                elapsed = time.time() - self._start_time
                rps = req_id / elapsed if elapsed > 0 else 0
                print(f"  [{req_id:>6}]  port={port}  "
                      f"status={r.status_code}  "
                      f"latency={ms:>7.1f}ms  "
                      f"avg100={avg:>6.1f}ms  "
                      f"rps={rps:>5.1f}")

        except httpx.TimeoutException:
            self.stats["timeout"] += 1
        except Exception as e:
            self.stats["error"] += 1
            if self.verbose:
                print(f"  [ERR] req={req_id}  port={port}  {e}")

    # ── Main replay loop ───────────────────────────
    async def run(self):
        print(f"\n  ═══ Trace Replayer ═══")
        print(f"  Dataset  : {self.dataset_path}")
        print(f"  Speed    : {self.speed}×  (real-time × {self.speed})")
        print(f"  Max rows : {self.max_rows:,}")
        print(f"  Servers  : {config.SERVER_PORTS}")
        print(f"  {'─'*48}\n")

        rows = self._load_trace()
        if not rows:
            print("  ✗  No rows loaded — check dataset path")
            return

        print(f"  Loaded {len(rows):,} rows from dataset\n")

        # Normalise timestamps to start from 0
        t0_trace = float(rows[0]["timestamp"])
        t0_real  = time.time()
        self._start_time = t0_real

        # Concurrency limiter — max 20 requests in flight at once
        semaphore = asyncio.Semaphore(20)

        async def bounded_send(client, port, row, req_id):
            async with semaphore:
                await self._send_request(client, port, row, req_id)

        async with httpx.AsyncClient() as client:
            tasks = []

            for req_id, row in enumerate(rows):
                # ── Timing: fire request at correct relative time ──
                trace_elapsed = float(row["timestamp"]) - t0_trace
                real_elapsed  = time.time() - t0_real
                wait          = (trace_elapsed / self.speed) - real_elapsed

                if wait > 0:
                    await asyncio.sleep(wait)

                # ── Choose server via router function ──
                port = self.router(row)

                # ── Fire and forget (non-blocking) ─────
                task = asyncio.create_task(
                    bounded_send(client, port, row, req_id)
                )
                tasks.append(task)

                # Clean up completed tasks periodically
                if len(tasks) > 200:
                    done = [t for t in tasks if t.done()]
                    for t in done:
                        tasks.remove(t)

            # Wait for all in-flight requests to finish
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        self._print_summary(len(rows))

    # ── Print final stats ──────────────────────────
    def _print_summary(self, total):
        elapsed = time.time() - self._start_time
        lats    = self.latencies

        lats_sorted = sorted(lats) if lats else [0]
        p50 = lats_sorted[int(len(lats_sorted) * 0.50)]
        p95 = lats_sorted[int(len(lats_sorted) * 0.95)]
        p99 = lats_sorted[int(len(lats_sorted) * 0.99)]

        print(f"\n  {'═'*48}")
        print(f"  REPLAY COMPLETE")
        print(f"  {'─'*48}")
        print(f"  Total requests : {total:,}")
        print(f"  Successful     : {self.stats['ok']:,}")
        print(f"  Timeouts       : {self.stats['timeout']:,}")
        print(f"  Errors         : {self.stats['error']:,}")
        print(f"  Elapsed time   : {elapsed:.1f}s")
        print(f"  Avg req/sec    : {total/elapsed:.1f}")
        print(f"  {'─'*48}")
        print(f"  Latency  P50   : {p50:.1f} ms")
        print(f"  Latency  P95   : {p95:.1f} ms")
        print(f"  Latency  P99   : {p99:.1f} ms")
        print(f"  {'─'*48}")
        for port in config.SERVER_PORTS:
            count = self.stats[f"s{port}"]
            pct   = 100 * count / total if total else 0
            print(f"  Port {port}  →  {count:,} requests  ({pct:.1f}%)")
        print(f"  {'═'*48}\n")


# ── CLI entry point ────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trace Replayer")
    parser.add_argument("--dataset", default=config.DATASET_PATH,
                        help="path to CSV dataset")
    parser.add_argument("--speed",   type=float,
                        default=config.REPLAY_SPEED,
                        help="replay speed multiplier")
    parser.add_argument("--rows",    type=int,
                        default=config.MAX_REPLAY_ROWS,
                        help="max rows to replay")
    parser.add_argument("--quiet",   action="store_true",
                        help="suppress per-request output")
    args = parser.parse_args()

    replayer = TraceReplayer(
        dataset_path = args.dataset,
        speed        = args.speed,
        max_rows     = args.rows,
        verbose      = not args.quiet,
    )
    asyncio.run(replayer.run())