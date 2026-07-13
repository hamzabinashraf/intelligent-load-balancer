# servers/test_servers.py
# ─────────────────────────────────────────────
# Tests all 3 servers and prints a clear report
# Run this in Terminal 2 while run_all.py is
# still running in Terminal 1
# ─────────────────────────────────────────────

import urllib.request
import urllib.error
import json
import time

SERVERS = [
    {"name": "Server 1 (fast)",   "port": 8001},
    {"name": "Server 2 (stable)", "port": 8002},
    {"name": "Server 3 (slow)",   "port": 8003},
]

def get(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode()), r.status
    except urllib.error.HTTPError as e:
        return {"error": str(e)}, e.code
    except Exception as e:
        return {"error": str(e)}, 0

def test_all():
    print("\n" + "="*55)
    print("  SERVER TEST REPORT")
    print("="*55)

    all_passed = True

    for s in SERVERS:
        port = s["port"]
        name = s["name"]
        print(f"\n  {name}  —  port {port}")
        print("  " + "-"*40)

        # Test 1: root
        data, status = get(f"http://localhost:{port}/")
        ok = status == 200
        icon = "✓" if ok else "✗"
        print(f"  {icon}  GET /          status={status}")
        if not ok:
            print(f"     Error: {data.get('error','unknown')}")
            all_passed = False

        # Test 2: health
        data, status = get(f"http://localhost:{port}/health")
        ok = status == 200
        icon = "✓" if ok else "✗"
        print(f"  {icon}  GET /health    status={status}")

        # Test 3: api request
        url = f"http://localhost:{port}/api/request?object_id=1&size=512"
        start = time.time()
        data, status = get(url)
        ms = (time.time() - start) * 1000
        ok = status == 200
        icon = "✓" if ok else "✗"
        print(f"  {icon}  GET /api/request  status={status}  latency={ms:.1f}ms")
        if ok:
            print(f"     response latency_ms={data.get('latency_ms','?')}")

        # Test 4: metrics
        data, status = get(f"http://localhost:{port}/metrics")
        ok = status == 200
        icon = "✓" if ok else "✗"
        print(f"  {icon}  GET /metrics   status={status}")
        if ok:
            print(f"     avg_latency : {data['avg_latency']} ms")
            print(f"     error_rate  : {data['error_rate']}")
            print(f"     cpu_load    : {data['cpu_load']}")
            print(f"     queue_depth : {data['queue_depth']}")
            print(f"     memory      : {data['memory']}")
        else:
            all_passed = False

    print("\n" + "="*55)
    if all_passed:
        print("  ✓  ALL TESTS PASSED — Phase 2 complete")
    else:
        print("  ✗  SOME TESTS FAILED — check servers are running")
    print("="*55 + "\n")

if __name__ == "__main__":
    test_all()