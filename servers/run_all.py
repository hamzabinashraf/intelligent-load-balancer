# servers/run_all.py
import subprocess
import sys
import time
import signal
import os

# Run from the project ROOT folder, not from inside servers/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

servers = [
    {"file": "servers/server1.py", "app": "server1:app", "port": 8001, "name": "Server 1 (fast)"},
    {"file": "servers/server2.py", "app": "server2:app", "port": 8002, "name": "Server 2 (stable)"},
    {"file": "servers/server3.py", "app": "server3:app", "port": 8003, "name": "Server 3 (slow)"},
]

processes = []

def launch_all():
    for s in servers:
        cmd = [
            sys.executable, "-m", "uvicorn",
            s["app"],
            "--port", str(s["port"]),
            "--app-dir", os.path.join(ROOT, "servers"),
            "--log-level", "warning",
        ]
        p = subprocess.Popen(cmd, cwd=ROOT)
        processes.append(p)
        print(f"  ✓  {s['name']} started on port {s['port']}  (PID {p.pid})")

    print("\n  All 3 servers running. Press Ctrl+C to stop.\n")

def stop_all(sig=None, frame=None):
    print("\n  Stopping all servers...")
    for p in processes:
        p.terminate()
    for p in processes:
        p.wait()
    print("  All servers stopped.")
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, stop_all)
    signal.signal(signal.SIGTERM, stop_all)
    launch_all()

    while True:
        time.sleep(1)
        for i, p in enumerate(processes):
            if p.poll() is not None:
                s = servers[i]
                print(f"  ⚠  {s['name']} crashed! Restarting...")
                cmd = [
                    sys.executable, "-m", "uvicorn",
                    s["app"],
                    "--port", str(s["port"]),
                    "--app-dir", os.path.join(ROOT, "servers"),
                    "--log-level", "warning",
                ]
                processes[i] = subprocess.Popen(cmd, cwd=ROOT)