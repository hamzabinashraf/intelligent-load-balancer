# servers/server1.py
# ─────────────────────────────────────────────
# Server 1 — Port 8001
# Personality: FAST but limited capacity
# Under light load  → very fast (20–40ms)
# Under heavy load  → latency spikes, errors rise
# ─────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import ServerMetrics

import asyncio
import random
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from servers.utils import ServerMetrics

app     = FastAPI(title="Server 1", description="Fast, limited capacity")
metrics = ServerMetrics(server_id=1)

# ── Capacity limit — this is what makes Server 1 unique ──
MAX_CONCURRENT = 10    # overloads beyond this

@app.get("/")
async def root():
    return {"server": 1, "port": 8001, "status": "running"}


@app.get("/api/request")
async def handle_request(object_id: int = 0, size: int = 512):
    """
    Main endpoint — the load balancer routes requests here.
    Simulates realistic latency and occasional errors.
    """
    metrics.request_start()
    start = time.time()
    is_error = False

    try:
        # ── How busy is this server right now? ───────
        current_load = metrics.snapshot()["queue_depth"]

        if current_load > MAX_CONCURRENT:
            # Overloaded — high latency + error spike
            delay = random.gauss(0.35, 0.08)     # 350ms avg
            error_prob = 0.25                      # 25% error chance
        else:
            # Normal — fast responses
            delay = random.gauss(0.03, 0.008)    # 30ms avg
            error_prob = 0.01                     # 1% error chance

        # Never sleep negative time
        await asyncio.sleep(max(0, delay))

        # Simulate occasional errors
        if random.random() < error_prob:
            is_error = True
            raise HTTPException(status_code=503,
                                detail="Server 1 overloaded")

        latency_ms = (time.time() - start) * 1000
        return JSONResponse({
            "server"    : 1,
            "object_id" : object_id,
            "size"      : size,
            "latency_ms": round(latency_ms, 2),
            "status"    : "ok"
        })

    except HTTPException:
        raise
    except Exception as e:
        is_error = True
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        latency_ms = (time.time() - start) * 1000
        metrics.request_end(latency_ms, is_error)


@app.get("/metrics")
async def get_metrics():
    """
    The RL agent reads this endpoint to build its state vector.
    Called before every routing decision.
    """
    return JSONResponse(metrics.snapshot())


@app.get("/health")
async def health():
    return {"status": "healthy", "server": 1}