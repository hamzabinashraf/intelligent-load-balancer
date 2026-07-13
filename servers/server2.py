# servers/server2.py
# ─────────────────────────────────────────────
# Server 2 — Port 8002
# Personality: MEDIUM speed, rock-solid stable
# Under any load     → consistent 60–90ms
# Errors             → very rare (0.5%)
# Never overloads    → graceful degradation only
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

app     = FastAPI(title="Server 2", description="Medium speed, stable")
metrics = ServerMetrics(server_id=2)

@app.get("/")
async def root():
    return {"server": 2, "port": 8002, "status": "running"}


@app.get("/api/request")
async def handle_request(object_id: int = 0, size: int = 512):
    """
    Server 2 is the reliable workhorse.
    Latency is always moderate — never spikes badly.
    """
    metrics.request_start()
    start    = time.time()
    is_error = False

    try:
        current_load = metrics.snapshot()["queue_depth"]

        if current_load > 30:
            # Graceful degradation — slows slightly, rarely errors
            delay      = random.gauss(0.12, 0.02)   # 120ms
            error_prob = 0.01
        else:
            # Normal — consistent medium speed
            delay      = random.gauss(0.07, 0.015)  # 70ms avg
            error_prob = 0.005                        # 0.5% errors

        await asyncio.sleep(max(0, delay))

        if random.random() < error_prob:
            is_error = True
            raise HTTPException(status_code=503,
                                detail="Server 2 temporary error")

        latency_ms = (time.time() - start) * 1000
        return JSONResponse({
            "server"    : 2,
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
    return JSONResponse(metrics.snapshot())


@app.get("/health")
async def health():
    return {"status": "healthy", "server": 2}