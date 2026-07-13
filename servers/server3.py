# servers/server3.py
# ─────────────────────────────────────────────
# Server 3 — Port 8003
# Personality: SLOW but very reliable
# Always slow (120–180ms) regardless of load
# Errors: almost never (0.2%)
# Good fallback when Servers 1 and 2 are busy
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

app     = FastAPI(title="Server 3", description="Slow but reliable")
metrics = ServerMetrics(server_id=3)

@app.get("/")
async def root():
    return {"server": 3, "port": 8003, "status": "running"}


@app.get("/api/request")
async def handle_request(object_id: int = 0, size: int = 512):
    """
    Server 3 is always slow — but almost never fails.
    The agent should route here only when 1 and 2 are overwhelmed.
    """
    metrics.request_start()
    start    = time.time()
    is_error = False

    try:
        current_load = metrics.snapshot()["queue_depth"]

        if current_load > 25:
            # Even under load — just gets a bit slower
            delay      = random.gauss(0.22, 0.04)   # 220ms
            error_prob = 0.008
        else:
            # Normal — consistent slow response
            delay      = random.gauss(0.15, 0.025)  # 150ms avg
            error_prob = 0.002                        # 0.2% errors

        await asyncio.sleep(max(0, delay))

        if random.random() < error_prob:
            is_error = True
            raise HTTPException(status_code=503,
                                detail="Server 3 temporary error")

        latency_ms = (time.time() - start) * 1000
        return JSONResponse({
            "server"    : 3,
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
    return {"status": "healthy", "server": 3}