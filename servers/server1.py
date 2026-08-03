# servers/server1.py

# Server 1 — Port 8001
# Personality: FAST but limited capacity
# Under light load  → very fast (20–40ms)
# Under heavy load  → latency spikes, errors rise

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

@app.get("/api/request")
async def handle_request(object_id: int = 0, size: int = 512):
    metrics.request_start()
    start    = time.time()
    is_error = False

    try:
        current_load = metrics.snapshot()["queue_depth"]

        # Much tighter capacity — overloads at just 3 concurrent
        if current_load > 3:
            # Severely overloaded — very slow and error-prone
            delay      = random.gauss(0.8, 0.15)    # 800ms avg
            error_prob = 0.40                         # 40% errors
        elif current_load > 1:
            # Moderately busy — noticeable slowdown
            delay      = random.gauss(0.15, 0.03)   # 150ms avg
            error_prob = 0.08                         # 8% errors
        else:
            # Light load — genuinely fast
            delay      = random.gauss(0.025, 0.005) # 25ms avg
            error_prob = 0.005                        # 0.5% errors

        await asyncio.sleep(max(0, delay))

        if random.random() < error_prob:
            is_error = True
            raise HTTPException(
                status_code=503,
                detail="Server 1 overloaded"
            )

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