# servers/server3.py
# Server 3 — Port 8003
# Slower than S1/S2 but very reliable
# Viable fallback when S1 and S2 are busy

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import random
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from servers.utils import ServerMetrics

app     = FastAPI(title="Server 3", description="Slower but reliable")
metrics = ServerMetrics(server_id=3)

MAX_CONCURRENT = 6

@app.get("/")
async def root():
    return {"server": 3, "port": 8003, "status": "running"}


@app.get("/api/request")
async def handle_request(object_id: int = 0, size: int = 512):
    metrics.request_start()
    start    = time.time()
    is_error = False

    try:
        current_load = metrics.snapshot()["queue_depth"]

        if current_load > MAX_CONCURRENT:
            # Overloaded
            delay      = random.gauss(0.25, 0.05)   # 250ms
            error_prob = 0.10                         # 10% errors
        else:
            # Normal — 90ms, very reliable
            delay      = random.gauss(0.09, 0.02)
            error_prob = 0.002                        # almost never errors

        await asyncio.sleep(max(0, delay))

        if random.random() < error_prob:
            is_error = True
            raise HTTPException(
                status_code=503,
                detail="Server 3 temporary error"
            )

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
