# servers/server2.py
# Server 2 — Port 8002
# Medium speed, stable but overloads under sustained load

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import random
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from servers.utils import ServerMetrics

app     = FastAPI(title="Server 2", description="Medium speed, stable")
metrics = ServerMetrics(server_id=2)

MAX_CONCURRENT = 4    # overloads beyond this

@app.get("/")
async def root():
    return {"server": 2, "port": 8002, "status": "running"}


@app.get("/api/request")
async def handle_request(object_id: int = 0, size: int = 512):
    metrics.request_start()
    start    = time.time()
    is_error = False

    try:
        current_load = metrics.snapshot()["queue_depth"]

        if current_load > MAX_CONCURRENT:
            # Overloaded
            delay      = random.gauss(0.45, 0.08)   # 450ms
            error_prob = 0.20                         # 20% errors
        elif current_load > 2:
            # Moderate load
            delay      = random.gauss(0.18, 0.03)   # 180ms
            error_prob = 0.05                         # 5% errors
        else:
            # Normal — medium speed
            delay      = random.gauss(0.07, 0.015)  # 70ms
            error_prob = 0.005

        await asyncio.sleep(max(0, delay))

        if random.random() < error_prob:
            is_error = True
            raise HTTPException(
                status_code=503,
                detail="Server 2 overloaded"
            )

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
