# traffic/locustfile.py
# ─────────────────────────────────────────────
# Synthetic traffic generator using Locust
# Used for: early agent training, burst testing
# Run: locust -f traffic/locustfile.py
#      --host http://localhost:8001
#      --headless -u 50 -r 5 --run-time 2m
# ─────────────────────────────────────────────

import random
from locust import HttpUser, task, between, events
from locust.env import Environment

class APIUser(HttpUser):
    """
    Simulates one virtual user sending API requests.
    Locust spawns many of these simultaneously.
    """
    # Wait 0.1 to 0.5 seconds between requests per user
    wait_time = between(0.1, 0.5)

    @task(6)
    def get_data(self):
        """Most common request — small data fetch"""
        object_id = random.randint(1, 100000)
        size      = random.choice([512, 1024, 2048])
        self.client.get(
            f"/api/request?object_id={object_id}&size={size}",
            name="/api/request [small]"
        )

    @task(3)
    def get_medium(self):
        """Medium request — moderate payload"""
        object_id = random.randint(1, 50000)
        size      = random.choice([4096, 8192, 16384])
        self.client.get(
            f"/api/request?object_id={object_id}&size={size}",
            name="/api/request [medium]"
        )

    @task(1)
    def get_large(self):
        """Heavy request — large payload (rare)"""
        object_id = random.randint(1, 10000)
        size      = random.choice([65536, 131072])
        self.client.get(
            f"/api/request?object_id={object_id}&size={size}",
            name="/api/request [large]"
        )

    @task(2)
    def check_health(self):
        """Heartbeat — monitoring probe"""
        self.client.get("/health", name="/health")


class BurstUser(APIUser):
    """
    Aggressive user — simulates burst spike scenario.
    Sends requests much faster than a normal user.
    """
    wait_time = between(0.01, 0.05)   # 10-50ms between requests

    @task(10)
    def rapid_fire(self):
        object_id = random.randint(1, 200000)
        size      = random.choice([512, 1024])
        self.client.get(
            f"/api/request?object_id={object_id}&size={size}",
            name="/api/request [burst]"
        )