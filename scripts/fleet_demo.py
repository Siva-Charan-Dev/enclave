"""A control plane with twelve simulated sites, to look at the fleet page and at rollouts. The sites and their numbers are made up.

python scripts/fleet_demo.py          # then open http://127.0.0.1:9100 with the token "demo-token-123456"

It starts one rollout that works and one that breaks a site. In the first two minutes, ten hours pass.
"""

import random
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enclave.contract import BUCKETS, Line, Report, Signed, SiteConfig, SyncRequest, verify
from enclave.control.api import create_app

URL, TOKEN, FASTER = "http://127.0.0.1:9100", "demo-token-123456", 300
BEGAN = time.time()
CLIENTS = {"nordbank": ["oslo", "bergen", "malmo"], "helvia": ["basel", "zurich", "geneva", "lugano"], "arden": ["leeds", "york"]}
CLIENTS["castor"] = ["lyon", "nantes", "lille"]


def clock() -> float:
    """For two minutes ten hours pass, then it is the real time."""
    now = time.time()
    return now - max(0, BEGAN + 120 - now) * (FASTER - 1)


class Site:
    def __init__(self, http, admin, tenant, city):
        self.name, self.http = f"{tenant}-{city}", http
        config = SiteConfig(models=["qwen3.5:9b", "llama3.2:3b"], default_model="qwen3.5:9b")
        r = http.post("/admin/sites", json={"id": self.name, "tenant": tenant, "config": config.model_dump()}, headers=admin)
        got = http.post("/v1/enroll", json={"token": r.json()["enrollment_token"]}).json()
        self.head, self.key, self.config, self.number = {"Authorization": f"Bearer {got['credential']}"}, got["public_key"], None, 0
        self.load = random.randint(8, 60)

    def call(self):
        n, self.number = random.randint(self.load // 2, self.load), self.number + 1
        bad = self.name == "castor-nantes" and self.config and self.config.default_model == "llama3.2:3b"
        failed = n // 2 if bad else int(random.random() < 0.05)
        slots = [n // 2, n - n // 2 - n // 8, n // 8, *[0] * (len(BUCKETS) - 2)]
        line = Line(
            model="qwen3.5:9b",
            kind="agent",
            requests=n,
            refused=n // 7,
            seconds=slots,
            failures={"model_failed": failed} if failed else {},
        )
        version = self.config.version if self.config else 0
        body = SyncRequest(
            software="0.1.0",
            config_version=version,
            database="ok",
            model_server="ok",
            search="ok",
            ledger="0" * 64,
            reports=[Report(number=self.number, start=int(clock()), lines=[line])],
        )
        r = self.http.post("/v1/sync", content=body.model_dump_json(), headers=self.head | {"Content-Type": "application/json"}).json()
        if r["config"]:
            self.config = verify(self.key, self.name, version, Signed(**r["config"]))


def main():
    folder = tempfile.TemporaryDirectory(prefix="enclave-fleet-", ignore_cleanup_errors=True)
    app = create_app(f"sqlite:///{Path(folder.name).as_posix()}/control.sqlite3", Ed25519PrivateKey.generate(), TOKEN, clock)
    threading.Thread(target=lambda: uvicorn.run(app, port=9100, log_level="warning"), daemon=True).start()
    time.sleep(1.5)
    http, admin = httpx.Client(base_url=URL, timeout=30), {"Authorization": f"Bearer {TOKEN}"}
    sites = []
    for tenant, cities in CLIENTS.items():
        http.post("/admin/tenants", json={"id": tenant, "name": tenant.title()}, headers=admin)
        sites += [Site(http, admin, tenant, city) for city in cities]
    plans = [{"change": {"engine": "langgraph"}}, {"change": {"default_model": "llama3.2:3b"}}]
    print(f"open {URL} with the token {TOKEN}", flush=True)
    while True:
        for s in sites:
            s.call()
        running = http.get("/admin/rollouts", headers=admin).json()["rollouts"]
        if plans and time.time() - BEGAN > 5 and not any(r["state"] == "running" for r in running):
            http.post("/admin/rollouts", json=plans.pop(0), headers=admin).raise_for_status()
        time.sleep(0.9 if time.time() - BEGAN < 120 else 60)


if __name__ == "__main__":
    main()
