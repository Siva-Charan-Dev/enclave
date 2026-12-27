"""Starts a control plane and a client site as real processes, lets them meet, asks questions, and shows what left the site.

python scripts/demo.py llama3.2:3b          # with Ollama running
python scripts/demo.py fake                 # without any model, as on GitHub
"""

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DOCS = {
    "leave": ("Leave policy", "Every employee gets 28 days of annual leave. Unused days expire on 31 March of the next year."),
    "travel": ("Travel policy", "Trips under 500 km are made by train. Meals are paid up to 45 euros a day."),
    "incident": ("Incident 2291", "The outage of the billing service on 4 May was caused by an expired certificate. Error code CERT-07."),
}
QUESTIONS = ["How many days of annual leave do I get?", "What caused CERT-07?", "What is the name of the CEO?"]


def main(model: str) -> None:
    folder = Path(tempfile.mkdtemp(prefix="enclave-demo-"))
    env = os.environ | {
        "PYTHONPATH": str(ROOT / "src"),
        "ENCLAVE_ADMIN_TOKEN": secrets.token_urlsafe(24),
        "ENCLAVE_QDRANT": str(folder / "qdrant"),
        "ENCLAVE_MODELS": model,
    }
    fake = model == "fake"
    if fake:
        env["ENCLAVE_MODEL_URL"] = "http://127.0.0.1:18434/v1"

    def side(name: str) -> dict:
        return env | {"ENCLAVE_DATABASE_URL": f"sqlite:///{(folder / name).as_posix()}.sqlite3"}

    def enclave(name: str, *args: str) -> str:
        return subprocess.run(
            [sys.executable, "-m", "enclave.cli", *args], env=side(name), capture_output=True, text=True, check=True
        ).stdout.strip()

    env["ENCLAVE_SIGNING_KEY"] = enclave("control", "signing-key")
    running = [subprocess.Popen([sys.executable, str(ROOT / "scripts/fake_model.py"), "127.0.0.1", "18434"])] if fake else []
    log = open(folder / "log.txt", "w")
    try:
        for name, args in (("control", ["control", "--port", "19000"]), ("site", ["serve", "--port", "18000"])):
            running.append(subprocess.Popen([sys.executable, "-m", "enclave.cli", *args], env=side(name), stdout=log, stderr=log))
        control = httpx.Client(base_url="http://127.0.0.1:19000", headers={"Authorization": f"Bearer {env['ENCLAVE_ADMIN_TOKEN']}"})
        site = httpx.Client(base_url="http://127.0.0.1:18000", timeout=300)
        wait(control, "/healthz", folder), wait(site, "/readyz", folder)

        print("1. The operator adds a client and a site, and gets a token that works once.")
        control.post("/admin/tenants", json={"id": "acme", "name": "Acme"}).raise_for_status()
        config = {"models": [model], "default_model": model, "engine": "langgraph"}
        token = (
            control.post("/admin/sites", json={"id": "acme-berlin", "tenant": "acme", "config": config})
            .raise_for_status()
            .json()["enrollment_token"]
        )
        print("2. The site calls out:", enclave("site", "enroll", "http://127.0.0.1:19000", token, "--allow-http"))
        enclave("site", "uplink", "--once")

        print("3. The client adds documents and asks. Both stay at the site.")
        site.headers["Authorization"] = f"Bearer {enclave('site', 'key', 'create', 'hr')}"
        for id, (title, text) in DOCS.items():
            site.put(f"/v1/documents/{id}", json={"title": title, "text": text}).raise_for_status()
        time.sleep(5.5)  # the API looks for new settings every 5 seconds
        found = []
        for q in QUESTIONS:
            r = (
                site.post("/v1/chat/completions", json={"model": "agent", "messages": [{"role": "user", "content": q}], "temperature": 0})
                .raise_for_status()
                .json()
            )
            found.append([c["document"] for c in r["enclave"]["citations"]])
            print(f"   Q: {q}\n   A: {r['choices'][0]['message']['content']}   {found[-1]}")

        print("4. All that can leave the site (enclave uplink --preview):")
        preview = enclave("site", "uplink", "--preview")
        print("  ", json.dumps(json.loads(preview)))
        assert not re.search("leave|CEO|certificate", preview)
        enclave("site", "uplink", "--once")
        fleet = control.get("/admin/fleet").raise_for_status().json()["sites"][0]
        print("5. What the operator sees:", json.dumps({k: fleet[k] for k in ("site", "status", "software", "model_server", "config")}))
        assert fleet["status"] == "ok" and fleet["config"] == {"wanted": 1, "running": 1}
        assert not fake or found[:2] == [["leave"], ["incident"]]
    finally:
        for p in reversed(running):
            p.terminate()
            p.wait(10)
        log.close()
        shutil.rmtree(folder, ignore_errors=True)


def wait(client: httpx.Client, path: str, folder: Path) -> None:
    for _ in range(120):
        try:
            if client.get(path).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    sys.exit(f"not ready: {client.base_url}{path}\n{(folder / 'log.txt').read_text()[-3000:]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "llama3.2:3b")
