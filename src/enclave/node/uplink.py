"""The only part of a site that talks to the outside. It runs as its own process, so a firewall can keep every other part offline."""

import asyncio
import logging
import random
from urllib.parse import urlsplit

import httpx
import sqlalchemy as sa
from pydantic import ValidationError

from .. import __version__
from ..contract import EnrollResponse, Rejected, SyncRequest, SyncResponse, fingerprint, verify
from .store import Store

log = logging.getLogger("enclave.uplink")


class Uplink:
    def __init__(self, store: Store, checks: dict, transport: httpx.AsyncBaseTransport | None = None):
        """`checks` holds async functions for "model_server" and "search" that raise when the part is down."""
        self.store, self.checks = store, checks
        self._http = httpx.AsyncClient(timeout=30, transport=transport, follow_redirects=False)

    async def enroll(self, url: str, token: str, allow_http: bool = False) -> str:
        """Swaps a one-time token for a lasting credential.

        The token holds the fingerprint of the control plane's key, so nobody in between can pose as it."""
        if urlsplit(url).scheme != "https" and not allow_http:
            raise ValueError("the control plane has to be reached over https")
        self.store.record('{"enroll": "one-time token, not written down"}')
        r = await self._http.post(url.rstrip("/") + "/v1/enroll", json={"token": token})
        r.raise_for_status()
        got = EnrollResponse.model_validate(r.json())
        site, _, expected = token.split(".")
        if got.site != site or fingerprint(got.public_key) != expected:
            raise Rejected("the server is not the one that made this token")
        self.store.put("control", {"url": url.rstrip("/"), **got.model_dump()})
        return got.site

    async def build(self) -> SyncRequest:
        """Exactly what would be sent now. `enclave uplink --preview` prints it."""

        async def state(check):
            try:
                await asyncio.wait_for(check(), 10)
                return "ok"
            except Exception:  # whatever went wrong stays in the site; only "down" leaves
                return "down"

        self.store.close_slots()
        config = self.store.config()
        model_server, search = await asyncio.gather(state(self.checks["model_server"]), state(self.checks["search"]))
        return SyncRequest(
            software=__version__,
            config_version=config.version if config else 0,
            database="ok",
            model_server=model_server,
            search=search,
            ledger=self.store.ledger_head(),
            reports=self.store.waiting(),
        )

    async def sync(self) -> None:
        control = self.store.get("control")
        if not control:
            raise RuntimeError("this site is not enrolled yet")
        body = await self.build()
        raw = body.model_dump_json()
        self.store.record(raw)
        r = await self._http.post(
            control["url"] + "/v1/sync",
            content=raw,
            headers={"Authorization": f"Bearer {control['credential']}", "Content-Type": "application/json"},
        )
        r.raise_for_status()
        answer = SyncResponse.model_validate(r.json())
        self.store.mark_stored([n for n in answer.stored if n in {x.number for x in body.reports}])
        if answer.config:
            self.store.put("config", verify(control["public_key"], control["site"], body.config_version, answer.config).model_dump())
            log.info("new settings in use")

    async def forever(self, every: float = 60) -> None:
        """Keeps trying. While the control plane is away, the site works on with its last settings and keeps its reports."""
        wait = every
        while True:
            if not self.store.get("control"):  # stay up, so that `enclave enroll` can be run next to it
                log.info("this site is not enrolled yet")
                await asyncio.sleep(min(every, 10))
                continue
            try:
                await self.sync()
                wait = every
            except (httpx.HTTPError, Rejected, ValidationError, ValueError, sa.exc.SQLAlchemyError) as e:
                wait = min(wait * 2, 900)
                log.warning("sync failed (%s), next try in about %d s", type(e).__name__, wait)
            await asyncio.sleep(wait * random.uniform(0.8, 1.2))  # so that not all sites call at the same moment

    async def close(self) -> None:
        await self._http.aclose()
