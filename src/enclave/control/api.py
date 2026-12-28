"""The control plane: which clients and sites exist, which settings each site gets, and how the fleet is doing.

It never calls a site. Sites call it, and all they can say is defined in contract.py.
"""

import base64
import hmac
import secrets
import time
from importlib.resources import files
from typing import Annotated

import sqlalchemy as sa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ..contract import BUCKETS, EnrollRequest, EnrollResponse, SiteConfig, SyncRequest, SyncResponse, digest, fingerprint, sign
from ..database import connect, insert
from .rollout import NewRollout, Rollouts, health, tables

T = sa.MetaData()
tenants = sa.Table("tenants", T, sa.Column("id", sa.String(40), primary_key=True), sa.Column("name", sa.String(200), nullable=False))
sites = sa.Table(
    "sites",
    T,
    sa.Column("id", sa.String(40), primary_key=True),
    sa.Column("tenant", sa.ForeignKey("tenants.id"), nullable=False),
    sa.Column("token", sa.String(64)),
    sa.Column("token_until", sa.BigInteger),
    sa.Column("credential", sa.String(64), unique=True),
    sa.Column("seen", sa.BigInteger),
    sa.Column("state", sa.JSON),
)
configs = sa.Table(
    "configs",
    T,
    sa.Column("site", sa.ForeignKey("sites.id"), primary_key=True),
    sa.Column("version", sa.Integer, primary_key=True),
    sa.Column("body", sa.JSON, nullable=False),
    sa.Column("made", sa.BigInteger, nullable=False),
)
reports = sa.Table(
    "reports",
    T,
    sa.Column("site", sa.ForeignKey("sites.id"), primary_key=True),
    sa.Column("number", sa.Integer, primary_key=True),
    sa.Column("start", sa.BigInteger, nullable=False, index=True),
    sa.Column("body", sa.JSON, nullable=False),
)
tables(T)
PAGE = files(__package__).joinpath("page.html").read_text(encoding="utf8")
Name = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{1,38}$")]


class NewTenant(BaseModel):
    id: Name
    name: str = Field(min_length=1, max_length=200)


class NewSite(BaseModel):
    id: Name
    tenant: Name
    config: SiteConfig


def create_app(database: str, signing_key: Ed25519PrivateKey, admin_token: str, clock=time.time) -> FastAPI:
    if len(admin_token) < 16:
        raise ValueError("the admin token needs at least 16 characters")
    db, app = connect(database, T), FastAPI(title="Enclave control plane")
    public = base64.b64encode(signing_key.public_key().public_bytes_raw()).decode()

    def bearer(request: Request) -> str:
        return request.headers.get("authorization", "").removeprefix("Bearer ").strip()

    def admin(request: Request) -> None:
        if not hmac.compare_digest(bearer(request).encode(), admin_token.encode()):
            raise HTTPException(401, "wrong admin token")

    def site(request: Request) -> str:
        with db.connect() as c:
            found = c.scalar(sa.select(sites.c.id).where(sites.c.credential == digest(bearer(request))))
        if not found:
            raise HTTPException(401, "unknown site")
        return found

    def newest(c, id: str) -> SiteConfig:
        return SiteConfig.model_validate(
            c.scalar(sa.select(configs.c.body).where(configs.c.site == id).order_by(configs.c.version.desc()).limit(1))
        )

    def add_config(c, id: str, version: int, config: SiteConfig) -> None:
        body = config.model_copy(update={"version": version}).model_dump()
        c.execute(configs.insert().values(site=id, version=version, body=body, made=int(clock())))

    def new_token(id: str) -> tuple[str, dict]:
        token = f"{id}.{secrets.token_urlsafe(32)}.{fingerprint(public)}"
        return token, {"token": digest(token), "token_until": int(clock()) + 86400}

    rollouts = Rollouts(db, T, newest, add_config, clock)

    # for sites

    @app.post("/v1/enroll")
    def enroll(body: EnrollRequest) -> EnrollResponse:
        credential = "site_" + secrets.token_urlsafe(32)
        with db.begin() as c:  # the token is cleared in the same statement that checks it, so it works once
            hit = c.execute(
                sites.update()
                .where(sites.c.token == digest(body.token), sites.c.token_until > int(clock()))
                .values(token=None, credential=digest(credential))
                .returning(sites.c.id)
            ).scalar()
        if not hit:
            raise HTTPException(401, "the token is wrong, used or too old")
        return EnrollResponse(site=hit, credential=credential, public_key=public)

    @app.post("/v1/sync")
    def sync(body: SyncRequest, id: Annotated[str, Depends(site)]) -> SyncResponse:
        with db.begin() as c:
            for r in body.reports:
                c.execute(insert(db, reports).values(site=id, number=r.number, start=r.start, body=r.model_dump()).on_conflict_do_nothing())
            c.execute(sites.update().where(sites.c.id == id).values(seen=int(clock()), state=body.model_dump(exclude={"reports"})))
        rollouts.tick()
        with db.connect() as c:
            config = newest(c, id)
        return SyncResponse(
            stored=[r.number for r in body.reports], config=sign(signing_key, id, config) if config.version > body.config_version else None
        )

    # for the operator

    @app.post("/admin/tenants", status_code=201, dependencies=[Depends(admin)])
    def add_tenant(body: NewTenant):
        try:
            with db.begin() as c:
                c.execute(tenants.insert().values(**body.model_dump()))
        except sa.exc.IntegrityError:
            raise HTTPException(409, "this client exists already") from None
        return body

    @app.post("/admin/sites", status_code=201, dependencies=[Depends(admin)])
    def add_site(body: NewSite):
        """The answer holds the enrollment token. It is shown once and works once, for a day."""
        token, columns = new_token(body.id)
        try:
            with db.begin() as c:
                if not c.scalar(sa.select(tenants.c.id).where(tenants.c.id == body.tenant)):
                    raise HTTPException(404, "no such client")
                c.execute(sites.insert().values(id=body.id, tenant=body.tenant, **columns))
                add_config(c, body.id, 1, body.config)
        except sa.exc.IntegrityError:
            raise HTTPException(409, "this site exists already") from None
        return {"site": body.id, "enrollment_token": token}

    @app.post("/admin/sites/{id}/token", dependencies=[Depends(admin)])
    def renew(id: str):
        """For a lost or stolen credential: the old one stops working at once."""
        token, columns = new_token(id)
        with db.begin() as c:
            if not c.execute(sites.update().where(sites.c.id == id).values(credential=None, **columns)).rowcount:
                raise HTTPException(404, "no such site")
        return {"site": id, "enrollment_token": token}

    @app.put("/admin/sites/{id}/config", dependencies=[Depends(admin)])
    def change(id: str, body: SiteConfig):
        """`version` has to be the version the change is based on, so two operators cannot overwrite each other.

        To go back, send the old settings again."""
        try:
            with db.begin() as c:
                if not c.scalar(sa.select(sites.c.id).where(sites.c.id == id)):
                    raise HTTPException(404, "no such site")
                if rollouts.busy(c, id):
                    raise HTTPException(409, "a rollout is changing this site; stop it first")
                if (now := newest(c, id).version) != body.version:
                    raise HTTPException(409, f"the settings are at version {now} now")
                add_config(c, id, now + 1, body)
        except sa.exc.IntegrityError:
            raise HTTPException(409, "someone else changed the settings at the same time") from None
        return {"site": id, "version": now + 1}

    @app.post("/admin/rollouts", status_code=201, dependencies=[Depends(admin)])
    def start_rollout(body: NewRollout):
        """Gives a change of settings to a few sites first. See rollout.py for when it goes on and when it goes back."""
        try:
            return {"id": rollouts.start(body)}
        except ValueError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/admin/rollouts", dependencies=[Depends(admin)])
    def list_rollouts():
        rollouts.tick()
        return {"rollouts": rollouts.list()}

    @app.post("/admin/rollouts/{id}/stop", dependencies=[Depends(admin)])
    def stop_rollout(id: str):
        """Every site that has the new settings gets its old ones back."""
        if not rollouts.stop(id):
            raise HTTPException(404, "no such rollout is running")
        return {"id": id, "state": "rolled back"}

    @app.get("/admin/fleet", dependencies=[Depends(admin)])
    def fleet(hours: int = 24):
        now, out = int(clock()), []
        with db.connect() as c:
            for s in c.execute(sa.select(sites).order_by(sites.c.tenant, sites.c.id)).mappings().all():
                config, state = newest(c, s["id"]), s["state"] or {}
                bodies = c.scalars(sa.select(reports.c.body).where(reports.c.site == s["id"], reports.c.start > now - hours * 3600)).all()
                out.append(
                    {
                        "site": s["id"],
                        "tenant": s["tenant"],
                        "status": health(s, now),
                        "seen": s["seen"],
                        **{k: state.get(k) for k in ("software", "database", "model_server", "search", "ledger")},
                        "config": {"wanted": config.version, "running": state.get("config_version")},
                        "use": _sum(bodies),
                    }
                )
        return {"sites": out}

    @app.get("/", include_in_schema=False)
    def page():
        """Holds no data itself. It asks for the admin token and reads the fleet with it."""
        rules = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
        return HTMLResponse(PAGE, headers={"Content-Security-Policy": rules, "Referrer-Policy": "no-referrer"})

    @app.get("/healthz")
    def alive():
        return {"ok": True}

    return app


def _sum(bodies: list[dict]) -> dict:
    lines = [x for b in bodies for x in b["lines"]]
    names = ("requests", "prompt_tokens", "completion_tokens", "refused", "invented_citations")
    broken: dict[str, int] = {}
    for x in lines:
        for code, n in x["failures"].items():
            broken[code] = broken.get(code, 0) + n
    slots = [sum(x["seconds"][i] for x in lines) for i in range(len(BUCKETS) + 1)]
    return {n: sum(x[n] for x in lines) for n in names} | {"failures": broken, "p95_seconds_at_most": _percentile(slots, 0.95)}


def _percentile(slots: list[int], p: float) -> int | None:
    """The upper edge of the bucket that holds the percentile. None: no data, or slower than the last edge."""
    need, seen = p * sum(slots), 0
    for limit, n in zip(BUCKETS, slots, strict=False):
        seen += n
        if seen and seen >= need:
            return limit
    return None
