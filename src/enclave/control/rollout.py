"""Rolls new settings out in waves and takes them back when sites get worse.

A rollout moves on only if every site of the wave runs the new settings, is healthy, and has served enough requests.
It goes back if a site stays unhealthy, if its failure rate is above the limit beyond doubt, or if the time is up.
Nothing here needs a scheduler: the state is checked whenever a site calls or an operator looks.
"""

import math
import secrets
from typing import Annotated

import sqlalchemy as sa
from pydantic import BaseModel, Field, field_validator

from ..contract import SiteConfig

SILENT = 600  # seconds without a call until a site counts as silent
GRACE = 600  # how long a site may stay unhealthy, so that one lost call does not end a rollout


class NewRollout(BaseModel):
    change: dict = Field(min_length=1)  # some fields of SiteConfig
    sites: list[str] = Field([], max_length=10_000)  # in this order; empty: all that are running
    waves: list[Annotated[int, Field(ge=1, le=100)]] = Field([10, 50, 100], min_length=1, max_length=20)  # percent, summed up
    soak_minutes: int = Field(30, ge=0, le=10_080)
    min_requests: int = Field(20, ge=0)  # per wave: a quiet site proves nothing
    max_failure_rate: float = Field(0.05, gt=0, lt=1)
    hours_per_wave: float = Field(24, gt=0, le=720)

    @field_validator("change")
    @classmethod
    def _fields(cls, v):
        if unknown := set(v) - (set(SiteConfig.model_fields) - {"version"}):
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        return v

    @field_validator("waves")
    @classmethod
    def _rising(cls, v):
        if v != sorted(set(v)) or v[-1] != 100:
            raise ValueError("waves have to rise and end with 100")
        return v


def tables(meta: sa.MetaData) -> tuple[sa.Table, sa.Table]:
    rollouts = sa.Table(
        "rollouts",
        meta,
        sa.Column("id", sa.String(20), primary_key=True),
        sa.Column("made", sa.BigInteger, nullable=False),
        sa.Column("plan", sa.JSON, nullable=False),
        sa.Column("state", sa.String(20), nullable=False),  # running, done or rolled back
        sa.Column("wave", sa.Integer, nullable=False),
        sa.Column("wave_since", sa.BigInteger, nullable=False),
        sa.Column("checked", sa.BigInteger),
        sa.Column("note", sa.Text, nullable=False),
    )
    # One at a time: with two changes on the way, nobody could tell which one did the damage.
    only = rollouts.c.state == "running"
    sa.Index("one_running_rollout", rollouts.c.state, unique=True, sqlite_where=only, postgresql_where=only)
    members = sa.Table(
        "rollout_sites",
        meta,
        sa.Column("rollout", sa.ForeignKey("rollouts.id"), primary_key=True),
        sa.Column("site", sa.ForeignKey("sites.id"), primary_key=True),
        sa.Column("wave", sa.Integer, nullable=False),
        sa.Column("version", sa.Integer),  # of the new settings, once they are offered
        sa.Column("before", sa.JSON),
        sa.Column("since", sa.BigInteger),  # when the site was first seen running them
        sa.Column("sick_since", sa.BigInteger),
    )
    return rollouts, members


def health(site, now: int) -> str:
    if not site["seen"]:
        return "never seen"
    if now - site["seen"] > SILENT:
        return "silent"
    return "down" if "down" in (site["state"] or {}).values() else "ok"


def split_waves(sites: list[str], waves: list[int]) -> list[list[str]]:
    """At least one site per wave while there are sites left."""
    out, done = [], 0
    for percent in waves:
        until = min(len(sites), max(done + 1, math.ceil(len(sites) * percent / 100)))
        if until > done:
            out.append(sites[done:until])
        done = until
    return out


def too_many(failed: int, total: int, limit: float) -> bool:
    """True only if the lower end of the 95% interval (Wilson) is above the limit: two failures in ten can be bad luck."""
    if failed < 3:
        return False
    z, p = 1.96, failed / total
    low = (p + z * z / (2 * total) - z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / (1 + z * z / total)
    return low > limit


class Rollouts:
    """`newest(c, site)` reads and `add(c, site, version, config)` writes the settings of a site."""

    def __init__(self, db: sa.Engine, meta: sa.MetaData, newest, add, clock):
        self.db, self.newest, self.add, self.clock = db, newest, add, clock
        self.sites, self.reports = meta.tables["sites"], meta.tables["reports"]
        self.rollouts, self.members = meta.tables["rollouts"], meta.tables["rollout_sites"]

    def start(self, plan: NewRollout) -> str:
        """Checks the change at every site before the first one gets it. Raises ValueError with the reason."""
        now, id = int(self.clock()), secrets.token_hex(5)
        with self.db.begin() as c:
            known = {s["id"]: s for s in c.execute(sa.select(self.sites).order_by(self.sites.c.id)).mappings()}
            names = list(dict.fromkeys(plan.sites)) or [n for n, s in known.items() if health(s, now) == "ok"]
            if missing := [n for n in names if n not in known]:
                raise ValueError(f"no such site: {missing[0]}")
            if sick := [n for n in names if health(known[n], now) != "ok"]:
                raise ValueError(f"not healthy before the start: {', '.join(sick[:5])}")
            if not names:
                raise ValueError("no site is running")
            for n in names:
                try:
                    _merged(self.newest(c, n), plan.change)
                except ValueError as e:
                    raise ValueError(f"the change does not fit {n}: {e.errors()[0]['msg']}") from None
            try:
                c.execute(
                    self.rollouts.insert().values(
                        id=id, made=now, plan=plan.model_dump(), state="running", wave=0, wave_since=now, note="wave 1 started"
                    )
                )
            except sa.exc.IntegrityError:
                raise ValueError("another rollout is running") from None
            waves = split_waves(names, plan.waves)
            c.execute(self.members.insert(), [{"rollout": id, "site": s, "wave": i} for i, wave in enumerate(waves) for s in wave])
            self._offer(c, id, 0, plan.change)
        return id

    def tick(self) -> None:
        now = int(self.clock())
        with self.db.begin() as c:  # the update locks the row, so two copies of the control plane never act at the same time
            r = c.execute(
                self.rollouts.update().where(self.rollouts.c.state == "running").values(checked=now).returning(*self.rollouts.c)
            ).mappings()
            if r := r.first():
                self._check(c, r, NewRollout.model_validate(r["plan"]), now)

    def _check(self, c, r, plan: NewRollout, now: int) -> None:
        m, served, ready = self.members, 0, True
        joined = sa.select(m, self.sites.c.seen, self.sites.c.state).join(self.sites, self.sites.c.id == m.c.site)
        for s in c.execute(joined.where(m.c.rollout == r["id"], m.c.version.is_not(None)).order_by(m.c.site)).mappings().all():
            mine, status, new = sa.and_(m.c.rollout == r["id"], m.c.site == s["site"]), health(s, now), {}
            running = (s["state"] or {}).get("config_version") == s["version"]
            if running and s["since"] is None:
                new["since"] = now
            if (status == "ok") != (s["sick_since"] is None):
                new["sick_since"] = None if status == "ok" else now
            if new:
                c.execute(m.update().where(mine).values(**new))
            s = {**s, **new}
            if s["sick_since"] is not None and now - s["sick_since"] >= GRACE:
                return self._back(c, r, f"{s['site']} is {status}")
            total, failed = self._traffic(c, s["site"], s["since"]) if s["since"] is not None else (0, 0)
            if too_many(failed, total, plan.max_failure_rate):  # sites of earlier waves count too
                return self._back(c, r, f"{failed} of {total} requests failed at {s['site']}")
            if s["wave"] == r["wave"]:
                served += total
                ready = ready and running and status == "ok" and now - s["since"] >= plan.soak_minutes * 60
        if ready and served >= plan.min_requests:
            last = c.scalar(sa.select(sa.func.max(m.c.wave)).where(m.c.rollout == r["id"]))
            if r["wave"] == last:
                return self._set(c, r, state="done", note="all sites run the new settings")
            self._set(c, r, wave=r["wave"] + 1, wave_since=now, note=f"wave {r['wave'] + 2} started")
            self._offer(c, r["id"], r["wave"] + 1, plan.change)
        elif now - r["wave_since"] > plan.hours_per_wave * 3600:
            self._back(c, r, f"wave {r['wave'] + 1} was not finished in time")

    def _traffic(self, c, site: str, since: int) -> tuple[int, int]:
        bodies = c.scalars(sa.select(self.reports.c.body).where(self.reports.c.site == site, self.reports.c.start >= since))
        lines = [x for b in bodies for x in b["lines"]]
        failed = sum(n for x in lines for code, n in x["failures"].items() if code != "cancelled")  # there the caller hung up
        return sum(x["requests"] for x in lines), failed

    def _offer(self, c, id: str, wave: int, change: dict) -> None:
        m = self.members
        for site in c.scalars(sa.select(m.c.site).where(m.c.rollout == id, m.c.wave == wave).order_by(m.c.site)).all():
            old = self.newest(c, site)
            self.add(c, site, old.version + 1, _merged(old, change))
            c.execute(m.update().where(m.c.rollout == id, m.c.site == site).values(version=old.version + 1, before=old.model_dump()))

    def _back(self, c, r, why: str) -> None:
        """The old settings go out as a new version, because sites refuse to go down in version."""
        m = self.members
        for s in c.execute(sa.select(m).where(m.c.rollout == r["id"], m.c.version.is_not(None)).order_by(m.c.site)).mappings().all():
            self.add(c, s["site"], s["version"] + 1, SiteConfig.model_validate(s["before"]))
        self._set(c, r, state="rolled back", note=why)

    def _set(self, c, r, **values) -> None:
        c.execute(self.rollouts.update().where(self.rollouts.c.id == r["id"]).values(**values))

    def stop(self, id: str) -> bool:
        with self.db.begin() as c:
            t = self.rollouts
            r = c.execute(t.update().where(t.c.id == id, t.c.state == "running").values(checked=int(self.clock())).returning(*t.c))
            if not (r := r.mappings().first()):
                return False
            self._back(c, r, "stopped by the operator")
            return True

    def busy(self, c, site: str) -> bool:
        m, t = self.members, self.rollouts
        return bool(c.scalar(sa.select(m.c.site).join(t, t.c.id == m.c.rollout).where(m.c.site == site, t.c.state == "running")))

    def list(self, last: int = 20) -> list[dict]:
        with self.db.connect() as c:
            out = [dict(r) for r in c.execute(sa.select(self.rollouts).order_by(self.rollouts.c.made.desc()).limit(last)).mappings()]
            for r in out:
                m = self.members
                rows = c.execute(sa.select(m).where(m.c.rollout == r["id"]).order_by(m.c.wave, m.c.site)).mappings()
                r["sites"] = [
                    {
                        "site": s["site"],
                        "wave": s["wave"] + 1,
                        "state": "waiting" if s["version"] is None else "offered" if s["since"] is None else "running",
                    }
                    for s in rows
                ]
        return out


def _merged(old: SiteConfig, change: dict) -> SiteConfig:
    return SiteConfig.model_validate(old.model_dump() | change)
