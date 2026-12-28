"""Rollouts across a fleet of simulated sites that speak the real protocol."""

import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from enclave.contract import BUCKETS, Signed, verify
from enclave.control.api import create_app
from enclave.control.rollout import split_waves, too_many

ADMIN = {"Authorization": "Bearer admin-token-for-tests"}


class Site:
    def __init__(self, fleet, name):
        r = fleet.http.post("/admin/sites", json={"id": name, "tenant": "acme", "config": fleet.config.model_dump()}, headers=ADMIN)
        got = fleet.http.post("/v1/enroll", json={"token": r.json()["enrollment_token"]}).json()
        self.fleet, self.name, self.key = fleet, name, got["public_key"]
        self.head = {"Authorization": f"Bearer {got['credential']}", "Content-Type": "application/json"}
        self.config, self.number, self.requests, self.failures, self.online, self.model = None, 0, 10, 0, True, "ok"
        self.bad_with = lambda config: False  # settings that break this site

    def call(self):
        if not self.online:
            return
        self.number += 1
        failed = self.requests if self.config and self.bad_with(self.config) else self.failures
        line = {"model": "small", "kind": "agent", "requests": self.requests, "seconds": [self.requests, *[0] * len(BUCKETS)]}
        body = {
            "software": "0.1.0",
            "config_version": self.config.version if self.config else 0,
            **{"database": "ok", "model_server": self.model, "search": "ok", "ledger": "0" * 64},
            "reports": [
                {
                    "number": self.number,
                    "start": int(self.fleet.now),
                    "lines": [line | {"failures": {"model_failed": failed} if failed else {}}],
                }
            ],
        }
        r = self.fleet.http.post("/v1/sync", content=json.dumps(body), headers=self.head)
        assert r.status_code == 200, r.text
        if new := r.json()["config"]:  # the real check of a site: signature, name and rising version
            self.config = verify(self.key, self.name, body["config_version"], Signed(**new))


class Fleet:
    def __init__(self, config, url, n=10):
        self.now, self.config, self.url, self.sign = 1_800_000_000, config, url, Ed25519PrivateKey.generate()
        self.http = TestClient(create_app(url, self.sign, "admin-token-for-tests", lambda: self.now))
        self.http.post("/admin/tenants", json={"id": "acme", "name": "Acme"}, headers=ADMIN)
        self.sites = [Site(self, f"site-{i}") for i in range(n)]
        self.pass_time(2)

    def pass_time(self, rounds=1, minutes=5):
        for _ in range(rounds):
            self.now += minutes * 60
            for s in self.sites:
                s.call()

    def start(self, change=None, **plan):
        return self.http.post("/admin/rollouts", json={"change": change or {"engine": "langgraph"}, **plan}, headers=ADMIN)

    def rollout(self):
        return self.http.get("/admin/rollouts", headers=ADMIN).json()["rollouts"][0]

    def using(self, engine="langgraph"):
        return [s.name for s in self.sites if s.config.engine == engine]


@pytest.fixture
def fleet(config, database):
    return Fleet(config, database())


def test_waves_grow_until_all_sites_have_the_change(fleet):
    assert fleet.start().status_code == 201
    sizes = []
    for _ in range(40):
        fleet.pass_time()
        sizes.append(len(fleet.using()))
        assert len({s.config.version for s in fleet.sites}) <= 2
    assert sorted(set(sizes)) == [1, 5, 10] and sizes == sorted(sizes)
    assert sizes.count(1) >= 6 and sizes.count(5) >= 6  # half an hour each at least
    assert fleet.rollout()["state"] == "done" and all(s.config.version == 2 for s in fleet.sites)


def test_a_bad_change_stops_at_the_first_site_and_goes_back(fleet):
    for s in fleet.sites:
        s.bad_with = lambda c: c.engine == "langgraph"
    fleet.start()
    reached = set()
    for _ in range(20):
        fleet.pass_time()
        reached |= set(fleet.using())
    r = fleet.rollout()
    assert reached == {"site-0"} and fleet.using() == [] and r["state"] == "rolled back" and "failed at site-0" in r["note"]
    assert fleet.sites[0].config == fleet.config.model_copy(update={"version": 3})  # the old settings under a new number


def test_a_change_that_is_bad_for_one_site_only_goes_back_everywhere(fleet):
    fleet.sites[3].bad_with = lambda c: c.engine == "langgraph"
    fleet.start()
    fleet.pass_time(40)
    assert fleet.using() == [] and "failed at site-3" in fleet.rollout()["note"] and fleet.sites[9].config.version == 1


@pytest.mark.parametrize("trouble", ["offline", "down"])
def test_a_site_that_goes_quiet_or_down_takes_the_change_back(fleet, trouble):
    fleet.start()
    fleet.pass_time(2)
    if trouble == "offline":
        fleet.sites[0].online = False
    else:
        fleet.sites[0].model = "down"
    fleet.pass_time(8)
    assert fleet.rollout()["state"] == "rolled back" and len(fleet.using()) == (1 if trouble == "offline" else 0)
    fleet.sites[0].online = True
    fleet.pass_time(2)
    assert fleet.using() == []


def test_a_short_failure_does_not_end_a_rollout(fleet):
    fleet.start()
    fleet.pass_time(2)
    fleet.sites[0].model = "down"
    fleet.pass_time()
    fleet.sites[0].model = "ok"
    fleet.pass_time(40)
    assert fleet.rollout()["state"] == "done"


def test_quiet_sites_prove_nothing(fleet):
    for s in fleet.sites:
        s.requests = 0
    fleet.start(hours_per_wave=2)
    fleet.pass_time(20)
    assert fleet.using() == ["site-0"] and fleet.rollout()["state"] == "running"
    fleet.pass_time(10)
    assert fleet.using() == [] and "not finished in time" in fleet.rollout()["note"]


def test_the_operator_can_stop_and_nobody_can_interfere(fleet, config):
    id = fleet.start().json()["id"]
    assert fleet.start().status_code == 409
    change = config.model_copy(update={"version": 2}).model_dump()
    assert fleet.http.put("/admin/sites/site-0/config", json=change, headers=ADMIN).status_code == 409
    fleet.pass_time(3)
    assert fleet.http.post(f"/admin/rollouts/{id}/stop", headers=ADMIN).status_code == 200
    assert fleet.http.post(f"/admin/rollouts/{id}/stop", headers=ADMIN).status_code == 404
    fleet.pass_time(2)
    assert fleet.using() == [] and fleet.start().status_code == 201


def test_a_restart_in_the_middle_changes_nothing(config, database, tmp_path):
    url = database()
    fleet = Fleet(config, f"sqlite:///{(tmp_path / 'c.sqlite3').as_posix()}" if url == "sqlite://" else url)
    fleet.start()
    for _ in range(40):
        fleet.http = TestClient(create_app(fleet.url, fleet.sign, "admin-token-for-tests", lambda: fleet.now))
        fleet.pass_time()
    assert fleet.rollout()["state"] == "done"


@pytest.mark.parametrize(
    "plan, status",
    [
        ({"change": {"default_model": "unknown"}}, 409),
        ({"change": {"version": 7}}, 422),
        ({"change": {"nonsense": 1}}, 422),
        ({"sites": ["nowhere"]}, 409),
        ({"waves": [50, 10, 100]}, 422),
        ({"waves": [10, 50]}, 422),
    ],
)
def test_a_wrong_plan_reaches_no_site(fleet, plan, status):
    assert fleet.start(**plan).status_code == status
    fleet.pass_time(3)
    assert all(s.config.version == 1 for s in fleet.sites)


def test_a_sick_fleet_is_refused(fleet):
    fleet.sites[4].model = "down"
    fleet.pass_time()
    assert "site-4" in fleet.start(sites=["site-4"]).json()["detail"]
    fleet.start()  # without a list, only the healthy sites take part
    assert len(fleet.rollout()["sites"]) == 9


def test_the_page_holds_no_data(fleet):
    r = fleet.http.get("/")
    assert r.status_code == 200 and "site-0" not in r.text and "connect-src 'self'" in r.headers["content-security-policy"]


def test_strangers_cannot_roll_out(fleet):
    assert fleet.http.post("/admin/rollouts", json={"change": {"engine": "loop"}}).status_code == 401
    assert fleet.http.get("/admin/rollouts").status_code == 401


def test_bad_luck_is_not_taken_for_a_bad_change():
    assert not too_many(2, 2, 0.05) and not too_many(3, 30, 0.05) and not too_many(5, 100, 0.05)
    assert too_many(3, 3, 0.05) and too_many(20, 100, 0.05)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 101])
def test_waves_cover_every_site_once(n):
    names = [str(i) for i in range(n)]
    waves = split_waves(names, [10, 50, 100])
    assert [s for w in waves for s in w] == names and all(waves)
