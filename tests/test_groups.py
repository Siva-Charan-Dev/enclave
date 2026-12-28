"""Who may read which document, tested at the search and through the API."""

import pytest
from fakes import FakeModel, call
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from enclave.agents import REFUSAL
from enclave.embed import HashEmbedder, Lazy
from enclave.node.api import create_app
from enclave.node.store import Store
from enclave.search import MODES, Search

SALARY = "The salary of the director is 123456 euros."


class Scores:
    """A reranker that remembers what it was shown."""

    def __init__(self):
        self.shown = []

    def score(self, query, texts):
        self.shown += texts
        return [1.0] * len(texts)


@pytest.fixture
def reranker():
    return Scores()


@pytest.fixture
def search(reranker):
    s = Search(QdrantClient(":memory:"), Lazy(HashEmbedder), lambda: reranker)
    s.add("hr", "salary", "Salaries", SALARY, ["board", "payroll"])
    s.add("hr", "leave", "Leave", "Everybody gets 28 days, whatever the salary.")
    return s


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("groups, allowed", [((), False), (("it",), False), (("payroll",), True), (("it", "board"), True), (("*",), False)])
def test_search_shows_only_what_the_groups_may_read(search, reranker, mode, groups, allowed):
    found = {p.document_id for p in search.find("hr", "salary of the director", 50, mode, groups)}
    assert found == ({"salary", "leave"} if allowed else {"leave"})
    assert allowed or not any("123456" in t for t in reranker.shown)  # it was never even a candidate


@pytest.mark.parametrize("mode", MODES)
def test_many_forbidden_passages_do_not_crowd_out_the_allowed_one(search, mode):
    for i in range(60):
        search.add("hr", f"secret{i}", "Salaries", f"{SALARY} Version {i}.", ["board"])
    assert [p.document_id for p in search.find("hr", "salary of the director", 5, mode)] == ["leave"]


def test_a_passage_without_a_mark_is_shown_to_nobody(search):
    search._db.set_payload("ws_hr", {"text": "x"}, points=models.Filter(must=[]))
    search._db.delete_payload("ws_hr", ["groups"], points=models.Filter(must=[]))
    assert search.find("hr", "salary", 50, "hybrid", ["board", "payroll"]) == []


class Site:
    def __init__(self, config, url, *turns):
        self.store, self.model = Store(url), FakeModel(*(turns or ["ok"]))
        self.http = TestClient(create_app(self.store, Search(QdrantClient(":memory:"), Lazy(HashEmbedder)), self.model.server(), config))
        self.board, self.staff = self.store.create_key("hr", groups=["board", "staff"]), self.store.create_key("hr", groups=["staff"])
        assert self.put(self.board, groups=["board"]).status_code == 200

    def head(self, key, narrow=None):
        return {"Authorization": f"Bearer {key}"} | ({} if narrow is None else {"X-Enclave-Groups": narrow})

    def put(self, key, id="salary", text=SALARY, groups=(), narrow=None):
        return self.http.put(
            f"/v1/documents/{id}", json={"title": "Salaries", "text": text, "groups": list(groups)}, headers=self.head(key, narrow)
        )

    def ask(self, key, narrow=None):
        body = {"model": "agent", "messages": [{"role": "user", "content": "What is the salary of the director?"}]}
        return self.http.post("/v1/chat/completions", json=body, headers=self.head(key, narrow))


@pytest.fixture
def site(config, database):
    return lambda *turns, **change: Site(config.model_copy(update=change), database(), *turns)


@pytest.mark.parametrize("engine", ["loop", "langgraph"])
def test_the_model_never_sees_a_forbidden_document(site, engine):
    """Also not when the model itself searches for it."""
    s = site([call(query="salary director 123456")], REFUSAL, engine=engine)
    assert s.ask(s.staff).json()["enclave"]["refused"]
    assert len(s.model.requests) == 2 and "123456" not in str(s.model.requests).replace("salary director 123456", "")
    s.ask(s.board)
    assert "123456" in str(s.model.requests[-1])


def test_a_program_can_ask_for_one_of_its_users(site):
    s = site(REFUSAL)
    s.ask(s.board, "staff")
    assert "123456" not in str(s.model.requests)
    s.ask(s.board, "")
    assert "123456" not in str(s.model.requests)
    assert s.ask(s.staff, "board").status_code == s.ask(s.staff, "staff,board").status_code == s.ask(s.staff, "*").status_code == 403


def test_a_forbidden_document_can_be_neither_listed_nor_changed(site):
    s = site()
    assert s.http.get("/v1/documents", headers=s.head(s.staff)).json()["data"] == []
    assert len(s.http.get("/v1/documents", headers=s.head(s.board)).json()["data"]) == 1
    assert s.put(s.staff, text="Now mine").status_code == 403
    assert s.http.delete("/v1/documents/salary", headers=s.head(s.staff)).status_code == 403
    assert s.put(s.staff, id="new", groups=["board"]).status_code == 403
    assert s.put(s.staff, id="new", groups=["*"]).status_code == 400


def test_new_groups_count_even_when_the_text_stays(site):
    s = site(REFUSAL)
    assert s.put(s.board, groups=["staff"]).json()["changed"]
    s.ask(s.staff)
    assert "123456" in str(s.model.requests[-1])
    assert s.put(s.board, groups=["board"]).json()["changed"]
    s.ask(s.staff)
    assert "123456" not in str(s.model.requests[-1])


def test_bad_group_names(database):
    with pytest.raises(ValueError):
        Store(database()).create_key("hr", groups=["*"])
