import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from qdrant_client import QdrantClient

from enclave.embed import HashEmbedder, Lazy, terms
from enclave.search import MODES, Search, fuse, split


@pytest.fixture
def search():
    s = Search(QdrantClient(":memory:"), Lazy(HashEmbedder))
    s.add("hr", "leave", "Leave policy", "Every employee gets 28 days of annual leave.\n\nUnused days expire in March.")
    s.add("hr", "travel", "Travel policy", "Book trains instead of flights under 500 km. Error code TX-4471 means the card was declined.")
    s.add("legal", "nda", "NDA", "The secret merger is called Falcon.")
    return s


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_right_document(search, mode):
    assert search.find("hr", "how many days of annual leave", mode=mode)[0].document_id == "leave"


def test_words_find_exact_codes(search):
    assert search.find("hr", "TX-4471", mode="bm25")[0].document_id == "travel"


@pytest.mark.parametrize("mode", MODES)
def test_a_workspace_never_sees_another(search, mode):
    assert all(p.document_id != "nda" for p in search.find("hr", "secret merger Falcon", k=50, mode=mode))
    assert search.find("empty", "Falcon", mode=mode) == []


def test_replacing_and_removing(search):
    search.add("hr", "leave", "Leave policy", "Every employee gets 30 days of annual leave.")
    texts = [p.text for p in search.find("hr", "annual leave days", k=50)]
    assert any("30 days" in t for t in texts) and not any("28 days" in t for t in texts)
    search.remove("hr", "leave")
    assert all(p.document_id != "leave" for p in search.find("hr", "annual leave days", k=50))


def test_searches_do_not_wait_for_each_other_on_a_real_server():
    """Two searches meet inside the client. If one had to wait for the other, the barrier would break."""
    both = threading.Barrier(2, timeout=5)

    class Server:
        _client = object()

        def collection_exists(self, name):
            both.wait()
            return False

    s = Search(Server(), Lazy(HashEmbedder))
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda q: s.find("hr", q), "ab")) == [[], []]


def test_reranker_has_the_last_word():
    class Longest:
        def score(self, query, texts):
            return [len(t) for t in texts]

    s = Search(QdrantClient(":memory:"), Lazy(HashEmbedder), lambda: Longest())
    s.add("a", "short", "x", "apple")
    s.add("a", "long", "x", "apple and many other words that do not matter")
    assert [p.document_id for p in s.find("a", "apple")] == ["long", "short"]


def test_fusion_prefers_what_both_agree_on():
    assert [k for k, _ in fuse(["a", "b", "c"], ["d", "b", "e"])][0] == "b"
    assert fuse([], []) == []


def test_split_keeps_every_word_and_the_size():
    text = "\n\n".join(" ".join(f"w{i}_{j}" for j in range(n)) for i, n in enumerate((50, 400, 10, 170, 180)))
    parts = split(text)
    assert all(len(p.split()) <= 180 for p in parts) and {w for p in parts for w in p.split()} == set(text.split())
    assert split("") == [] and split(" \n\n ") == []


@pytest.mark.parametrize("name", ["", "../x", "A", "a b", "x" * 80])
def test_bad_workspace_names(search, name):
    with pytest.raises(ValueError):
        search.find(name, "x")


def test_plurals_match():
    assert terms("invoices policies") == terms("invoice policy") and terms("status analysis") != terms("statu analysi")
