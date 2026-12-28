"""Sign-in with an identity provider, with really signed tokens."""

import base64
import hmac
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fakes import FakeModel
from fastapi.testclient import TestClient
from jwt.algorithms import ECAlgorithm, RSAAlgorithm
from qdrant_client import QdrantClient

from enclave.embed import HashEmbedder, Lazy
from enclave.node.api import create_app
from enclave.node.signin import SignIn
from enclave.node.store import Store
from enclave.search import Search

RSA, OTHER, EC = rsa.generate_private_key(65537, 2048), rsa.generate_private_key(65537, 2048), ec.generate_private_key(ec.SECP256R1())


@pytest.fixture(scope="module")
def provider():
    keys = [
        json.loads(RSAAlgorithm.to_jwk(RSA.public_key())) | {"kid": "r", "use": "sig"},
        json.loads(ECAlgorithm.to_jwk(EC.public_key())) | {"kid": "e", "use": "sig"},
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.asked += 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"keys": keys}).encode())

        def log_message(self, *_):
            pass

    s = HTTPServer(("127.0.0.1", 0), Handler)
    s.asked = 0
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


@pytest.fixture
def http(provider, config, database):
    signin = SignIn("https://login.acme.example", "enclave", f"http://127.0.0.1:{provider.server_port}/keys")
    search, store = Search(QdrantClient(":memory:"), Lazy(HashEmbedder)), Store(database())
    client = TestClient(create_app(store, search, FakeModel("ok").server(), config, signin=signin))
    client.key = store.create_key("hr", groups=["board"])
    head = {"Authorization": f"Bearer {client.key}"}
    client.put("/v1/documents/salary", json={"title": "Salaries", "text": "123456", "groups": ["board"]}, headers=head)
    client.put("/v1/documents/leave", json={"title": "Leave", "text": "28 days"}, headers=head)
    return client


def token(key=RSA, kid="r", alg="RS256", drop=(), **claims):
    now = int(time.time())
    body = {"iss": "https://login.acme.example", "aud": "enclave", "sub": "u1", "exp": now + 300, "workspace": "hr", "groups": []} | claims
    return jwt.encode({k: v for k, v in body.items() if k not in drop}, key, alg, {"kid": kid})


def documents(http, key, **head):
    r = http.get("/v1/documents", headers={"Authorization": f"Bearer {key}", **head})
    return [d["id"] for d in r.json()["data"]] if r.status_code == 200 else r.status_code


def test_groups_of_the_token_decide_what_a_person_sees(http):
    assert documents(http, token()) == ["leave"]
    assert documents(http, token(groups=["board", "Some Group With Spaces"])) == ["leave", "salary"]
    assert documents(http, token(EC, "e", "ES256", groups=["board"])) == ["leave", "salary"]
    assert documents(http, token(workspace="legal", groups=["board"])) == []
    assert documents(http, token(groups=["board"]), **{"X-Enclave-Groups": ""}) == ["leave"]
    assert documents(http, http.key) == ["leave", "salary"]  # API keys still work


def signed_with_the_public_key():
    """The classic attack: the public key is no secret, so it must not work as a password. Made by hand, as the library refuses."""
    pem = RSA.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    head = base64.urlsafe_b64encode(b'{"alg":"HS256","kid":"r","typ":"JWT"}').rstrip(b"=")
    signed = head + b"." + token().split(".")[1].encode()
    return (signed + b"." + base64.urlsafe_b64encode(hmac.digest(pem, signed, "sha256")).rstrip(b"=")).decode()


BAD = {
    "another key": lambda: token(OTHER),
    "unknown key id": lambda: token(kid="x"),
    "too old": lambda: token(exp=int(time.time()) - 60),
    "for another program": lambda: token(aud="payroll"),
    "from another provider": lambda: token(iss="https://evil.example"),
    "without an end": lambda: token(drop=["exp"]),
    "without a workspace": lambda: token(drop=["workspace"]),
    "with a strange workspace": lambda: token(workspace="../hr"),
    "with a list as workspace": lambda: token(workspace=["hr"]),
    "not signed": lambda: token(None, alg="none"),
    "signed with the public key as password": signed_with_the_public_key,
    "changed": lambda: token()[:-6] + "AAAAAA",
    "not a token": lambda: "abc",
}


@pytest.mark.parametrize("what", BAD)
def test_bad_tokens_are_refused(http, what):
    assert documents(http, BAD[what]()) == 401


def test_made_up_key_ids_do_not_flood_the_provider(http, provider):
    documents(http, token())
    before = provider.asked
    for i in range(20):
        assert documents(http, token(kid=f"x{i}")) == 401
    assert provider.asked - before <= 1


def test_a_provider_that_is_down_is_no_reason_to_let_anybody_in(config, database):
    signin = SignIn("https://login.acme.example", "enclave", "http://127.0.0.1:9/keys")
    search = Search(QdrantClient(":memory:"), Lazy(HashEmbedder))
    client = TestClient(create_app(Store(database()), search, FakeModel("ok").server(), config, signin=signin))
    assert documents(client, token()) == 503


def test_without_a_provider_tokens_mean_nothing(config, database):
    search = Search(QdrantClient(":memory:"), Lazy(HashEmbedder))
    assert documents(TestClient(create_app(Store(database()), search, FakeModel("ok").server(), config)), token()) == 401
