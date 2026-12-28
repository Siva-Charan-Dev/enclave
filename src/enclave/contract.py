"""Everything that crosses the border between a client's site and the control plane. If it is not in this file, it does not cross.

Upward go only counts and states: no field can hold free text. Downward goes one signed settings file, which the site checks
before it uses it. The site always makes the call; the control plane cannot reach in.
"""

import base64
import hashlib
from typing import Annotated, Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ModelName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$")]
Hash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(ge=0, le=10**15)]
Failure = Literal["model_unreachable", "model_timeout", "model_failed", "model_rejected", "search_failed", "cancelled", "internal"]
State = Literal["ok", "down"]
BUCKETS = (1, 2, 5, 10, 30, 60)  # seconds; one more bucket holds everything slower


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SiteConfig(Strict):
    """What the control plane may decide for a site. Keys, documents and the address of the model server stay the client's business."""

    version: int = Field(0, ge=0)
    models: list[ModelName] = Field(min_length=1, max_length=50)
    default_model: ModelName
    engine: Literal["loop", "langgraph"] = "loop"
    search: Literal["bm25", "dense", "hybrid", "rerank"] = "rerank"
    search_first: bool = True
    check: bool = False  # refuse early when the passages do not hold the answer
    passages: int = Field(5, ge=1, le=20)
    max_steps: int = Field(4, ge=1, le=10)
    max_parallel: int = Field(8, ge=1, le=1000)
    daily_tokens: int = Field(2_000_000, ge=0)  # per workspace

    @model_validator(mode="after")
    def _known(self):
        if self.default_model not in self.models:
            raise ValueError("default_model has to be one of models")
        return self


class Line(Strict):
    """Use of one model in one time slot, summed over all workspaces of the site."""

    model: ModelName
    kind: Literal["chat", "agent"]
    requests: Count = 0
    prompt_tokens: Count = 0
    completion_tokens: Count = 0
    refused: Count = 0
    invented_citations: Count = 0
    seconds: list[Count] = Field(min_length=len(BUCKETS) + 1, max_length=len(BUCKETS) + 1)
    failures: dict[Failure, Count] = {}


class Report(Strict):
    number: int = Field(ge=1)  # counts up per site; a report that arrives twice is stored once
    start: int = Field(ge=0)
    lines: list[Line] = Field(max_length=200)


class SyncRequest(Strict):
    software: Annotated[str, StringConstraints(pattern=r"^\d+\.\d+\.\d+$")]
    config_version: int = Field(ge=0)
    database: State
    model_server: State
    search: State
    ledger: Hash  # head of the site's ledger before this message; see Store.check_ledger
    reports: list[Report] = Field(max_length=100)


class Signed(Strict):
    payload: str  # base64 of the exact bytes that were signed
    signature: str


class SyncResponse(Strict):
    stored: list[int]  # numbers of the reports that arrived
    config: Signed | None = None  # only when the site has another version


class EnrollRequest(Strict):
    token: str = Field(max_length=300)


class EnrollResponse(Strict):
    site: str
    credential: str
    public_key: str


class SignedConfig(Strict):
    """The signature covers the site too, so settings made for one site are worthless at another."""

    site: str
    config: SiteConfig


class Rejected(Exception):
    pass


def sign(key: Ed25519PrivateKey, site: str, config: SiteConfig) -> Signed:
    raw = SignedConfig(site=site, config=config).model_dump_json().encode()
    return Signed(payload=base64.b64encode(raw).decode(), signature=base64.b64encode(key.sign(raw)).decode())


def verify(public_key: str, site: str, current: int, signed: Signed) -> SiteConfig:
    """Accepts settings only if the known key signed them, for this site, and they are newer than the ones in use."""
    try:
        raw = base64.b64decode(signed.payload, validate=True)
        Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key)).verify(base64.b64decode(signed.signature, validate=True), raw)
        got = SignedConfig.model_validate_json(raw)
    except (InvalidSignature, ValueError) as e:
        raise Rejected("the signature or the format is wrong") from e
    if got.site != site:
        raise Rejected("the settings belong to another site")
    if got.config.version <= current:
        raise Rejected("the settings are older than the ones in use")
    return got.config


def fingerprint(public_key: str) -> str:
    return hashlib.sha256(base64.b64decode(public_key)).hexdigest()[:32]


def digest(secret: str) -> str:
    """For keys and tokens. They are long and random, so a plain hash is enough; a slow password hash is not needed."""
    return hashlib.sha256(secret.encode()).hexdigest()
