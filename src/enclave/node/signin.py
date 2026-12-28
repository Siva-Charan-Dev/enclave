"""Sign-in with the client's own identity provider (OpenID Connect), next to API keys.

A person's program sends the token it got from Keycloak, Entra ID, Okta or another provider. The token says which workspace and which
groups. So rights are managed where the client manages them anyway, and a person who leaves loses access when the token runs out.
"""

import re
from dataclasses import dataclass

import jwt

from .store import GROUP, Caller

ALGORITHMS = ["RS256", "ES256", "EdDSA"]  # fixed here. Taking the algorithm from the token is a classic hole


class Unreachable(Exception):
    """The identity provider does not answer."""


@dataclass
class SignIn:
    issuer: str
    audience: str
    jwks_url: str  # has to be reachable from inside the client's network
    workspace_claim: str = "workspace"
    groups_claim: str = "groups"

    def __post_init__(self):
        self._keys = jwt.PyJWKClient(self.jwks_url, timeout=5)  # keeps the keys for five minutes, and limits how often it asks

    def caller(self, token: str) -> Caller | None:
        """None if anything about the token is wrong. What exactly is not told to the outside."""
        try:
            key = self._keys.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                key.key,
                algorithms=ALGORITHMS,
                audience=self.audience,
                issuer=self.issuer,
                leeway=30,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except jwt.PyJWKClientConnectionError as e:
            raise Unreachable from e
        except (jwt.PyJWTError, ValueError):
            return None
        workspace, groups = claims.get(self.workspace_claim), claims.get(self.groups_claim, [])
        if not isinstance(workspace, str) or not re.fullmatch(GROUP, workspace):
            return None
        groups = groups if isinstance(groups, list) else []
        return Caller(workspace, frozenset(g for g in groups if isinstance(g, str) and re.fullmatch(GROUP, g)))
