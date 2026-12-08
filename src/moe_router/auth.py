"""
moe_router/auth.py -- API keys: the user's identity. Every /v1 request sends
`Authorization: Bearer <key>` (what any OpenAI client sends as its api_key).

MOE_ROUTER_AUTH=keys: the router issues the keys (`moe-router keys create USER`) and checks them.

    key = "mr-" + 43 URL-safe characters (256 random bits), shown once at creation
    database: SHA-256 of the key + its first 11 characters (`prefix`, for lists and revoking)

MOE_ROUTER_AUTH=trusted: the keys are issued and checked in front of the router (the OpenShift
gateway), so whatever key arrives is valid. The first request with a key makes its user
("key-" + the start of its SHA-256) and the key; from then on the same key = the same user, its
conversations. Only the hash is stored, the prefix shown is the hash's, so the key never is. A
new key is a new user: its old conversations stay with the old key. `keys revoke` still refuses
a key here, `users delete` forgets a user. The router must only be reachable through the gateway
(a NetworkPolicy): anyone who reaches it directly can make up keys.

A key found valid is remembered for MOE_ROUTER_KEY_CACHE_SECONDS, so most requests don't touch
the database; revoking a key therefore takes effect within that time.
"""
from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

KEY_PREFIX = "mr-"
PREFIX_LENGTH = len(KEY_PREFIX) + 8
TRUSTED_USER = "key-"                   # + the first 16 hex digits of the key's hash
TRUSTED_PREFIX = "sha256:"              # + the first 8: what `keys list` shows of a trusted key
CACHE_MAX = 10_000                      # cached keys; beyond it the expired ones are dropped


@dataclass(frozen=True)
class Principal:
    """Who sent the request."""

    user_id: uuid.UUID
    user: str
    key_id: uuid.UUID


def new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def key_prefix(key: str) -> str:
    return key[:PREFIX_LENGTH]


def bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return token.strip() or None


async def lookup_in_database(key_hash: str) -> Principal | None:
    from database import ApiKeyRepository, get_session

    async with get_session() as session:
        found = await ApiKeyRepository(session).authenticate(key_hash)
    if found is None:
        return None
    key, user = found
    return Principal(user.id, user.name, key.id)


def trusted_names(key_hash: str) -> tuple[str, str]:
    """(user name, shown prefix) of a key issued elsewhere: both from its hash."""
    return TRUSTED_USER + key_hash[:16], TRUSTED_PREFIX + key_hash[:8]


async def register_in_database(key_hash: str) -> Principal | None:
    """MOE_ROUTER_AUTH=trusted: the key's user, made the first time; None only for a revoked key."""
    from database import ApiKeyRepository, get_session

    user_name, prefix = trusted_names(key_hash)
    async with get_session() as session:
        found = await ApiKeyRepository(session).authenticate_or_register(key_hash, user_name, prefix)
    if found is None:
        return None
    key, user = found
    return Principal(user.id, user.name, key.id)


class KeyStore:
    """Key -> Principal, through a cache of the keys found valid. Unknown keys are not cached:
    each one costs a lookup (by a unique index), and a key created a second ago works at once.
    `prefix`: keys not starting with it are refused without a lookup ("" = any key)."""

    def __init__(self, cache_seconds: float, lookup: Callable[[str], Awaitable[Principal | None]] = lookup_in_database,
                 clock: Callable[[], float] = time.monotonic, prefix: str = KEY_PREFIX):
        self._ttl, self._lookup, self._clock, self._prefix = cache_seconds, lookup, clock, prefix
        self._cache: dict[str, tuple[Principal, float]] = {}

    @classmethod
    def for_mode(cls, auth: str, cache_seconds: float) -> KeyStore | None:
        """The store of MOE_ROUTER_AUTH: none -> None (no keys), keys, trusted."""
        if auth == "keys":
            return cls(cache_seconds)
        if auth == "trusted":
            return cls(cache_seconds, register_in_database, prefix="")
        return None

    async def authenticate(self, key: str) -> Principal | None:
        if not key or not key.startswith(self._prefix):
            return None
        digest = hash_key(key)
        now = self._clock()
        hit = self._cache.get(digest)
        if hit is not None and hit[1] > now:
            return hit[0]
        principal = await self._lookup(digest)
        if principal is None:
            self._cache.pop(digest, None)
        elif self._ttl > 0:
            if len(self._cache) >= CACHE_MAX:
                self._cache = {d: hit for d, hit in self._cache.items() if hit[1] > now}
            self._cache[digest] = (principal, now + self._ttl)
        return principal
