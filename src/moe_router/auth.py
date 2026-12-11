"""API keys (`Authorization: Bearer <key>`): `keys` = the router issues and checks them (only hashes stored);
`trusted` = a gateway checks them and each new key becomes its own user, so the router must be reachable
only through that gateway (anyone else could make up keys)."""
from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

KEY_PREFIX = "mr-"
PREFIX_LENGTH = len(KEY_PREFIX) + 8
TRUSTED_USER = "key-"
TRUSTED_PREFIX = "sha256:"
CACHE_MAX = 10_000                      # cached keys; beyond it the expired ones are dropped


@dataclass(frozen=True)
class Principal:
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
    """(user name, shown prefix) of a trusted key, both derived from its hash: the key itself is never stored."""
    return TRUSTED_USER + key_hash[:16], TRUSTED_PREFIX + key_hash[:8]


async def register_in_database(key_hash: str) -> Principal | None:
    """Trusted mode: the key's user, created on first use; None only for a revoked key."""
    from database import ApiKeyRepository, get_session

    user_name, prefix = trusted_names(key_hash)
    async with get_session() as session:
        found = await ApiKeyRepository(session).authenticate_or_register(key_hash, user_name, prefix)
    if found is None:
        return None
    key, user = found
    return Principal(user.id, user.name, key.id)


class KeyStore:
    """Key -> Principal with a TTL cache of valid keys. Unknown keys aren't cached, so a new key works at once.
    Keys not starting with `prefix` are refused without a lookup ("" = any key)."""

    def __init__(self, cache_seconds: float, lookup: Callable[[str], Awaitable[Principal | None]] = lookup_in_database,
                 clock: Callable[[], float] = time.monotonic, prefix: str = KEY_PREFIX):
        self._ttl, self._lookup, self._clock, self._prefix = cache_seconds, lookup, clock, prefix
        self._cache: dict[str, tuple[Principal, float]] = {}

    @classmethod
    def for_mode(cls, auth: str, cache_seconds: float) -> KeyStore | None:
        """None when auth is off."""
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
