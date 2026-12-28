"""How many answers may be in the making at once: per process, or shared by all processes of a site through Redis."""

import logging
import secrets

import redis.asyncio as redis

log = logging.getLogger("enclave.limits")
LEASE = 900  # seconds. If a server dies, its slots are free again after this time
# One script, so that counting and taking cannot be torn apart by another server. The clock is that of Redis, not of the servers.
TAKE = """
local now = tonumber(redis.call('TIME')[1])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[2])
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return 1
"""


class Slots:
    """For one process."""

    def __init__(self):
        self._mine: set[str] = set()

    async def take(self, limit: int) -> str | None:
        if len(self._mine) >= limit:
            return None
        self._mine.add(slot := secrets.token_hex(8))
        return slot

    async def give_back(self, slot: str) -> None:
        self._mine.discard(slot)

    async def close(self) -> None:
        pass


class SharedSlots(Slots):
    """For all processes. If Redis is away, each process counts for itself: a looser limit is better than no service."""

    def __init__(self, client: redis.Redis, name: str = "enclave:slots"):
        super().__init__()
        self._redis, self._name = client, name

    async def take(self, limit: int) -> str | None:
        slot = secrets.token_hex(8)
        try:
            return slot if await self._redis.eval(TAKE, 1, self._name, limit, slot, LEASE) else None
        except (redis.RedisError, OSError) as e:
            log.warning("Redis is away (%s), so each server counts for itself", type(e).__name__)
            return await super().take(limit)

    async def give_back(self, slot: str) -> None:
        if slot in self._mine:
            return await super().give_back(slot)
        try:
            await self._redis.zrem(self._name, slot)
        except (redis.RedisError, OSError):
            pass  # the lease runs out by itself

    async def close(self) -> None:
        await self._redis.aclose()


def connect(url: str) -> SharedSlots:
    return SharedSlots(redis.from_url(url, socket_timeout=2, socket_connect_timeout=2))
