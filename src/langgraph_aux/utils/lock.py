from functools import wraps

from typing import Union

import inspect
import asyncio
import hashlib
import os

resource_type = Union[str, int]


def _resource_to_advisory_key(resource: resource_type) -> int:
    if isinstance(resource, int):
        return resource
    digest = hashlib.sha256(str(resource).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


class AsyncResourceLock():
    def __init__(self):
        self.lock_pool = dict[resource_type, asyncio.Lock]()
        self._lock_pool_guard = asyncio.Lock()
        self._pool = None
        self._pool_open_lock = asyncio.Lock()

    async def _ensure_pool(self):
        if self._pool is not None:
            return
        postgres_uri = os.getenv("POSTGRES_URI")
        if not postgres_uri:
            return
        async with self._pool_open_lock:
            if self._pool is None:
                from psycopg_pool import AsyncConnectionPool

                pool = AsyncConnectionPool(postgres_uri, min_size=1, max_size=3, open=False)
                await pool.open()
                self._pool = pool

    def async_resource_lock(self, resource: resource_type):
        def async_resource_lock_decorator(func):
            if not inspect.iscoroutinefunction(func):
                raise Exception(f"Function {func} must be async.")
            @wraps(func)
            async def wrapper(*args, **kwargs):
                await self._ensure_pool()
                async with self._lock_pool_guard:
                    lock = self.lock_pool.setdefault(resource, asyncio.Lock())
                acquired = False
                try:
                    await lock.acquire()
                    acquired = True
                    if self._pool is not None:
                        key = _resource_to_advisory_key(resource)
                        async with self._pool.connection() as conn:
                            async with conn.transaction():
                                await conn.execute("SELECT pg_advisory_xact_lock(%s)", (key,))
                                return await func(*args, **kwargs)
                    else:
                        return await func(*args, **kwargs)
                finally:
                    if acquired:
                        lock.release()
                    async with self._lock_pool_guard:
                        if len(lock._waiters or []) == 0 and not lock.locked():
                            self.lock_pool.pop(resource, None)
            return wrapper
        return async_resource_lock_decorator
