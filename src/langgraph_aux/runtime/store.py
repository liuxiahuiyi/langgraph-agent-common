from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import os

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from langgraph.store.base import BaseStore
from langgraph.store.postgres.aio import AsyncPostgresStore
from langgraph.store.memory import InMemoryStore


class AsyncPostgresStoreWrapper(AsyncPostgresStore):
    async def sweep(self, ttl: int) -> int:
        async with self._cursor() as cur:
            await cur.execute(
                """
                DELETE FROM store
                WHERE updated_at < (NOW() - (%s || ' MINUTES')::INTERVAL)
                """,
                (ttl,),
            )
            return cur.rowcount


@asynccontextmanager
async def get_async_postgres_store() -> AsyncIterator[BaseStore]:
    postgres_uri = os.environ["POSTGRES_URI"]
    async with AsyncConnectionPool(
        postgres_uri,
        min_size = 1,
        max_size = 5,
        max_idle = 600,
        timeout = 30,
        kwargs = {
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    ) as pool:
        store = AsyncPostgresStoreWrapper(conn = pool)
        await store.setup()
        yield store


class InMemoryStoreWrapper(InMemoryStore):
    async def sweep(self, ttl: int) -> int:
        return 0


@asynccontextmanager
async def get_inmemory_store() -> AsyncIterator[BaseStore]:
    yield InMemoryStoreWrapper()


@asynccontextmanager
async def get_store() -> AsyncIterator[BaseStore]:
    if os.getenv("POSTGRES_URI"):
        async with get_async_postgres_store() as s:
            yield s
    else:
        async with get_inmemory_store() as s:
            yield s
