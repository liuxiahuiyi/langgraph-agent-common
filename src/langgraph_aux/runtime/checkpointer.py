from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from psycopg.rows import DictRow
from psycopg import AsyncCursor
from psycopg_pool import AsyncConnectionPool

import re
import os
import textwrap

class AsyncPostgresSaverWrapper(AsyncPostgresSaver):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_table_prefix = None
        self.GET_EXPIRED_THREADS_SQL = textwrap.dedent("""
        SELECT thread_id
        FROM checkpoints
        GROUP BY thread_id
        HAVING MAX((checkpoint ->> 'ts')::timestamptz) < (NOW() - (%s || ' MINUTES')::INTERVAL);
        """)

    def set_checkpoint_table_prefix(self, checkpoint_table_prefix: str):
        self.checkpoint_table_prefix = checkpoint_table_prefix

    @asynccontextmanager
    async def _cursor(self, *, pipeline: bool = False) -> AsyncIterator[AsyncCursor[DictRow]]:
        async with super()._cursor(pipeline = pipeline) as cur:
            yield AsyncCursorWrapper(cur, self.checkpoint_table_prefix)

    async def sweep_threads(self, ttl: int) -> int:
        async with self._cursor() as cur:
            await cur.execute(self.GET_EXPIRED_THREADS_SQL, (ttl,), binary=True)
            values = await cur.fetchmany(1024)
        for value in values:
            await self.adelete_thread(value["thread_id"])
        return len(values)

class AsyncCursorWrapper():
    def __init__(self, cursor: AsyncCursor, checkpoint_table_prefix: str):
        self._cursor = cursor
        self.checkpoint_table_prefix = checkpoint_table_prefix

    def _add_checkpoint_table_prefix(self, query: str) -> str:
        checkpoint_migrations_regex = r"(?<=[ ])checkpoint_migrations(?=[_ .(]|\n)"
        checkpoints_regex = r"(?<=[ ])checkpoints(?=[_ .(]|\n)"
        checkpoint_blobs_regex = r"(?<=[ ])checkpoint_blobs(?=[_ .(]|\n)"
        checkpoint_writes_regex = r"(?<=[ ])checkpoint_writes(?=[_ .(]|\n)"
        checkpoint_index_regex = r"(?<=\W)CREATE INDEX CONCURRENTLY(?=[ ])"

        checkpoint_migrations_sub = re.sub(checkpoint_migrations_regex, f"{self.checkpoint_table_prefix}__checkpoint_migrations", query)
        checkpoints_sub = re.sub(checkpoints_regex, f"{self.checkpoint_table_prefix}__checkpoints", checkpoint_migrations_sub)
        checkpoint_blobs_sub = re.sub(checkpoint_blobs_regex, f"{self.checkpoint_table_prefix}__checkpoint_blobs", checkpoints_sub)
        checkpoint_writes_sub = re.sub(checkpoint_writes_regex, f"{self.checkpoint_table_prefix}__checkpoint_writes", checkpoint_blobs_sub)
        checkpoint_index_sub = re.sub(checkpoint_index_regex, "CREATE INDEX", checkpoint_writes_sub)
        return checkpoint_index_sub


    def execute(self, *args, **kwargs):
        modified_args = (self._add_checkpoint_table_prefix(args[0]),) + args[1:]
        return self._cursor.execute(*modified_args, **kwargs)

    def executemany(self, *args, **kwargs):
        modified_args = (self._add_checkpoint_table_prefix(args[0]),) + args[1:]
        return self._cursor.executemany(*modified_args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._cursor, name)

@asynccontextmanager
async def get_async_postgres_checkpointer(checkpoint_table_prefix: str) -> AsyncIterator[AsyncPostgresSaver]:
    postgres_uri = os.environ["POSTGRES_URI"]
    async with AsyncConnectionPool(postgres_uri, min_size=1, max_size=5, max_idle=600, timeout=30) as pool:
        checkpointer = AsyncPostgresSaverWrapper(conn=pool)
        checkpointer.set_checkpoint_table_prefix(checkpoint_table_prefix)
        await checkpointer.setup()
        yield checkpointer


class InMemorySaverWrapper(InMemorySaver):
    async def sweep_threads(self, ttl: int) -> int:
        return 0


@asynccontextmanager
async def get_inmemory_checkpointer(checkpoint_table_prefix: str) -> AsyncIterator[BaseCheckpointSaver]:
    yield InMemorySaverWrapper()


@asynccontextmanager
async def get_checkpointer(checkpoint_table_prefix: str) -> AsyncIterator[BaseCheckpointSaver]:
    if os.getenv("POSTGRES_URI"):
        async with get_async_postgres_checkpointer(checkpoint_table_prefix) as cp:
            yield cp
    else:
        async with get_inmemory_checkpointer(checkpoint_table_prefix) as cp:
            yield cp
