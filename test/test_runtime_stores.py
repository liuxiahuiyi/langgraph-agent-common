"""Edge-case tests for ``langgraph_aux.runtime.checkpointer`` and ``.store``.

Postgres-backed branches are exercised through fakes so the suite needs no database.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from langgraph_aux.runtime.checkpointer import (
    AsyncCursorWrapper,
    InMemorySaverWrapper,
    get_checkpointer,
    get_inmemory_checkpointer,
)
from langgraph_aux.runtime.store import (
    InMemoryStoreWrapper,
    get_inmemory_store,
    get_store,
)

TABLES = ["checkpoint_migrations", "checkpoint_blobs", "checkpoint_writes", "checkpoints"]


def wrap(prefix="agent"):
    return AsyncCursorWrapper(cursor=None, checkpoint_table_prefix=prefix)


# --------------------------------------------------------------------------
# AsyncCursorWrapper._add_checkpoint_table_prefix - rewriting rules
# --------------------------------------------------------------------------


class TestPrefixRewritingBasics:
    def test_table_followed_by_space_is_prefixed(self):
        assert wrap()._add_checkpoint_table_prefix("SELECT * FROM checkpoints WHERE x") == (
            "SELECT * FROM agent__checkpoints WHERE x"
        )

    def test_all_four_tables_are_prefixed_in_one_query(self):
        q = "FROM checkpoints JOIN checkpoint_blobs JOIN checkpoint_writes JOIN checkpoint_migrations WHERE 1"
        out = wrap()._add_checkpoint_table_prefix(q)
        for t in TABLES:
            assert f"agent__{t}" in out

    def test_dot_qualified_reference_is_prefixed(self):
        out = wrap()._add_checkpoint_table_prefix("SELECT checkpoints.id FROM checkpoints c WHERE 1")
        assert "agent__checkpoints.id" in out

    def test_table_followed_by_underscore_is_prefixed(self):
        assert wrap()._add_checkpoint_table_prefix("FROM checkpoints_idx WHERE 1") == (
            "FROM agent__checkpoints_idx WHERE 1"
        )

    def test_table_followed_by_newline_is_prefixed(self):
        out = wrap()._add_checkpoint_table_prefix("FROM checkpoints\nWHERE id = 1")
        assert "agent__checkpoints" in out

    def test_create_index_concurrently_is_downgraded_when_preceded_by_whitespace(self):
        # The downgrade regex is (?<=\W)CREATE INDEX CONCURRENTLY(?=[ ]), so it only
        # fires when a non-word character precedes CREATE. langgraph emits these
        # statements as indented multi-line strings, so in practice it always matches.
        out = wrap()._add_checkpoint_table_prefix("\n    CREATE INDEX CONCURRENTLY IF NOT EXISTS i ON checkpoints(id)")
        assert "CONCURRENTLY" not in out
        assert "CREATE INDEX IF NOT EXISTS i ON agent__checkpoints(id)" in out

    def test_create_index_concurrently_at_position_zero_is_not_downgraded(self):
        # Known limitation: no preceding character -> lookbehind fails -> CONCURRENTLY stays.
        out = wrap()._add_checkpoint_table_prefix("CREATE INDEX CONCURRENTLY IF NOT EXISTS i ON checkpoints(id)")
        assert "CONCURRENTLY" in out
        assert "agent__checkpoints" in out  # table prefixing still happens

    def test_none_prefix_produces_none_prefixed_names(self):
        # Documented quirk: the default prefix is None, so names become "None__...".
        assert "None__checkpoints" in wrap(None)._add_checkpoint_table_prefix("FROM checkpoints WHERE 1")

    def test_unrelated_query_is_unchanged(self):
        assert wrap()._add_checkpoint_table_prefix("SELECT 1") == "SELECT 1"

    def test_empty_query(self):
        assert wrap()._add_checkpoint_table_prefix("") == ""

    def test_identifiers_containing_the_word_are_untouched(self):
        for q in ["SELECT my_checkpoints FROM t", "SELECT * FROM x_checkpoints WHERE 1", "SELECT 'checkpoints'"]:
            assert wrap()._add_checkpoint_table_prefix(q) == q

    def test_multiple_occurrences_of_the_first_match_only_get_prefixed_when_delimited(self):
        out = wrap()._add_checkpoint_table_prefix("FROM checkpoints WHERE 1 UNION FROM checkpoints WHERE 2")
        assert out.count("agent__checkpoints") == 2


class TestPrefixRewritingKnownLimitations:
    """The regex requires a delimiter *after* the table name.

    ``(?<=[ ])checkpoints(?=[_ .(]|\\n)`` means a table name at the very end of the
    query, or followed by ``;``, ``)``, ``"`` or ``,`` is silently left unprefixed.
    That is a latent risk: if langgraph ever emits such a statement, the per-agent
    table isolation silently breaks and agents sharing one database would collide on
    the unprefixed table. These tests pin the current behaviour.
    """

    @pytest.mark.parametrize(
        "query",
        [
            "SELECT * FROM checkpoints",          # end of string
            "SELECT * FROM checkpoint_blobs",     # end of string
            "SELECT * FROM checkpoint_writes",    # end of string
            "SELECT * FROM checkpoint_migrations",  # end of string
            "SELECT * FROM checkpoints;",         # semicolon
            'SELECT * FROM "checkpoints"',        # quoted identifier
        ],
    )
    def test_table_name_without_trailing_delimiter_is_not_prefixed(self, query):
        out = wrap()._add_checkpoint_table_prefix(query)
        for t in TABLES:
            assert f"agent__{t}" not in out, (query, out)
        assert out == query  # silently unchanged

    def test_first_occurrence_prefixed_but_later_bare_occurrence_not(self):
        out = wrap()._add_checkpoint_table_prefix("SELECT checkpoints.id FROM checkpoints")
        assert "agent__checkpoints.id" in out
        assert out.endswith("FROM checkpoints")  # the trailing one is untouched

    def test_checkpoint_migrations_at_end_of_string_is_not_prefixed(self):
        out = wrap()._add_checkpoint_table_prefix("SELECT v FROM checkpoint_migrations")
        assert out == "SELECT v FROM checkpoint_migrations"

    def test_whitespace_before_table_name_is_required(self):
        # "(" is not in the lookbehind set, so "FROM(checkpoints" style is not rewritten
        out = wrap()._add_checkpoint_table_prefix("FROM(checkpoints WHERE 1")
        assert out == "FROM(checkpoints WHERE 1"


class TestPrefixRewritingAgainstRealLanggraphSql:
    """Guard: every SQL literal langgraph actually executes must be rewritten.

    This is what makes the current implementation correct in practice. If a future
    langgraph release emits a statement ending in a table name, this test fails and
    tells us the isolation guarantee is broken.
    """

    @staticmethod
    def _real_sql_literals():
        import langgraph.checkpoint.postgres as pkg

        root = Path(pkg.__file__).parent
        found = []
        for f in sorted(root.rglob("*.py")):
            src = f.read_text(encoding="utf-8")
            for m in re.finditer(r'((?:"[^"\n]*"\s*)+)', src):
                lit = m.group(1)
                low = lit.lower()
                if not any(k in low for k in ("select ", "insert ", "delete ", "update ", "create ", "alter ")):
                    continue
                if not any(t in lit for t in TABLES):
                    continue
                sql = " ".join("".join(re.findall(r'"([^"]*)"', lit)).split())
                if any(k in sql.lower() for k in ("select ", "insert ", "delete ", "update ", "create ", "alter ")):
                    found.append((f.name, sql))
        return found

    def test_at_least_twenty_real_statements_are_found(self):
        assert len(self._real_sql_literals()) >= 20

    def test_every_real_statement_is_fully_prefixed(self):
        w = wrap("agent")
        offenders = []
        for name, sql in self._real_sql_literals():
            out = w._add_checkpoint_table_prefix(sql)
            unprefixed = [t for t in TABLES if re.search(r"(?<![\w_])" + t + r"(?![\w])", out)]
            if unprefixed:
                offenders.append((name, unprefixed, sql[:120]))
        assert offenders == [], offenders

    def test_real_create_index_statements_have_concurrently_removed(self):
        # CREATE INDEX CONCURRENTLY cannot run inside a transaction block, which is why
        # the rewrite downgrades it. If this stops matching, checkpointer.setup() fails
        # against a real Postgres with "cannot run inside a transaction block".
        import langgraph.checkpoint.postgres.base as b

        src = Path(b.__file__).read_text(encoding="utf-8")
        w = wrap("agent")
        checked = 0
        for m in re.finditer(r'"([^"]*CREATE INDEX CONCURRENTLY[^"]*)"', src):
            sql = m.group(1)
            out = w._add_checkpoint_table_prefix(sql)
            assert "CONCURRENTLY" not in out, sql[:120]
            checked += 1
        assert checked >= 3


# --------------------------------------------------------------------------
# cursor delegation
# --------------------------------------------------------------------------


class TestCursorDelegation:
    def test_execute_rewrites_sql_and_forwards_kwargs(self):
        recorded = []

        class FakeCursor:
            def execute(self, *args, **kwargs):
                recorded.append((args, kwargs))
                return "RESULT"

        w = AsyncCursorWrapper(cursor=FakeCursor(), checkpoint_table_prefix="p")
        assert w.execute("SELECT * FROM checkpoints WHERE 1", (1,), binary=True) == "RESULT"
        assert recorded == [(("SELECT * FROM p__checkpoints WHERE 1", (1,)), {"binary": True})]

    def test_executemany_rewrites_sql(self):
        recorded = []

        class FakeCursor:
            def executemany(self, *args, **kwargs):
                recorded.append((args, kwargs))
                return "MANY"

        w = AsyncCursorWrapper(cursor=FakeCursor(), checkpoint_table_prefix="p")
        assert w.executemany("INSERT INTO checkpoints (a) VALUES (%s)", [(1,)]) == "MANY"
        assert recorded[0][0][0] == "INSERT INTO p__checkpoints (a) VALUES (%s)"

    def test_unknown_attributes_delegate_to_wrapped_cursor(self):
        class FakeCursor:
            rowcount = 7
            connection = "CONN"

        w = AsyncCursorWrapper(cursor=FakeCursor(), checkpoint_table_prefix="p")
        assert w.rowcount == 7
        assert w.connection == "CONN"

    def test_missing_attribute_raises_attribute_error(self):
        class FakeCursor:
            pass

        w = AsyncCursorWrapper(cursor=FakeCursor(), checkpoint_table_prefix="p")
        with pytest.raises(AttributeError):
            w.does_not_exist

    def test_prefix_is_stored(self):
        assert AsyncCursorWrapper(cursor=None, checkpoint_table_prefix="zz").checkpoint_table_prefix == "zz"


# --------------------------------------------------------------------------
# in-memory factories
# --------------------------------------------------------------------------


class TestInMemoryCheckpointer:
    async def test_yields_in_memory_saver(self):
        async with get_inmemory_checkpointer("any-prefix") as cp:
            assert isinstance(cp, InMemorySaverWrapper)

    async def test_sweep_threads_is_a_noop(self):
        async with get_inmemory_checkpointer("p") as cp:
            assert await cp.sweep_threads(5) == 0
            assert await cp.sweep_threads("5") == 0

    async def test_none_prefix_is_accepted(self):
        async with get_inmemory_checkpointer(None) as cp:
            assert isinstance(cp, InMemorySaverWrapper)

    async def test_saver_actually_checkpoints(self):
        async with get_inmemory_checkpointer("p") as cp:
            from langgraph.checkpoint.base import empty_checkpoint

            config = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
            saved = await cp.aput(config, empty_checkpoint(), {}, {})
            assert saved["configurable"]["thread_id"] == "t1"
            got = await cp.aget_tuple(config)
            assert got is not None


class TestInMemoryStore:
    async def test_yields_in_memory_store(self):
        async with get_inmemory_store() as store:
            assert isinstance(store, InMemoryStoreWrapper)

    async def test_sweep_is_a_noop(self):
        async with get_inmemory_store() as store:
            assert await store.sweep(5) == 0
            assert await store.sweep("5") == 0

    async def test_store_round_trips_items(self):
        async with get_inmemory_store() as store:
            await store.aput(("ns",), "key", {"v": 1})
            item = await store.aget(("ns",), "key")
            assert item is not None
            assert item.value == {"v": 1}


# --------------------------------------------------------------------------
# factory selection by env var
# --------------------------------------------------------------------------


class TestFactorySelection:
    async def test_checkpointer_uses_in_memory_without_postgres_uri(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        async with get_checkpointer("p") as cp:
            assert isinstance(cp, InMemorySaverWrapper)

    async def test_empty_postgres_uri_also_selects_in_memory(self, monkeypatch):
        monkeypatch.setenv("POSTGRES_URI", "")
        async with get_checkpointer("p") as cp:
            assert isinstance(cp, InMemorySaverWrapper)

    async def test_store_uses_in_memory_without_postgres_uri(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        async with get_store() as store:
            assert isinstance(store, InMemoryStoreWrapper)

    async def test_empty_postgres_uri_selects_in_memory_store(self, monkeypatch):
        monkeypatch.setenv("POSTGRES_URI", "")
        async with get_store() as store:
            assert isinstance(store, InMemoryStoreWrapper)

    async def test_checkpointer_is_reentrant(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        async with get_checkpointer("a") as first:
            async with get_checkpointer("b") as second:
                assert first is not second

    async def test_store_is_reentrant(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        async with get_store() as first:
            async with get_store() as second:
                assert first is not second
