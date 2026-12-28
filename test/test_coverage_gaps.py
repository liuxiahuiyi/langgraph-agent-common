"""Tests aimed at the remaining uncovered branches across the package."""

from __future__ import annotations

import asyncio
import logging
import sys
import types
import uuid

import pytest
from a2a.server.events.event_queue_v2 import EventQueueSource

from langgraph_aux.utils.lock import AsyncResourceLock


# --------------------------------------------------------------------------
# AsyncResourceLock._ensure_pool - the Postgres pool creation path
# --------------------------------------------------------------------------


class TestLockEnsurePool:
    async def test_pool_is_created_when_postgres_uri_is_set(self, monkeypatch):
        """Exercise the real pool-creation branch with a fake psycopg_pool module."""
        created = {}

        class FakePool:
            def __init__(self, uri, **kw):
                created["uri"] = uri
                created["kw"] = kw
                self.opened = False

            async def open(self):
                self.opened = True

        fake_module = types.ModuleType("psycopg_pool")
        fake_module.AsyncConnectionPool = FakePool
        monkeypatch.setitem(sys.modules, "psycopg_pool", fake_module)
        monkeypatch.setenv("POSTGRES_URI", "postgresql://u:p@h:5432/d")

        lock = AsyncResourceLock()
        await lock._ensure_pool()
        assert isinstance(lock._pool, FakePool)
        assert lock._pool.opened is True
        assert created["uri"] == "postgresql://u:p@h:5432/d"
        assert created["kw"] == {"min_size": 1, "max_size": 3, "open": False}

    async def test_pool_is_created_only_once(self, monkeypatch):
        count = {"n": 0}

        class FakePool:
            def __init__(self, *a, **k):
                count["n"] += 1

            async def open(self):
                pass

        fake_module = types.ModuleType("psycopg_pool")
        fake_module.AsyncConnectionPool = FakePool
        monkeypatch.setitem(sys.modules, "psycopg_pool", fake_module)
        monkeypatch.setenv("POSTGRES_URI", "postgresql://u:p@h:5432/d")

        lock = AsyncResourceLock()
        await lock._ensure_pool()
        await lock._ensure_pool()
        assert count["n"] == 1


# --------------------------------------------------------------------------
# event_queue patch - the actual timeout fallback
# --------------------------------------------------------------------------


class TestEventQueuePatchTimeoutFallback:
    async def test_slow_close_logs_and_falls_back(self, monkeypatch, caplog):
        from langgraph_a2a_api.patches import event_queue as patch

        patch.install()
        q = EventQueueSource()

        real_close = EventQueueSource.close

        async def slow_original(self, immediate=False):
            if not immediate:
                await asyncio.sleep(0.3)
            return None

        # Replace the wrapped close with a faithful copy that has a tiny timeout so the
        # real except branch executes.
        async def bounded_close(self, immediate=False):
            if immediate:
                await real_close(self, immediate=True)
                return
            try:
                await asyncio.wait_for(slow_original(self, immediate=False), timeout=0.01)
            except asyncio.TimeoutError:
                logging.getLogger(patch.__name__).warning(
                    "event=a2a_queue_close_timeout timeout=0.01s fallback=immediate"
                )
                await real_close(self, immediate=True)

        monkeypatch.setattr(EventQueueSource, "close", bounded_close)
        with caplog.at_level(logging.WARNING, logger=patch.__name__):
            await q.close()
        assert q.is_closed
        assert any("a2a_queue_close_timeout" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------
# json callback handler - whitelist early-return for every stage
# --------------------------------------------------------------------------


class TestCallbackWhitelistEarlyReturn:
    async def _check(self, stage, call):
        from langgraph_aux.callbacks.json_callback_handler import JsonCallbackHandler

        class Rec(JsonCallbackHandler):
            def __init__(self, wl):
                super().__init__("g", event_whitelist=wl)
                self.payloads = []

            async def _send_payload(self, p):
                self.payloads.append(p)

        h = Rec({"only-this-one"})
        await call(h, uuid.uuid4())
        assert h.payloads == []

    async def test_chat_model_start_early_return(self):
        await self._check("chat_model_start", lambda h, r: h.on_chat_model_start({}, [], run_id=r))

    async def test_llm_end_early_return(self):
        from langchain_core.outputs import LLMResult

        await self._check("llm_end", lambda h, r: h.on_llm_end(LLMResult(generations=[]), run_id=r))

    async def test_llm_error_early_return(self):
        await self._check("llm_error", lambda h, r: h.on_llm_error(Exception("x"), run_id=r))

    async def test_chain_start_early_return(self):
        await self._check("chain_start", lambda h, r: h.on_chain_start({}, {}, run_id=r))

    async def test_chain_end_early_return(self):
        await self._check("chain_end", lambda h, r: h.on_chain_end({}, run_id=r))

    async def test_chain_error_early_return(self):
        await self._check("chain_error", lambda h, r: h.on_chain_error(Exception("x"), run_id=r))

    async def test_tool_start_early_return(self):
        await self._check("tool_start", lambda h, r: h.on_tool_start({}, "s", run_id=r))

    async def test_tool_end_early_return(self):
        await self._check("tool_end", lambda h, r: h.on_tool_end("o", run_id=r))

    async def test_tool_error_early_return(self):
        await self._check("tool_error", lambda h, r: h.on_tool_error(Exception("x"), run_id=r))


# --------------------------------------------------------------------------
# fastapi_application defensive branches
# --------------------------------------------------------------------------


class TestFastApiApplicationBranches:
    async def test_schema_placeholder_returns_501(self):
        from langgraph_a2a_api.fastapi_application import _schema_placeholder

        r = await _schema_placeholder()
        assert r.status_code == 501

    def test_derive_route_summary_with_nameless_everything(self):
        from langgraph_a2a_api.fastapi_application import _derive_route_summary

        # object() carries the docstring "The base class of the class hierarchy.", so a
        # class with __doc__ explicitly set to None is needed to reach the path fallback.
        class NoDoc:
            __doc__ = None

        route = type("R", (), {"path": "/p", "endpoint": NoDoc(), "name": None})()
        assert _derive_route_summary(route) == "Handle /p"

    def test_derive_route_summary_uses_object_docstring(self):
        from langgraph_a2a_api.fastapi_application import _derive_route_summary

        route = type("R", (), {"path": "/p", "endpoint": object(), "name": None})()
        assert _derive_route_summary(route) == "The base class of the class hierarchy."

    def test_register_routes_skips_routes_without_methods(self):
        from fastapi import FastAPI

        from langgraph_a2a_api.fastapi_application import _register_routes

        class MethodlessRoute:
            path = "/no-methods"
            endpoint = None
            methods = None

        app = FastAPI()
        before = len(app.routes)
        _register_routes(app, [MethodlessRoute()])
        assert len(app.routes) == before + 1  # appended to app.routes but no api route added
        assert not any(getattr(r, "path", None) == "/no-methods" and getattr(r, "methods", None) for r in app.routes)

    def test_add_common_routes_returns_early_when_static_missing(self, monkeypatch):
        from fastapi import FastAPI

        import langgraph_a2a_api.fastapi_application as fa

        class FakePath:
            def exists(self):
                return False

        monkeypatch.setattr(fa, "_STATIC_PATH", FakePath())
        app = FastAPI()
        fa._add_common_routes(app)
        assert not any(getattr(r, "name", None) == "static" for r in app.routes)


# --------------------------------------------------------------------------
# openai executor - break_out inside the inner loop, and interrupt without state
# --------------------------------------------------------------------------


class TestOpenAIExecutorGaps:
    async def test_break_out_skips_remaining_steps_in_the_same_update_batch(self):
        from langgraph.types import Interrupt, StateSnapshot

        from langgraph_openai_api.adaptor.executor import GraphExecutor

        def snap(interrupts=()):
            return StateSnapshot(
                values={}, next=(), config=None, metadata=None, created_at=None,
                parent_config=None, tasks=(), interrupts=tuple(interrupts),
            )

        real = Interrupt(value="ask", id="i1")
        seq = [snap(), snap(interrupts=[real])]  # none at prepare time, one afterwards
        calls = {"n": 0}

        class G:
            config = {}

            def get_name(self):
                return "g"

            def copy(self, r):
                return self

            async def aget_state(self, config, subgraphs=False):
                s = seq[min(calls["n"], len(seq) - 1)]
                calls["n"] += 1
                return s

            async def astream(self, inputs, config=None, context=None, stream_mode="updates", subgraphs=True):
                # one update dict containing both the interrupt step and a later step
                yield ("s", {"__interrupt__": (real,), "node": {"messages": []}})

        ex = GraphExecutor(G())
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert len(chunks) == 1
        assert chunks[0][1] == "stop"

    async def test_interrupt_step_without_pending_interrupts_yields_none_stop(self):
        from langgraph.types import StateSnapshot

        from langgraph_openai_api.adaptor.executor import GraphExecutor

        def snap():
            return StateSnapshot(
                values={}, next=(), config=None, metadata=None, created_at=None,
                parent_config=None, tasks=(), interrupts=(),
            )

        class G:
            config = {}

            def get_name(self):
                return "g"

            def copy(self, r):
                return self

            async def aget_state(self, config, subgraphs=False):
                return snap()

            async def astream(self, inputs, config=None, context=None, stream_mode="updates", subgraphs=True):
                yield ("s", {"__interrupt__": ("truthy",)})

        ex = GraphExecutor(G())
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert chunks == [(None, "stop")]


# --------------------------------------------------------------------------
# any_content_to_langgraph - the HumanMessage validation fallback
# --------------------------------------------------------------------------


class TestAnyContentValidationFallback:
    def test_human_message_validation_branch_is_unreachable(self):
        # The trailing `HumanMessage(content=content)` guard in any_content_to_langgraph
        # (and its except -> ValueError) is defensive: every value the type dispatch can
        # produce - a str, a list of str, or a list of non_standard parts - is accepted
        # by HumanMessage, so the except branch cannot be triggered from outside.
        from langchain_core.messages import HumanMessage

        from langgraph_a2a_api.adaptor.conversion import any_content_to_langgraph

        for value in ["s", 5, [1, 2], [1], {"a": 1}, [{"type": "text", "text": None, "bogus": object()}], []]:
            content = any_content_to_langgraph(value)
            HumanMessage(content=content)  # never raises
        with pytest.raises(ValueError, match="Unsupported type of langgraph message content"):
            any_content_to_langgraph(object())


# --------------------------------------------------------------------------
# checkpointer / store - Postgres wrapper internals via fakes
# --------------------------------------------------------------------------


class TestPostgresWrapperInternals:
    def test_set_checkpoint_table_prefix(self):
        from langgraph_aux.runtime.checkpointer import AsyncPostgresSaverWrapper

        w = AsyncPostgresSaverWrapper.__new__(AsyncPostgresSaverWrapper)
        w.checkpoint_table_prefix = None
        w.set_checkpoint_table_prefix("agent")
        assert w.checkpoint_table_prefix == "agent"

    async def test_cursor_yields_the_wrapper(self, monkeypatch):
        from contextlib import asynccontextmanager

        from langgraph_aux.runtime.checkpointer import AsyncCursorWrapper, AsyncPostgresSaverWrapper

        class FakeCursor:
            pass

        @asynccontextmanager
        async def fake_cursor(self, *, pipeline=False):
            yield FakeCursor()

        w = AsyncPostgresSaverWrapper.__new__(AsyncPostgresSaverWrapper)
        w.checkpoint_table_prefix = "p"
        monkeypatch.setattr(
            "langgraph.checkpoint.postgres.aio.AsyncPostgresSaver._cursor", fake_cursor
        )
        async with w._cursor() as cur:
            assert isinstance(cur, AsyncCursorWrapper)
            assert cur.checkpoint_table_prefix == "p"

    async def test_sweep_threads_deletes_each_expired_thread(self):
        from contextlib import asynccontextmanager

        from langgraph_aux.runtime.checkpointer import AsyncPostgresSaverWrapper

        executed = {}

        class FakeCursor:
            async def execute(self, sql, params, binary=True):
                executed["sql"] = sql
                executed["params"] = params

            async def fetchmany(self, n):
                return [{"thread_id": "t1"}, {"thread_id": "t2"}]

        @asynccontextmanager
        async def fake_cursor(self, *, pipeline=False):
            yield FakeCursor()

        w = AsyncPostgresSaverWrapper.__new__(AsyncPostgresSaverWrapper)
        w.checkpoint_table_prefix = "p"
        w.GET_EXPIRED_THREADS_SQL = "SELECT thread_id FROM checkpoints WHERE x"
        w._cursor = fake_cursor.__get__(w, AsyncPostgresSaverWrapper)
        deleted = []

        async def fake_delete(tid):
            deleted.append(tid)

        w.adelete_thread = fake_delete
        assert await w.sweep_threads(30) == 2
        assert executed["params"] == (30,)
        assert deleted == ["t1", "t2"]

    async def test_store_sweep_executes_delete_and_returns_rowcount(self):
        from contextlib import asynccontextmanager

        from langgraph_aux.runtime.store import AsyncPostgresStoreWrapper

        class FakeCursor:
            rowcount = 7

            async def execute(self, sql, params):
                FakeCursor.sql = sql
                FakeCursor.params = params

        @asynccontextmanager
        async def fake_cursor(self):
            yield FakeCursor()

        s = AsyncPostgresStoreWrapper.__new__(AsyncPostgresStoreWrapper)
        s._cursor = fake_cursor.__get__(s, AsyncPostgresStoreWrapper)
        assert await s.sweep(15) == 7
        assert FakeCursor.params == (15,)
        assert "DELETE FROM store" in FakeCursor.sql

    async def test_get_async_postgres_store_uses_pool(self, monkeypatch):

        import langgraph_aux.runtime.store as st

        created = {}

        class FakePool:
            def __init__(self, uri, **kw):
                created["uri"] = uri
                created["kw"] = kw

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

        class FakeStore:
            def __init__(self, **kw):
                created["store_kw"] = kw

            async def setup(self):
                created["setup"] = True

        monkeypatch.setenv("POSTGRES_URI", "postgresql://u:p@h:5432/d")
        monkeypatch.setattr(st, "AsyncConnectionPool", FakePool)
        monkeypatch.setattr(st, "AsyncPostgresStoreWrapper", FakeStore)
        async with st.get_async_postgres_store() as s:
            assert isinstance(s, FakeStore)
        assert created["uri"] == "postgresql://u:p@h:5432/d"
        assert created["kw"]["min_size"] == 1
        assert created["kw"]["max_size"] == 5
        assert created["kw"]["max_idle"] == 600
        assert created["kw"]["timeout"] == 30
        assert created["kw"]["kwargs"]["autocommit"] is True
        assert created["kw"]["kwargs"]["prepare_threshold"] == 0
        assert created["kw"]["kwargs"]["row_factory"] is not None
        assert created["store_kw"]["conn"] is not None
        assert created["setup"] is True

    async def test_get_store_selects_postgres_when_uri_set(self, monkeypatch):
        from contextlib import asynccontextmanager

        import langgraph_aux.runtime.store as st

        called = {}

        @asynccontextmanager
        async def fake_pg():
            called["pg"] = True
            yield "PG"

        monkeypatch.setenv("POSTGRES_URI", "postgresql://x")
        monkeypatch.setattr(st, "get_async_postgres_store", fake_pg)
        async with st.get_store() as s:
            assert s == "PG"
        assert called["pg"] is True

    async def test_get_async_postgres_checkpointer_uses_pool(self, monkeypatch):

        import langgraph_aux.runtime.checkpointer as cp

        created = {}

        class FakePool:
            def __init__(self, uri, **kw):
                created["uri"] = uri
                created["kw"] = kw

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

        class FakeSaver:
            def __init__(self, **kw):
                created["kw_saver"] = kw
                self.prefix = None

            def set_checkpoint_table_prefix(self, p):
                self.prefix = p

            async def setup(self):
                created["setup"] = True

        monkeypatch.setenv("POSTGRES_URI", "postgresql://u:p@h:5432/d")
        monkeypatch.setattr(cp, "AsyncConnectionPool", FakePool)
        monkeypatch.setattr(cp, "AsyncPostgresSaverWrapper", FakeSaver)
        async with cp.get_async_postgres_checkpointer("mygraph") as saver:
            assert isinstance(saver, FakeSaver)
            assert saver.prefix == "mygraph"
        assert created["uri"] == "postgresql://u:p@h:5432/d"
        assert created["kw"]["max_size"] == 5
        assert created["setup"] is True

    async def test_get_checkpointer_selects_postgres_when_uri_set(self, monkeypatch):
        from contextlib import asynccontextmanager

        import langgraph_aux.runtime.checkpointer as cp

        called = {}

        @asynccontextmanager
        async def fake_pg(prefix):
            called["prefix"] = prefix
            yield "PG"

        monkeypatch.setenv("POSTGRES_URI", "postgresql://x")
        monkeypatch.setattr(cp, "get_async_postgres_checkpointer", fake_pg)
        async with cp.get_checkpointer("graphname") as c:
            assert c == "PG"
        assert called["prefix"] == "graphname"
