"""Edge-case tests for the server startup paths in ``langgraph_a2a_api.server``
and ``langgraph_openai_api.server``.

``uvicorn.run`` is stubbed out so no socket is opened, letting the tests exercise the
Agent Card construction, the Postgres/in-memory store wiring, the TTL scheduler setup
and the lifespan handlers.
"""

from __future__ import annotations

import contextlib

import pytest
from a2a.types import AgentSkill

import langgraph_a2a_api.server as a2a_server
import langgraph_openai_api.server as openai_server
from langgraph_aux.runtime.graph import GraphSpec


def spec(name="my_agent", description="desc", version="1.2.3", skills=None):
    return GraphSpec(name=name, description=description, version=version, skills=skills or [])


class FakeGraph:
    config = {}

    def __init__(self, name="my_agent"):
        self._name = name

    def get_name(self):
        return self._name

    def copy(self, runtime):
        return self


@contextlib.contextmanager
def patched(obj, **attrs):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


class UvicornRecorder:
    """Captures the arguments uvicorn.run() would have been called with."""

    def __init__(self):
        self.calls = []

    def __call__(self, app, **kw):
        self.calls.append((app, kw))


# --------------------------------------------------------------------------
# A2A server
# --------------------------------------------------------------------------


class TestA2AServerStartup:
    def _run(self, monkeypatch, *, graph_spec=None, graph=None, env=None, **kwargs):
        """Run a2a_server.run() with everything external stubbed."""
        recorder = UvicornRecorder()
        g = graph or FakeGraph()
        gs = graph_spec or spec()
        monkeypatch.setattr(a2a_server, "get_graph", lambda: (g, gs))
        monkeypatch.setattr(a2a_server, "uvicorn", type("U", (), {"run": recorder, "config": a2a_server.uvicorn.config}))
        for k, v in (env or {}).items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)
        a2a_server.run.main(standalone_mode=False, args=kwargs.pop("args", []))
        return recorder, g, gs

    def test_starts_uvicorn_with_host_and_port(self, monkeypatch):
        rec, _, _ = self._run(monkeypatch, args=["--host", "127.0.0.1", "--port", "8123"])
        assert len(rec.calls) == 1
        _, kw = rec.calls[0]
        assert kw["host"] == "127.0.0.1"
        assert kw["port"] == 8123

    def test_uses_in_memory_stores_without_postgres_uri(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        rec, _, _ = self._run(monkeypatch)
        assert len(rec.calls) == 1

    def test_root_path_is_passed_to_the_application(self, monkeypatch):
        rec, _, _ = self._run(monkeypatch, args=["--root_path", "/prefix"])
        app, _ = rec.calls[0]
        assert app.root_path == "/prefix"

    def test_agent_card_reflects_the_graph_spec(self, monkeypatch):
        captured = {}
        real_build = a2a_server.build_fastapi_application

        def spy(agent_card, request_handler, lifespan, root_path=""):
            captured["card"] = agent_card
            captured["handler"] = request_handler
            captured["lifespan"] = lifespan
            return real_build(agent_card, request_handler, lifespan, root_path)

        monkeypatch.setattr(a2a_server, "build_fastapi_application", spy)
        gs = spec(name="My Agent", description="hello", version="9.9.9", skills=[AgentSkill(id="s", name="s", description="d", tags=["x"])])
        self._run(monkeypatch, graph_spec=gs)
        card = captured["card"]
        assert card.name == "My Agent"
        assert card.description == "hello"
        assert card.version == "9.9.9"
        assert list(card.skills[0].tags) == ["x"]
        assert card.capabilities.streaming is True
        assert card.capabilities.push_notifications is True

    def test_agent_url_from_env_var(self, monkeypatch):
        captured = {}
        real_build = a2a_server.build_fastapi_application

        def spy(agent_card, request_handler, lifespan, root_path=""):
            captured["card"] = agent_card
            return real_build(agent_card, request_handler, lifespan, root_path)

        monkeypatch.setattr(a2a_server, "build_fastapi_application", spy)
        self._run(monkeypatch, env={"AGENT_URL": "https://public.example/agent/"})
        assert captured["card"].supported_interfaces[0].url == "https://public.example/agent/"

    def test_agent_url_defaults_to_host_and_port(self, monkeypatch):
        captured = {}
        real_build = a2a_server.build_fastapi_application

        def spy(agent_card, request_handler, lifespan, root_path=""):
            captured["card"] = agent_card
            return real_build(agent_card, request_handler, lifespan, root_path)

        monkeypatch.setattr(a2a_server, "build_fastapi_application", spy)
        self._run(monkeypatch, env={"AGENT_URL": None}, args=["--host", "0.0.0.0", "--port", "9001"])
        assert captured["card"].supported_interfaces[0].url == "http://0.0.0.0:9001/"

    def test_uvicorn_logging_config_is_default_without_escape_hatch(self, monkeypatch):
        monkeypatch.delenv("A2A_UVICORN_LOG_CONFIG", raising=False)
        rec, _, _ = self._run(monkeypatch)
        _, kw = rec.calls[0]
        assert kw["log_config"] is not None

    @pytest.mark.parametrize("value", ["none", "NONE", "None"])
    def test_uvicorn_logging_disabled_with_escape_hatch(self, monkeypatch, value):
        rec, _, _ = self._run(monkeypatch, env={"A2A_UVICORN_LOG_CONFIG": value})
        _, kw = rec.calls[0]
        assert kw["log_config"] is None

    def test_access_log_disabled_and_graceful_timeout_set(self, monkeypatch):
        rec, _, _ = self._run(monkeypatch)
        _, kw = rec.calls[0]
        assert kw["access_log"] is False
        assert kw["timeout_graceful_shutdown"] == 10

    def test_postgres_uri_builds_database_backed_stores(self, monkeypatch):
        seen = {}
        monkeypatch.setenv("POSTGRES_URI", "postgresql://u:p@h:5432/d")

        class FakeEngine:
            pass

        def fake_create_engine(url, **kw):
            seen["url"] = url
            seen["kw"] = kw
            return FakeEngine()

        monkeypatch.setattr(a2a_server, "create_async_engine", fake_create_engine)
        monkeypatch.setattr(a2a_server, "DatabaseTaskStoreWrapper", lambda **kw: seen.setdefault("task_store_kw", kw) or "TS")
        monkeypatch.setattr(a2a_server, "DatabasePushNotificationConfigStoreWrapper", lambda **kw: seen.setdefault("push_kw", kw) or "PS")

        class FakeSender:
            def __init__(self, **kw):
                seen["sender_kw"] = kw

        monkeypatch.setattr(a2a_server, "BasePushNotificationSender", FakeSender)
        rec, _, _ = self._run(monkeypatch)
        # the SQLAlchemy URL gets the psycopg driver substituted in
        assert seen["url"] == "postgresql+psycopg://u:p@h:5432/d"
        assert seen["kw"]["pool_size"] == 5
        assert seen["kw"]["max_overflow"] == 5
        assert seen["kw"]["pool_pre_ping"] is True
        assert seen["task_store_kw"]["table_name"] == "my_agent__tasks"
        assert seen["task_store_kw"]["queue_table_name"] == "my_agent__task_queue_events"
        assert seen["push_kw"]["table_name"] == "my_agent__push_notification_configs"

    def test_graph_spec_name_is_used_for_table_prefixes(self, monkeypatch):
        seen = {}
        monkeypatch.setenv("POSTGRES_URI", "postgresql://u:p@h:5432/d")
        monkeypatch.setattr(a2a_server, "create_async_engine", lambda *a, **k: object())
        monkeypatch.setattr(a2a_server, "DatabaseTaskStoreWrapper", lambda **kw: seen.setdefault("t", kw) or "TS")
        monkeypatch.setattr(a2a_server, "DatabasePushNotificationConfigStoreWrapper", lambda **kw: seen.setdefault("p", kw) or "PS")
        monkeypatch.setattr(a2a_server, "BasePushNotificationSender", lambda **kw: object())
        self._run(monkeypatch, graph_spec=spec(name="Some Name"))
        assert seen["t"]["table_name"] == "Some Name__tasks"
        assert seen["p"]["table_name"] == "Some Name__push_notification_configs"

    def test_startup_failure_exits_with_code_1(self, monkeypatch):
        monkeypatch.delenv("GRAPH_PATH_AND_VAR", raising=False)
        monkeypatch.setattr(a2a_server, "get_graph", lambda: (_ for _ in ()).throw(RuntimeError("no graph")))
        with pytest.raises(SystemExit) as exc:
            a2a_server.run.main(standalone_mode=False, args=[])
        assert exc.value.code == 1

    def test_startup_failure_is_logged(self, monkeypatch, caplog):
        monkeypatch.setattr(a2a_server, "get_graph", lambda: (_ for _ in ()).throw(RuntimeError("no graph")))
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit):
                a2a_server.run.main(standalone_mode=False, args=[])
        assert any("error occurred during server startup" in r.getMessage() for r in caplog.records)


class TestA2ALifespan:
    """The lifespan context manager binds the runtime and wires the TTL scheduler."""

    async def _run_lifespan(self, monkeypatch, env):
        captured = {}
        real_build = a2a_server.build_fastapi_application

        def spy(agent_card, request_handler, lifespan, root_path=""):
            captured["lifespan"] = lifespan
            captured["handler"] = request_handler
            return real_build(agent_card, request_handler, lifespan, root_path)

        monkeypatch.setattr(a2a_server, "build_fastapi_application", spy)
        monkeypatch.setattr(a2a_server, "get_graph", lambda: (FakeGraph(), spec()))
        monkeypatch.setattr(a2a_server, "uvicorn", type("U", (), {"run": UvicornRecorder(), "config": a2a_server.uvicorn.config}))
        for k, v in env.items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)
        a2a_server.run.main(standalone_mode=False, args=[])
        return captured

    async def test_lifespan_binds_checkpointer_and_store(self, monkeypatch):
        from contextlib import AsyncExitStack

        captured = await self._run_lifespan(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": None, "STORE_TTL_MINUTES": None})
        assert captured["lifespan"] is not None

        async with AsyncExitStack() as stack:
            app = type("A", (), {})()
            await stack.enter_async_context(captured["lifespan"](app))

    async def test_ttl_env_vars_are_accepted(self, monkeypatch):
        captured = await self._run_lifespan(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": "5", "STORE_TTL_MINUTES": "10"})
        assert captured["lifespan"] is not None


# --------------------------------------------------------------------------
# OpenAI-compatible server
# --------------------------------------------------------------------------


class TestOpenAIServerStartup:
    def _run(self, monkeypatch, *, graph_spec=None, env=None, args=None):
        recorder = UvicornRecorder()
        gs = graph_spec or spec()
        monkeypatch.setattr(openai_server, "get_graph", lambda: (FakeGraph(), gs))
        monkeypatch.setattr(openai_server, "uvicorn", type("U", (), {"run": recorder}))
        for k, v in (env or {}).items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)
        openai_server.run.main(standalone_mode=False, args=args or [])
        return recorder

    def test_starts_uvicorn_with_host_and_port(self, monkeypatch):
        rec = self._run(monkeypatch, args=["--host", "127.0.0.1", "--port", "9123"])
        _, kw = rec.calls[0]
        assert kw["host"] == "127.0.0.1"
        assert kw["port"] == 9123

    def test_defaults(self, monkeypatch):
        rec = self._run(monkeypatch)
        _, kw = rec.calls[0]
        assert kw["host"] == "localhost"
        assert kw["port"] == 9000
        assert kw["access_log"] is False
        assert kw["timeout_graceful_shutdown"] == 3600

    def test_app_metadata_from_graph_spec(self, monkeypatch):
        rec = self._run(monkeypatch, graph_spec=spec(name="Agent X", description="d", version="3.1"))
        app, _ = rec.calls[0]
        assert app.title == "Agent X - OpenAI Compatible API"
        assert app.description == "d"
        assert app.version == "3.1"

    def test_root_path_is_passed(self, monkeypatch):
        rec = self._run(monkeypatch, args=["--root_path", "/p"])
        app, _ = rec.calls[0]
        assert app.root_path == "/p"

    def test_uses_in_memory_stores_without_postgres_uri(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_URI", raising=False)
        assert len(self._run(monkeypatch).calls) == 1

    def test_startup_failure_exits_with_code_1(self, monkeypatch):
        monkeypatch.setattr(openai_server, "get_graph", lambda: (_ for _ in ()).throw(RuntimeError("no graph")))
        with pytest.raises(SystemExit) as exc:
            openai_server.run.main(standalone_mode=False, args=[])
        assert exc.value.code == 1

    def test_startup_failure_is_logged(self, monkeypatch, caplog):
        monkeypatch.setattr(openai_server, "get_graph", lambda: (_ for _ in ()).throw(RuntimeError("no graph")))
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit):
                openai_server.run.main(standalone_mode=False, args=[])
        assert any("error occurred during server startup" in r.getMessage() for r in caplog.records)

    def test_health_endpoint_is_present(self, monkeypatch):
        from fastapi.testclient import TestClient

        rec = self._run(monkeypatch)
        app, _ = rec.calls[0]
        assert TestClient(app).get("/health").json() == {"status": "ok"}


# --------------------------------------------------------------------------
# regression: scheduler shutdown when the scheduler was never started
# --------------------------------------------------------------------------


class TestLifespanSchedulerShutdownRegression:
    """Both servers used to call ``scheduler.shutdown()`` unconditionally in the lifespan
    teardown, so a graceful shutdown of a server started *without* ``TASK_TTL_MINUTES`` /
    ``STORE_TTL_MINUTES`` raised ``SchedulerNotRunningError``.
    """

    @staticmethod
    def _prepare_a2a(monkeypatch, env):
        captured = {}
        real_build = a2a_server.build_fastapi_application

        def spy(agent_card, request_handler, lifespan, root_path=""):
            captured["lifespan"] = lifespan
            return real_build(agent_card, request_handler, lifespan, root_path)

        monkeypatch.setattr(a2a_server, "build_fastapi_application", spy)
        monkeypatch.setattr(a2a_server, "get_graph", lambda: (FakeGraph(), spec()))
        monkeypatch.setattr(a2a_server, "uvicorn", type("U", (), {"run": UvicornRecorder(), "config": a2a_server.uvicorn.config}))
        for k, v in env.items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)
        a2a_server.run.main(standalone_mode=False, args=[])
        return captured

    @staticmethod
    def _prepare_openai(monkeypatch, env):
        captured = {}
        real_build = openai_server.build_app

        def spy(**kw):
            captured["lifespan"] = kw.get("lifespan")
            return real_build(**kw)

        monkeypatch.setattr(openai_server, "build_app", spy)
        monkeypatch.setattr(openai_server, "get_graph", lambda: (FakeGraph(), spec()))
        monkeypatch.setattr(openai_server, "uvicorn", type("U", (), {"run": UvicornRecorder()}))
        for k, v in env.items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)
        openai_server.run.main(standalone_mode=False, args=[])
        return captured

    async def _enter_exit(self, lifespan):
        from contextlib import AsyncExitStack

        async with AsyncExitStack() as stack:
            await stack.enter_async_context(lifespan(type("A", (), {})()))

    async def test_a2a_shutdown_without_ttl_env_vars_does_not_raise(self, monkeypatch):
        captured = self._prepare_a2a(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": None, "STORE_TTL_MINUTES": None})
        await self._enter_exit(captured["lifespan"])

    async def test_a2a_shutdown_with_task_ttl_does_not_raise(self, monkeypatch):
        captured = self._prepare_a2a(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": "5", "STORE_TTL_MINUTES": None})
        await self._enter_exit(captured["lifespan"])

    async def test_a2a_shutdown_with_store_ttl_does_not_raise(self, monkeypatch):
        captured = self._prepare_a2a(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": None, "STORE_TTL_MINUTES": "10"})
        await self._enter_exit(captured["lifespan"])

    async def test_a2a_shutdown_with_both_ttls_does_not_raise(self, monkeypatch):
        captured = self._prepare_a2a(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": "5", "STORE_TTL_MINUTES": "10"})
        await self._enter_exit(captured["lifespan"])

    async def test_openai_shutdown_without_ttl_env_vars_does_not_raise(self, monkeypatch):
        captured = self._prepare_openai(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": None, "STORE_TTL_MINUTES": None})
        await self._enter_exit(captured["lifespan"])

    async def test_openai_shutdown_with_ttls_does_not_raise(self, monkeypatch):
        captured = self._prepare_openai(monkeypatch, {"POSTGRES_URI": None, "TASK_TTL_MINUTES": "5", "STORE_TTL_MINUTES": "10"})
        await self._enter_exit(captured["lifespan"])
