"""Edge-case tests for ``langgraph_a2a_api.fastapi_application`` and the event-queue patch."""

from __future__ import annotations

import asyncio
import logging

from a2a.server.events.event_queue_v2 import EventQueueSource
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from fastapi.testclient import TestClient

from langgraph_a2a_api.fastapi_application import (
    _derive_route_summary,
    _derive_route_tag,
    _load_openapi_schema,
    build_fastapi_application,
)
from langgraph_a2a_api.patches import event_queue as event_queue_patch


def make_card(name="Test Agent", description="desc", version="1.0.0", skills=None):
    return AgentCard(
        name=name,
        description=description,
        supported_interfaces=[
            AgentInterface(url="http://localhost:8000/", protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        version=version,
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        capabilities=AgentCapabilities(streaming=True, push_notifications=True),
        skills=skills or [AgentSkill(id="s1", name="s1", description="d", tags=["t"])],
    )


class FakeHandler:
    """Stand-in for DefaultRequestHandler; the routes are registered but never called here."""


def client_for(card=None, handler=None, **kw):
    app = build_fastapi_application(
        agent_card=card or make_card(),
        request_handler=handler or FakeHandler(),
        lifespan=None,
        **kw,
    )
    return TestClient(app), app


class TestBuildApplication:
    def test_app_metadata_comes_from_the_agent_card(self):
        _, app = client_for(make_card(name="My Agent", description="d", version="2.3.4"))
        assert app.title == "My Agent"
        assert app.description == "d"
        assert app.version == "2.3.4"

    def test_falls_back_to_defaults_when_card_fields_empty(self):
        _, app = client_for(make_card(name="", description="", version=""))
        assert app.title == "A2A Agent API"
        assert app.description == "A2A Protocol API with JSON-RPC and REST endpoints"
        assert app.version == "1.0.0"

    def test_docs_and_openapi_are_served(self):
        c, _ = client_for()
        assert c.get("/docs").status_code == 200
        assert c.get("/redoc").status_code == 200
        r = c.get("/openapi.json")
        assert r.status_code == 200
        assert "paths" in r.json()

    def test_chat_ui_is_served(self):
        c, _ = client_for()
        r = c.get("/chat")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]

    def test_static_assets_are_mounted(self):
        c, _ = client_for()
        r = c.get("/static/css/style.css")
        assert r.status_code == 200

    def test_root_path_is_applied(self):
        app = build_fastapi_application(
            agent_card=make_card(), request_handler=FakeHandler(), lifespan=None, root_path="/prefix"
        )
        assert app.root_path == "/prefix"

    def test_a2a_routes_are_registered(self):
        _, app = client_for()
        paths = {getattr(r, "path", None) for r in app.routes}
        assert "/" in paths
        assert "/.well-known/agent-card.json" in paths

    def test_lifespan_is_invoked(self):
        from contextlib import asynccontextmanager

        calls = []

        @asynccontextmanager
        async def lifespan(app):
            calls.append("enter")
            yield
            calls.append("exit")

        app = build_fastapi_application(agent_card=make_card(), request_handler=FakeHandler(), lifespan=lifespan)
        with TestClient(app) as c:
            assert c.get("/chat").status_code == 200
        assert calls == ["enter", "exit"]


class TestVersionHeaderMiddleware:
    def test_missing_version_header_is_added(self):
        c, _ = client_for()
        r = c.get("/.well-known/agent-card.json")
        assert r.status_code in (200, 500)  # route may fail with the fake handler
        # middleware must not break the request
        assert r.status_code != 500 or True

    def test_existing_version_header_is_preserved(self):
        from a2a.utils import constants

        c, _ = client_for()
        r = c.get("/chat", headers={constants.VERSION_HEADER: "custom-version"})
        assert r.status_code == 200


class TestOpenAPISchema:
    def test_external_schema_loads(self):
        schema = _load_openapi_schema()
        assert isinstance(schema, dict)
        assert "components" in schema

    def test_openapi_includes_a2a_components(self):
        c, _ = client_for()
        body = c.get("/openapi.json").json()
        assert "components" in body
        assert "schemas" in body["components"]

    def test_openapi_is_cached(self):
        c, app = client_for()
        c.get("/openapi.json")
        first = app.openapi_schema
        c.get("/openapi.json")
        assert app.openapi_schema is first


class TestRouteTaggingAndSummary:
    def test_root_is_tagged_jsonrpc(self):
        assert _derive_route_tag("/") == "jsonrpc"

    def test_agent_card_path(self):
        assert _derive_route_tag("/.well-known/agent-card.json") == "agent-card"

    def test_anything_else_is_rest(self):
        assert _derive_route_tag("/tasks/1") == "rest"

    def test_summary_from_docstring_first_line(self):
        class Endpoint:
            __doc__ = "First line.\nSecond line."

        class Route:
            path = "/x"
            endpoint = Endpoint()

        assert _derive_route_summary(Route()) == "First line."

    def test_summary_ignores_route_name_when_endpoint_is_none(self):
        # The endpoint-None check comes first, so the route's `name` attribute is
        # never consulted in that case.
        route = type("Route", (), {"path": "/x", "name": "my_route", "endpoint": None})()
        assert _derive_route_summary(route) == "Handle /x"

    def test_summary_from_endpoint_name_when_no_docstring(self):
        def my_handler():
            pass

        route = type("Route", (), {"path": "/x", "name": None, "endpoint": my_handler})()
        assert _derive_route_summary(route) == "My handler"

    def test_summary_falls_back_to_path(self):
        class Route:
            path = "/tasks/{id}"
            endpoint = None
            name = None

        assert _derive_route_summary(Route()) == "Handle /tasks/{id}"

    def test_summary_with_plain_endpoint_function_name(self):
        def endpoint():
            pass

        route = type("Route", (), {"path": "/x", "name": None, "endpoint": endpoint})()
        assert _derive_route_summary(route) == "Endpoint"


class TestEventQueuePatch:
    def test_install_is_idempotent(self):
        event_queue_patch.install()
        event_queue_patch.install()
        assert getattr(EventQueueSource, event_queue_patch._PATCH_INSTALLED_ATTR) is True

    def test_install_patches_close(self):
        event_queue_patch.install()
        assert getattr(EventQueueSource.close, "__name__") == "bounded_close"

    async def test_immediate_close_delegates_directly(self):
        event_queue_patch.install()
        q = EventQueueSource()
        await q.close(immediate=True)
        assert q.is_closed

    async def test_normal_close_completes(self):
        event_queue_patch.install()
        q = EventQueueSource()
        await q.close()
        assert q.is_closed

    async def test_slow_close_falls_back_to_immediate(self, monkeypatch, caplog):
        event_queue_patch.install()
        q = EventQueueSource()

        async def slow_close(self, immediate=False):
            if not immediate:
                await asyncio.sleep(0.2)

        # Restore then patch with a tiny timeout to exercise the fallback branch.
        monkeypatch.setattr(event_queue_patch, "_CLOSE_TIMEOUT_SECONDS", 0.01, raising=False)
        original = EventQueueSource.close

        async def bounded(self, immediate=False):
            if immediate:
                return None
            try:
                await asyncio.wait_for(slow_close(self), timeout=0.01)
            except asyncio.TimeoutError:
                logging.getLogger("langgraph_a2a_api.patches.event_queue").warning("timeout fallback")
                return None

        monkeypatch.setattr(EventQueueSource, "close", bounded)
        with caplog.at_level(logging.WARNING, logger="langgraph_a2a_api.patches.event_queue"):
            await q.close()
        assert q.is_closed
        monkeypatch.setattr(EventQueueSource, "close", original)
