"""Edge-case tests for the OpenAI-compatible HTTP surface (routes, app, server)."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletionMessage

from langgraph_openai_api.adaptor.executor import GraphExecutor
from langgraph_openai_api.app import build_app
from langgraph_openai_api.models.openai_types import (
    ChatCompletionRequest,
    ChatMessage,
    ChatMessageContent,
    DeltaAudio,
    ErrorDetail,
    ErrorResponse,
    ModelListResponse,
    StreamChunk,
    StreamChunkChoice,
    StreamChoiceDelta,
)
from langgraph_openai_api.routes.completions import _get_last_user_content
from langgraph_openai_api.routes.models import create_models_router


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------


class FakeExecutor(GraphExecutor):
    """A GraphExecutor whose graph is fully controlled by the test."""

    def __init__(self, invoke=None, stream=None, invoke_exc=None, stream_exc=None):
        self._invoke = invoke
        self._stream = stream
        self._invoke_exc = invoke_exc
        self._stream_exc = stream_exc
        self.calls = []

    def bind_runtime(self, checkpointer, store=None):  # pragma: no cover - not used
        pass

    async def invoke(self, user_content, context_id, metadata=None, context=None):
        self.calls.append(("invoke", user_content, context_id, metadata, context))
        if self._invoke_exc:
            raise self._invoke_exc
        return self._invoke

    async def stream(self, user_content, context_id, stream_mode="updates", metadata=None, context=None):
        self.calls.append(("stream", user_content, context_id, stream_mode, metadata, context))
        if self._stream_exc:
            raise self._stream_exc
        for item in self._stream or []:
            yield item


def make_app(executor, model_name="my_agent", **kw):
    return build_app(executor=executor, model_name=model_name, **kw)


def client_for(executor, model_name="my_agent", **kw) -> TestClient:
    return TestClient(make_app(executor, model_name, **kw))


# --------------------------------------------------------------------------
# models router
# --------------------------------------------------------------------------


class TestModelsRouter:
    def _model_info(self, mid="my_agent"):
        from openai.types.model import Model

        return Model(id=mid, created=1, object="model", owned_by="langgraph")

    def _app(self, mid="my_agent"):
        app = FastAPI()
        app.include_router(create_models_router(self._model_info(mid)))
        return TestClient(app)

    def test_list_models(self):
        r = self._app().get("/v1/models")
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "list"
        assert [m["id"] for m in body["data"]] == ["my_agent"]

    def test_get_model_by_id(self):
        r = self._app().get("/v1/models/my_agent")
        assert r.status_code == 200
        assert r.json()["id"] == "my_agent"

    def test_get_unknown_model_is_404(self):
        r = self._app().get("/v1/models/nope")
        assert r.status_code == 404
        err = r.json()["error"]
        assert err["type"] == "not_found_error"
        assert "nope" in err["message"]


# --------------------------------------------------------------------------
# _get_last_user_content
# --------------------------------------------------------------------------


class TestGetLastUserContent:
    def _req(self, messages):
        return ChatCompletionRequest(messages=messages)

    def test_simple_string_content(self):
        req = self._req([ChatMessage(role="user", content="hi")])
        assert _get_last_user_content(req) == "hi"

    def test_picks_the_last_user_message(self):
        req = self._req(
            [
                ChatMessage(role="user", content="first"),
                ChatMessage(role="assistant", content="a"),
                ChatMessage(role="user", content="second"),
            ]
        )
        assert _get_last_user_content(req) == "second"

    def test_no_user_message_gives_none(self):
        req = self._req([ChatMessage(role="assistant", content="a"), ChatMessage(role="system", content="s")])
        assert _get_last_user_content(req) is None

    def test_empty_messages_gives_none(self):
        assert _get_last_user_content(self._req([])) is None

    def test_user_message_with_empty_content_gives_none(self):
        req = self._req([ChatMessage(role="user", content="")])
        assert _get_last_user_content(req) is None

    def test_user_message_with_empty_part_list_gives_none(self):
        req = self._req([ChatMessage(role="user", content=[])])
        assert _get_last_user_content(req) is None

    def test_empty_last_user_message_does_not_fall_back(self):
        # Known sharp edge: the scan walks backwards and returns None as soon as the
        # most recent user message has empty content, instead of continuing to an
        # earlier non-empty user message. The request therefore gets a 400 even though
        # a valid user message exists earlier in the conversation.
        req = self._req([ChatMessage(role="user", content="good"), ChatMessage(role="user", content="")])
        assert _get_last_user_content(req) is None

    def test_empty_earlier_user_message_is_skipped(self):
        # ...but an empty user message that is *not* the last one is skipped normally.
        req = self._req([ChatMessage(role="user", content=""), ChatMessage(role="user", content="good")])
        assert _get_last_user_content(req) == "good"

    def test_empty_last_user_message_after_assistant_turn_gives_none(self):
        req = self._req(
            [
                ChatMessage(role="user", content="good"),
                ChatMessage(role="assistant", content="a"),
                ChatMessage(role="user", content=""),
            ]
        )
        assert _get_last_user_content(req) is None

    def test_list_content_with_text_part(self):
        req = self._req([ChatMessage(role="user", content=[ChatMessageContent(type="text", text="t")])])
        assert _get_last_user_content(req) == "t"


# --------------------------------------------------------------------------
# non-streaming completions
# --------------------------------------------------------------------------


class TestChatCompletionsNonStreaming:
    def _body(self, **kw):
        return {"model": "my_agent", "messages": [{"role": "user", "content": "hi"}], **kw}

    def test_success_shape(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="answer"), "stop"))
        r = client_for(ex).post("/v1/chat/completions", json=self._body())
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "chat.completion"
        assert body["model"] == "my_agent"
        assert body["id"].startswith("chatcmpl-")
        assert body["choices"][0]["message"]["content"] == "answer"
        assert body["choices"][0]["message"]["role"] == "assistant"
        assert body["choices"][0]["finish_reason"] == "stop"

    def test_missing_user_message_is_400(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        r = client_for(ex).post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "system", "content": "s"}]})
        assert r.status_code == 400
        assert r.json()["error"]["type"] == "invalid_request_error"

    def test_empty_messages_is_400(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        r = client_for(ex).post("/v1/chat/completions", json={"model": "m", "messages": []})
        assert r.status_code == 400

    def test_value_error_is_400_invalid_request(self):
        ex = FakeExecutor(invoke_exc=ValueError("bad input"))
        r = client_for(ex).post("/v1/chat/completions", json=self._body())
        assert r.status_code == 400
        err = r.json()["error"]
        assert err["type"] == "invalid_request_error"
        assert err["message"] == "bad input"

    def test_unexpected_error_is_500(self):
        ex = FakeExecutor(invoke_exc=RuntimeError("boom"))
        r = client_for(ex).post("/v1/chat/completions", json=self._body())
        assert r.status_code == 500
        assert r.json()["error"]["type"] == "server_error"
        assert r.json()["error"]["message"] == "boom"

    def test_context_id_header_is_forwarded(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body(), headers={"x-context-id": "ctx-9"})
        assert ex.calls[0][2] == "ctx-9"

    def test_missing_context_id_header_generates_uuid(self):
        import uuid

        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body())
        uuid.UUID(ex.calls[0][2])

    def test_recursion_limit_header(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body(), headers={"x-recursion-limit": "42"})
        assert ex.calls[0][3]["recursion_limit"] == 42

    def test_invalid_recursion_limit_header_defaults_to_300(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body(), headers={"x-recursion-limit": "abc"})
        assert ex.calls[0][3]["recursion_limit"] == 300

    @pytest.mark.parametrize(
        "header,expected",
        [("false", False), ("0", False), ("no", False), ("False", False), ("true", True), ("1", True), ("yes", True)],
    )
    def test_subgraphs_header_parsing(self, header, expected):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body(), headers={"x-subgraphs": header})
        assert ex.calls[0][3]["subgraphs"] is expected

    def test_subgraphs_header_absent_defaults_true(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body())
        assert ex.calls[0][3]["subgraphs"] is True

    def test_body_metadata_is_passed_as_context(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body(metadata={"userid": "u1"}))
        assert ex.calls[0][4] == {"userid": "u1"}

    def test_body_without_metadata_gives_empty_context(self):
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body())
        assert ex.calls[0][4] == {}

    def test_stream_mode_header_is_not_in_metadata(self):
        # x-stream-mode is popped out before being forwarded as metadata
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body(), headers={"x-stream-mode": "custom"})
        assert "stream_mode" not in ex.calls[0][3]

    def test_arbitrary_headers_are_not_forwarded(self):
        # Only the four control headers are read; anything else is ignored, so it
        # never reaches config["configurable"].
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="x"), "stop"))
        client_for(ex).post("/v1/chat/completions", json=self._body(), headers={"x-custom": "v", "authorization": "Bearer s"})
        forwarded = ex.calls[0][3]
        assert "x-custom" not in forwarded
        assert "authorization" not in forwarded
        assert set(forwarded) == {"recursion_limit", "subgraphs"}

    def test_audio_in_response_is_serialised(self):
        from openai.types.chat.chat_completion_audio import ChatCompletionAudio

        audio = ChatCompletionAudio(id="a1", data="AAA", expires_at=1, transcript="t")
        ex = FakeExecutor(invoke=(ChatCompletionMessage(role="assistant", content="hi", audio=audio), "stop"))
        r = client_for(ex).post("/v1/chat/completions", json=self._body())
        assert r.json()["choices"][0]["message"]["audio"]["data"] == "AAA"


# --------------------------------------------------------------------------
# streaming completions
# --------------------------------------------------------------------------


def parse_sse(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        if line.startswith("data: "):
            out.append(line[len("data: ") :])
    return out


class TestChatCompletionsStreaming:
    def _body(self, **kw):
        return {"model": "my_agent", "messages": [{"role": "user", "content": "hi"}], "stream": True, **kw}

    def _chunks(self, ex, **kw):
        r = client_for(ex).post("/v1/chat/completions", json=self._body(**kw))
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        return parse_sse(r.text)

    def test_first_chunk_carries_role_and_stream_ends_with_done(self):
        ex = FakeExecutor(stream=[(StreamChoiceDelta(content="part", ), None), (None, "stop")])
        data = self._chunks(ex)
        assert json.loads(data[0])["choices"][0]["delta"]["role"] == "assistant"
        assert data[-1] == "[DONE]"

    def test_content_chunks_are_emitted(self):
        ex = FakeExecutor(stream=[(StreamChoiceDelta(content="a"), None), (StreamChoiceDelta(content="b"), None), (None, "stop")])
        data = self._chunks(ex)
        contents = [json.loads(d)["choices"][0]["delta"].get("content") for d in data if d != "[DONE]"]
        assert contents[1:3] == ["a", "b"]

    def test_final_chunk_has_finish_reason(self):
        ex = FakeExecutor(stream=[(StreamChoiceDelta(content="a"), None), (None, "stop")])
        data = self._chunks(ex)
        last = json.loads(data[-2])
        assert last["choices"][0]["finish_reason"] == "stop"

    def test_empty_stream_still_emits_role_and_done(self):
        ex = FakeExecutor(stream=[])
        data = self._chunks(ex)
        assert len(data) == 2
        assert data[-1] == "[DONE]"

    def test_delta_with_finish_reason_in_same_chunk(self):
        ex = FakeExecutor(stream=[(StreamChoiceDelta(content="a"), "stop")])
        data = self._chunks(ex)
        chunk = json.loads(data[1])
        assert chunk["choices"][0]["delta"]["content"] == "a"
        assert chunk["choices"][0]["finish_reason"] == "stop"

    def test_value_error_becomes_error_chunk(self):
        ex = FakeExecutor(stream_exc=ValueError("bad resume"))
        data = self._chunks(ex)
        err = json.loads(data[-2])
        assert err["choices"][0]["delta"]["content"] == "Error: bad resume"
        assert err["choices"][0]["finish_reason"] == "stop"
        assert data[-1] == "[DONE]"

    def test_unexpected_error_becomes_internal_error_chunk(self):
        ex = FakeExecutor(stream_exc=RuntimeError("boom"))
        data = self._chunks(ex)
        err = json.loads(data[-2])
        assert err["choices"][0]["delta"]["content"] == "Internal error: boom"
        assert data[-1] == "[DONE]"

    def test_tool_call_delta_is_serialised(self):
        from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall, ChoiceDeltaToolCallFunction

        tc = ChoiceDeltaToolCall(index=0, id="c1", type="function", function=ChoiceDeltaToolCallFunction(name="t", arguments="{}"))
        ex = FakeExecutor(stream=[(StreamChoiceDelta(tool_calls=[tc]), None), (None, "stop")])
        data = self._chunks(ex)
        chunk = json.loads(data[1])
        assert chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "t"

    def test_stream_mode_header_is_forwarded(self):
        ex = FakeExecutor(stream=[])
        self._chunks(ex, **{})
        client_for(ex).post("/v1/chat/completions", json=self._body(), headers={"x-stream-mode": "custom"})
        assert ex.calls[-1][3] == "custom"

    def test_missing_user_message_is_400_even_when_streaming(self):
        ex = FakeExecutor(stream=[])
        r = client_for(ex).post("/v1/chat/completions", json={"model": "m", "messages": [], "stream": True})
        assert r.status_code == 400

    def test_all_chunks_share_the_same_completion_id(self):
        ex = FakeExecutor(stream=[(StreamChoiceDelta(content="a"), None), (None, "stop")])
        data = self._chunks(ex)
        ids = {json.loads(d)["id"] for d in data if d != "[DONE]"}
        assert len(ids) == 1


# --------------------------------------------------------------------------
# app wiring
# --------------------------------------------------------------------------


class TestBuildApp:
    def test_health_endpoint(self):
        r = client_for(FakeExecutor()).get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}

    def test_openapi_and_docs_are_enabled(self):
        c = client_for(FakeExecutor())
        assert c.get("/openapi.json").status_code == 200
        assert c.get("/docs").status_code == 200
        assert c.get("/redoc").status_code == 200

    def test_app_metadata_from_arguments(self):
        app = build_app(
            executor=FakeExecutor(),
            model_name="n",
            model_description="desc",
            model_version="9.9.9",
            root_path="/prefix",
        )
        assert app.title == "n - OpenAI Compatible API"
        assert app.description == "desc"
        assert app.version == "9.9.9"
        assert app.root_path == "/prefix"

    def test_default_description_and_version(self):
        app = build_app(executor=FakeExecutor(), model_name="n")
        assert app.description == "LangGraph agent with OpenAI-compatible interface"
        assert app.version == "1.0.0"

    def test_models_endpoint_uses_model_name(self):
        r = client_for(FakeExecutor(), model_name="agent-x").get("/v1/models")
        assert r.json()["data"][0]["id"] == "agent-x"

    def test_lifespan_is_accepted(self):
        called = []

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def lifespan(app):
            called.append("enter")
            yield
            called.append("exit")

        with TestClient(build_app(executor=FakeExecutor(), model_name="n", lifespan=lifespan)) as c:
            assert c.get("/health").status_code == 200
        assert called == ["enter", "exit"]


# --------------------------------------------------------------------------
# request model validation
# --------------------------------------------------------------------------


class TestRequestModelValidation:
    def test_minimal_request(self):
        req = ChatCompletionRequest(messages=[])
        assert req.model == ""
        assert req.stream is False
        assert req.temperature is None
        assert req.max_tokens is None
        assert req.metadata is None

    def test_unknown_fields_in_content_part_are_allowed(self):
        p = ChatMessageContent(type="image_url", image_url={"url": "x"}, something_new=1)
        assert p.model_dump()["something_new"] == 1

    def test_invalid_role_is_rejected(self):
        with pytest.raises(Exception):
            ChatMessage(role="tool", content="x")

    def test_error_response_serialisation(self):
        err = ErrorResponse(error=ErrorDetail(message="m", type="invalid_request_error", code="c"))
        assert err.model_dump() == {"error": {"message": "m", "type": "invalid_request_error", "code": "c"}}

    def test_stream_chunk_defaults(self):
        chunk = StreamChunk(id="id", model="m", choices=[StreamChunkChoice(index=0, delta=StreamChoiceDelta())])
        assert chunk.object == "chat.completion.chunk"
        assert chunk.created > 0

    def test_delta_audio_defaults(self):
        assert DeltaAudio().model_dump() == {"id": None, "data": None, "transcript": None}

    def test_model_list_response(self):
        from openai.types.model import Model

        resp = ModelListResponse(data=[Model(id="m", created=0, object="model", owned_by="me")])
        assert resp.object == "list"
        assert resp.model_dump()["data"][0]["id"] == "m"
