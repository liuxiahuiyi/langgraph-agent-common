"""Edge-case tests for ``langgraph_openai_api.adaptor.executor`` using a fake graph."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command, Interrupt, Overwrite, StateSnapshot

from langgraph_openai_api.adaptor.executor import GraphExecutor


def snapshot(interrupts=(), tasks=(), values=None) -> StateSnapshot:
    return StateSnapshot(
        values=values if values is not None else {},
        next=(),
        config=None,
        metadata=None,
        created_at=None,
        parent_config=None,
        tasks=tuple(tasks),
        interrupts=tuple(interrupts),
    )


class FakeGraph:
    """Minimal stand-in for a CompiledStateGraph."""

    def __init__(
        self,
        name="fake_graph",
        invoke_result=None,
        state=None,
        state_seq=None,
        stream_items=None,
        stream_exc=None,
        invoke_exc=None,
    ):
        self._name = name
        self.invoke_result = invoke_result if invoke_result is not None else {"messages": []}
        self.state = state if state is not None else snapshot()
        # state_seq: successive aget_state() results, so tests can have "no pending
        # interrupts at prepare time, interrupts afterwards".
        self.state_seq = list(state_seq) if state_seq is not None else None
        self.state_calls = 0
        self.last_state_call = None
        self.stream_items = stream_items or []
        self.stream_exc = stream_exc
        self.invoke_exc = invoke_exc
        self.invocations = []
        self.astream_calls = []
        self.runtime = None
        self.config = {}

    def get_name(self):
        return self._name

    def copy(self, runtime):
        # The real CompiledStateGraph.copy() returns a new object carrying the same
        # recording lists, so the test can keep asserting on the original instance.
        clone = FakeGraph(
            name=self._name,
            invoke_result=self.invoke_result,
            state=self.state,
            stream_items=self.stream_items,
            stream_exc=self.stream_exc,
            invoke_exc=self.invoke_exc,
        )
        clone.runtime = runtime
        clone._origin = self
        clone.invocations = self.invocations
        clone.astream_calls = self.astream_calls
        clone.state_seq = self.state_seq
        clone.state_calls = self.state_calls
        return clone

    async def ainvoke(self, inputs, config=None, context=None):
        self.invocations.append((inputs, config, context))
        if self.invoke_exc:
            raise self.invoke_exc
        return self.invoke_result

    async def aget_state(self, config, subgraphs=False):
        self.last_state_call = (config, subgraphs)
        # mirror onto the original instance so tests can assert on it
        if getattr(self, "_origin", None) is not None:
            self._origin.last_state_call = (config, subgraphs)
        self.state_calls += 1
        if self.state_seq is not None:
            idx = min(self.state_calls - 1, len(self.state_seq) - 1)
            return self.state_seq[idx]
        return self.state

    async def astream(self, inputs, config=None, context=None, stream_mode="updates", subgraphs=True):
        self.astream_calls.append((inputs, config, context, stream_mode, subgraphs))
        if self.stream_exc:
            raise self.stream_exc
        for item in self.stream_items:
            yield item


class TestBindRuntime:
    def test_requires_bind_before_use(self):
        ex = GraphExecutor(FakeGraph())
        assert ex.graph_with_ck is None

    def test_bind_runtime_without_store(self):
        g = FakeGraph()
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        assert ex.graph_with_ck is not None
        assert ex.graph_with_ck.runtime == {"checkpointer": "CK"}

    def test_bind_runtime_with_store(self):
        ex = GraphExecutor(FakeGraph())
        ex.bind_runtime("CK", "STORE")
        assert ex.graph_with_ck.runtime == {"checkpointer": "CK", "store": "STORE"}


class TestBuildConfig:
    def test_metadata_control_keys_are_popped(self):
        ex = GraphExecutor(FakeGraph(name="My Graph"))
        config, subgraphs = ex._build_config("ctx1", {"subgraphs": False, "recursion_limit": 42, "extra": "v"})
        assert subgraphs is False
        assert config["recursion_limit"] == 42
        assert config["configurable"]["thread_id"] == "ctx1"
        assert config["configurable"]["graph_id"] == "My Graph"
        assert config["configurable"]["assistant_id"] == "My Graph"
        assert config["configurable"]["extra"] == "v"
        assert "subgraphs" not in config["configurable"]
        assert "recursion_limit" not in config["configurable"]

    def test_recursion_limit_is_coerced_from_string(self):
        ex = GraphExecutor(FakeGraph())
        config, _ = ex._build_config("c", {"subgraphs": True, "recursion_limit": "12"})
        assert config["recursion_limit"] == 12

    def test_non_control_metadata_is_copied_not_aliased(self):
        ex = GraphExecutor(FakeGraph())
        md = {"subgraphs": True, "recursion_limit": 1, "k": "v"}
        config, _ = ex._build_config("c", md)
        config["configurable"]["k"] = "changed"
        assert md["k"] == "v"


class TestNormalizeMessages:
    def test_none_gives_empty_list(self):
        assert GraphExecutor(FakeGraph())._normalize_messages(None) == []

    def test_list_passthrough(self):
        msgs = [HumanMessage(content="x", id="1")]
        assert GraphExecutor(FakeGraph())._normalize_messages(msgs) == msgs

    def test_overwrite_is_unwrapped(self):
        msgs = [AIMessage(content="a", id="2")]
        assert GraphExecutor(FakeGraph())._normalize_messages(Overwrite(value=msgs)) == msgs

    def test_non_list_gives_empty_list(self):
        assert GraphExecutor(FakeGraph())._normalize_messages("nope") == []
        assert GraphExecutor(FakeGraph())._normalize_messages(5) == []


class TestPrepareInputs:
    async def test_no_interrupts_builds_human_message(self):
        ex = GraphExecutor(FakeGraph())
        ex.bind_runtime("CK")
        config, subgraphs = ex._build_config("ctx", {"subgraphs": True, "recursion_limit": 5})
        inputs = await ex._prepare_inputs("hello", config, subgraphs)
        assert list(inputs.keys()) == ["messages"]
        assert isinstance(inputs["messages"][0], HumanMessage)
        assert inputs["messages"][0].content == "hello"

    async def test_no_interrupts_with_list_content(self):
        ex = GraphExecutor(FakeGraph())
        ex.bind_runtime("CK")
        config, subgraphs = ex._build_config("ctx", {"subgraphs": True, "recursion_limit": 5})
        content = [{"type": "text", "text": "t"}]
        inputs = await ex._prepare_inputs(content, config, subgraphs)
        assert inputs["messages"][0].content == content

    async def test_pending_interrupt_without_valid_resume_raises(self):
        g = FakeGraph(state=snapshot(interrupts=[Interrupt(value="ask", id="i1")]))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        config, subgraphs = ex._build_config("ctx", {"subgraphs": True, "recursion_limit": 5})
        with pytest.raises(ValueError, match="pending interrupts requiring a valid resume payload"):
            await ex._prepare_inputs("plain text", config, subgraphs)

    async def test_resume_payload_must_address_all_interrupt_ids(self):
        g = FakeGraph(state=snapshot(interrupts=[Interrupt(value="a", id="i1"), Interrupt(value="b", id="i2")]))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        config, subgraphs = ex._build_config("ctx", {"subgraphs": True, "recursion_limit": 5})
        payload = json.dumps([{"hitl_id": "i1", "decisions": [{"type": "approve"}]}])
        with pytest.raises(ValueError, match="must address all pending interrupt IDs"):
            await ex._prepare_inputs(payload, config, subgraphs)

    async def test_valid_resume_payload_builds_command(self):
        g = FakeGraph(state=snapshot(interrupts=[Interrupt(value="a", id="i1")]))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        config, subgraphs = ex._build_config("ctx", {"subgraphs": True, "recursion_limit": 5})
        payload = json.dumps([{"hitl_id": "i1", "decisions": [{"type": "approve"}]}])
        inputs = await ex._prepare_inputs(payload, config, subgraphs)
        assert isinstance(inputs, Command)
        assert inputs.resume == {"i1": {"decisions": [{"type": "approve"}]}}


class TestInvoke:
    async def test_uninitialised_runtime_raises(self):
        ex = GraphExecutor(FakeGraph())
        with pytest.raises(RuntimeError, match="Call bind_runtime first"):
            await ex.invoke("hi", "ctx")

    async def test_returns_last_ai_message(self):
        g = FakeGraph(invoke_result={"messages": [HumanMessage(content="q", id="1"), AIMessage(content="answer", id="2")]})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        msg, finish = await ex.invoke("q", "ctx")
        assert msg.content == "answer"
        assert finish == "stop"

    async def test_remove_message_is_filtered_out(self):
        g = FakeGraph(
            invoke_result={
                "messages": [AIMessage(content="real", id="1"), RemoveMessage(id="gone")]
            }
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        msg, _ = await ex.invoke("q", "ctx")
        assert msg.content == "real"

    async def test_no_messages_gives_empty_content(self):
        g = FakeGraph(invoke_result={"messages": []})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        msg, finish = await ex.invoke("q", "ctx")
        assert msg.content == ""
        assert finish == "stop"

    async def test_last_message_not_ai_gives_empty_content(self):
        g = FakeGraph(invoke_result={"messages": [HumanMessage(content="only human", id="1")]})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        msg, _ = await ex.invoke("q", "ctx")
        assert msg.content == ""

    async def test_interrupts_are_serialised_into_content(self):
        # No pending interrupts when the input is prepared, one appears after invoke.
        g = FakeGraph(
            invoke_result={"messages": []},
            state_seq=[
                snapshot(),
                snapshot(interrupts=[Interrupt(value={"action_requests": []}, id="i1")]),
            ],
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        msg, finish = await ex.invoke("q", "ctx")
        payload = json.loads(msg.content)
        assert payload == [{"hitl_id": "i1", "content": {"action_requests": []}}]
        assert finish == "stop"

    async def test_recursion_error_becomes_assistant_text(self):
        g = FakeGraph(invoke_exc=GraphRecursionError("too deep"))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        msg, finish = await ex.invoke("q", "ctx")
        assert msg.content == "too deep"
        assert finish == "stop"

    async def test_metadata_and_context_are_forwarded(self):
        g = FakeGraph(invoke_result={"messages": []})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        await ex.invoke("q", "ctx", metadata={"subgraphs": False, "recursion_limit": 7, "u": "v"}, context={"user": "u1"})
        inputs, config, context = g.invocations[0]
        assert config["recursion_limit"] == 7
        assert context == {"user": "u1"}

    async def test_none_metadata_defaults_are_applied(self):
        g = FakeGraph(invoke_result={"messages": []})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        await ex.invoke("q", "ctx")
        _, config, context = g.invocations[0]
        assert config["recursion_limit"] == 300
        assert context == {}
        assert g.last_state_call[1] is True  # subgraphs default True

    async def test_partial_metadata_uses_defaults_for_missing_keys(self):
        g = FakeGraph(invoke_result={"messages": []})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        await ex.invoke("q", "ctx", metadata={"subgraphs": False})
        _, config, _ = g.invocations[0]
        assert config["recursion_limit"] == 300
        assert g.last_state_call[1] is False

    async def test_last_state_call_is_recorded_on_original_graph(self):
        g = FakeGraph(invoke_result={"messages": []})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        await ex.invoke("q", "ctx")
        assert g.last_state_call is not None
        assert g.last_state_call[1] is True

    async def test_invalid_recursion_limit_falls_back_to_default(self):
        g = FakeGraph(invoke_result={"messages": []})
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        await ex.invoke("q", "ctx", metadata={"recursion_limit": "not-a-number"})
        _, config, _ = g.invocations[0]
        assert config["recursion_limit"] == 300

    async def test_pending_interrupt_with_bad_resume_raises_value_error(self):
        g = FakeGraph(state=snapshot(interrupts=[Interrupt(value="a", id="i1")]))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        with pytest.raises(ValueError):
            await ex.invoke("plain", "ctx")


class TestStreamUpdatesMode:
    async def test_uninitialised_runtime_raises(self):
        ex = GraphExecutor(FakeGraph())
        with pytest.raises(RuntimeError, match="Call bind_runtime first"):
            async for _ in ex.stream("hi", "ctx"):
                pass

    async def test_streams_ai_message_deltas(self):
        g = FakeGraph(
            stream_items=[
                ("space", {"node": {"messages": [AIMessage(content="part1", id="1")]}}),
                ("space", {"node": {"messages": [AIMessage(content="part2", id="2")]}}),
            ]
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        contents = [d.content for d, _ in chunks if d]
        assert contents == ["part1", "part2"]
        assert chunks[-1] == (None, "stop")

    async def test_empty_updates_are_skipped(self):
        g = FakeGraph(stream_items=[("space", {"node": {}}), ("space", {"node": None})])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert chunks == [(None, "stop")]

    async def test_interrupt_step_breaks_out_and_reports_interrupts(self):
        # langgraph emits the interrupts as a non-empty tuple under "__interrupt__".
        g = FakeGraph(
            stream_items=[("space", {"__interrupt__": (Interrupt(value="ask", id="i1"),)})],
            state_seq=[snapshot(), snapshot(interrupts=[Interrupt(value="ask", id="i1")])],
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        delta, finish = chunks[0]
        assert json.loads(delta.content) == [{"hitl_id": "i1", "content": "ask"}]
        assert finish == "stop"

    @pytest.mark.parametrize("falsy_value", [{}, [], None, "", 0])
    async def test_interrupt_step_with_falsy_payload_is_not_detected(self, falsy_value):
        # Known limitation: `if not update: continue` runs *before* the
        # `step == "__interrupt__"` check, so a falsy interrupt payload is silently
        # skipped and the stream ends as if no interrupt had occurred. Real langgraph
        # sends a non-empty tuple, so this does not happen in practice - but it is a
        # sharp edge worth pinning.
        g = FakeGraph(
            stream_items=[("space", {"__interrupt__": falsy_value})],
            state_seq=[snapshot(), snapshot(interrupts=[Interrupt(value="ask", id="i1")])],
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert chunks == [(None, "stop")]

    async def test_interrupt_step_without_interrupts_yields_none_stop(self):
        g = FakeGraph(stream_items=[("space", {"__interrupt__": {}})], state=snapshot())
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert chunks == [(None, "stop")]

    async def test_recursion_error_yields_error_text_then_stops(self):
        g = FakeGraph(stream_exc=GraphRecursionError("deep"))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert chunks[0][0].content == "deep"
        assert chunks[0][1] == "stop"
        assert len(chunks) == 1

    async def test_remove_message_is_skipped_in_stream(self):
        g = FakeGraph(stream_items=[("space", {"n": {"messages": [AIMessage(content="keep", id="1"), RemoveMessage(id="x")]}})])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert [d.content for d, _ in chunks if d] == ["keep"]

    async def test_overwrite_messages_are_unwrapped(self):
        g = FakeGraph(stream_items=[("space", {"n": {"messages": Overwrite(value=[AIMessage(content="ow", id="1")])}})])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert [d.content for d, _ in chunks if d] == ["ow"]

    async def test_none_messages_are_tolerated(self):
        g = FakeGraph(stream_items=[("space", {"n": {"messages": None}})])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert chunks == [(None, "stop")]

    async def test_updates_after_interrupt_are_ignored(self):
        g = FakeGraph(
            stream_items=[
                ("space", {"__interrupt__": (Interrupt(value="v", id="i1"),)}),
                ("space", {"n": {"messages": [AIMessage(content="late", id="1")]}}),
            ],
            state_seq=[snapshot(), snapshot(interrupts=[Interrupt(value="v", id="i1")])],
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx")]
        assert all(d is None or "late" not in (d.content or "") for d, _ in chunks)

    async def test_stream_mode_and_subgraphs_are_forwarded(self):
        g = FakeGraph()
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        [c async for c in ex.stream("q", "ctx", stream_mode="updates", metadata={"subgraphs": False, "recursion_limit": 3})]
        _, _, _, stream_mode, subgraphs = g.astream_calls[0]
        assert stream_mode == "updates"
        assert subgraphs is False


class TestStreamCustomMode:
    async def test_string_custom_values_become_content(self):
        g = FakeGraph(stream_items=[("s", "custom text")])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert chunks[0][0].content == "custom text"
        assert chunks[-1] == (None, "stop")

    async def test_empty_custom_values_are_skipped(self):
        g = FakeGraph(stream_items=[("s", None), ("s", "")])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert chunks == [(None, "stop")]

    async def test_dict_custom_values_are_json_encoded(self):
        # a dict custom value becomes one non_standard part; langgraph_content_to_openai
        # json.dumps() each part and joins them, so the result is a single JSON object
        # (not a JSON array) when there is exactly one part.
        g = FakeGraph(stream_items=[("s", {"k": 1})])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert json.loads(chunks[0][0].content) == {"type": "non_standard", "value": {"k": 1}}

    async def test_pending_interrupts_are_reported(self):
        g = FakeGraph(
            stream_items=[],
            state_seq=[snapshot(), snapshot(interrupts=[Interrupt(value="ask", id="i1")])],
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert json.loads(chunks[0][0].content) == [{"hitl_id": "i1", "content": "ask"}]
        assert chunks[0][1] == "stop"

    async def test_final_ai_message_is_streamed_with_stop(self):
        g = FakeGraph(
            stream_items=[],
            state=snapshot(values={"messages": [HumanMessage(content="q", id="1"), AIMessage(content="final", id="2")]}),
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert chunks[0][0].content == "final"
        assert chunks[0][1] == "stop"

    async def test_final_human_message_is_not_streamed(self):
        g = FakeGraph(stream_items=[], state=snapshot(values={"messages": [HumanMessage(content="q", id="1")]}))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert chunks == [(None, "stop")]

    async def test_final_remove_message_is_not_streamed(self):
        g = FakeGraph(
            stream_items=[],
            state=snapshot(values={"messages": [AIMessage(content="x", id="1"), RemoveMessage(id="r")]}),
        )
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert chunks == [(None, "stop")]

    async def test_empty_state_values(self):
        g = FakeGraph(stream_items=[], state=snapshot(values={"messages": []}))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert chunks == [(None, "stop")]

    async def test_recursion_error_yields_text_and_returns(self):
        g = FakeGraph(stream_exc=GraphRecursionError("deep"))
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        chunks = [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert chunks[0][0].content == "deep"
        assert chunks[0][1] == "stop"
        assert len(chunks) == 1

    async def test_custom_stream_mode_is_forwarded(self):
        g = FakeGraph(stream_items=[])
        ex = GraphExecutor(g)
        ex.bind_runtime("CK")
        [c async for c in ex.stream("q", "ctx", stream_mode="custom")]
        assert g.astream_calls[0][3] == "custom"
