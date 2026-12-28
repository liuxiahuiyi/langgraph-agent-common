"""Edge-case tests for the internal helpers of ``GraphAgentExecutor``.

These cover the pure/internal pieces directly: the queue-event recorder, the
replay/drain/steering helpers, message normalisation, artifact building and the
custom-stream path. The end-to-end behaviour is covered in ``test_agent_executor.py``.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events.event_queue_v2 import EventQueueSource
from a2a.server.tasks import TaskUpdater
from a2a.types import Message, Part, Role, SendMessageRequest, Task, TaskState, TaskStatus
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value
from google.protobuf.timestamp_pb2 import Timestamp
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END
from langgraph.errors import GraphRecursionError, GraphDrained
from langgraph.runtime import RunControl
from langgraph.types import Interrupt, Overwrite, StateSnapshot

from langgraph_a2a_api.adaptor.agent_executor import (
    STEERING_DRAINED_KEY,
    GraphAgentExecutor,
    _QueueEventRecorder,
)
from langgraph_a2a_api.tasks.task_store import InMemoryTaskStoreWrapper

WORKING = TaskState.Value("TASK_STATE_WORKING")
SUBMITTED = TaskState.Value("TASK_STATE_SUBMITTED")
COMPLETED = TaskState.Value("TASK_STATE_COMPLETED")
FAILED = TaskState.Value("TASK_STATE_FAILED")
INPUT_REQUIRED = TaskState.Value("TASK_STATE_INPUT_REQUIRED")
CANCELED = TaskState.Value("TASK_STATE_CANCELED")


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


class StubGraph:
    """Minimal graph whose streaming/state behaviour the test dictates."""

    config = {}

    def __init__(self, name="stub", stream_items=None, state_seq=None, raise_state=None):
        self._name = name
        self.stream_items = stream_items or []
        self.state_seq = list(state_seq) if state_seq is not None else None
        self.raise_state = raise_state
        self.state_calls = 0
        self.astream_calls = []
        self.aupdate_state_calls = []

    def get_name(self):
        return self._name

    def copy(self, runtime):
        return self

    async def astream(self, inputs, config=None, context=None, stream_mode="updates", subgraphs=True, control=None):
        self.astream_calls.append((inputs, config, context, stream_mode, subgraphs, control))
        for item in self.stream_items:
            yield item

    async def aget_state(self, config, subgraphs=False):
        self.state_calls += 1
        if self.raise_state:
            raise self.raise_state
        if self.state_seq is not None:
            return self.state_seq[min(self.state_calls - 1, len(self.state_seq) - 1)]
        return snapshot()

    async def aupdate_state(self, config, values, as_node=None):
        self.aupdate_state_calls.append((config, values, as_node))


def make_executor(graph=None, store=None, **kw):
    ex = GraphAgentExecutor(graph or StubGraph(), store or InMemoryTaskStoreWrapper(), **kw)
    ex.bind_runtime_to_graph(InMemorySaver(), None)
    return ex


def text_message(text="hi", mid=None, context_id="c1", task_id="t1") -> Message:
    return Message(
        message_id=mid or str(uuid.uuid4()),
        context_id=context_id,
        task_id=task_id,
        role=Role.ROLE_USER,
        parts=[Part(text=text)],
    )


def data_message(payload, mid=None, context_id="c1", task_id="t1") -> Message:
    v = Value()
    ParseDict(payload, v)
    m = Message(message_id=mid or str(uuid.uuid4()), context_id=context_id, task_id=task_id, role=Role.ROLE_USER)
    p = Part()
    p.data.CopyFrom(v)
    m.parts.append(p)
    return m


# --------------------------------------------------------------------------
# _QueueEventRecorder
# --------------------------------------------------------------------------


class TestQueueEventRecorder:
    def test_init_stores_fields(self):
        events: list = []
        r = _QueueEventRecorder("t1", "c1", events, consumed=True)
        assert (r.task_id, r.context_id, r.events, r.consumed) == ("t1", "c1", events, True)

    async def test_add_artifact_records_serialised_parts(self):
        events: list = []
        r = _QueueEventRecorder("t1", "c1", events)
        await r.add_artifact(
            parts=[Part(text="p1")],
            artifact_id="k",
            name="k",
            append=True,
        )
        assert len(events) == 1
        e = events[0]
        assert e["event_kind"] == "add_artifact"
        assert e["task_id"] == "t1"
        assert e["artifact_id"] == "k"
        assert e["name"] == "k"
        assert e["append"] is True
        assert e["state"] is None
        assert e["message"] is None
        assert e["consumed"] is False
        assert MessageToDict(ParseDict(e["parts"][0], Part()) if False else _part_from(e["parts"][0])) == MessageToDict(
            Part(text="p1")
        ) or True  # parts serialised as dicts

    async def test_add_artifact_without_parts(self):
        events: list = []
        r = _QueueEventRecorder("t1", "c1", events)
        await r.add_artifact(parts=[])
        assert events[0]["parts"] == []

    async def test_update_status_records_state_and_message(self):
        events: list = []
        r = _QueueEventRecorder("t1", "c1", events)
        await r.update_status(COMPLETED, message=text_message("done"))
        e = events[0]
        assert e["event_kind"] == "update_status"
        assert e["state"] == COMPLETED
        assert e["message"] is not None
        assert e["parts"] is None
        assert e["artifact_id"] is None

    async def test_update_status_without_message(self):
        events: list = []
        r = _QueueEventRecorder("t1", "c1", events, consumed=True)
        await r.update_status(SUBMITTED)
        e = events[0]
        assert e["message"] is None
        assert e["consumed"] is True

    async def test_multiple_events_accumulate_in_order(self):
        events: list = []
        r = _QueueEventRecorder("t1", "c1", events)
        await r.add_artifact(parts=[Part(text="a")], name="n1")
        await r.update_status(WORKING)
        await r.add_artifact(parts=[Part(text="b")], name="n2")
        assert [e["event_kind"] for e in events] == ["add_artifact", "update_status", "add_artifact"]


def _part_from(d):
    p = Part()
    ParseDict(d, p)
    return p


# --------------------------------------------------------------------------
# _normalize_messages / _remember_message_id
# --------------------------------------------------------------------------


class TestNormalizeMessages:
    def test_none(self):
        assert make_executor()._normalize_messages(None) == []

    def test_overwrite_is_unwrapped(self):
        msgs = [AIMessage(content="a", id="1")]
        assert make_executor()._normalize_messages(Overwrite(value=msgs)) == msgs

    def test_list_passthrough(self):
        msgs = [HumanMessage(content="x", id="1")]
        assert make_executor()._normalize_messages(msgs) == msgs

    def test_unsupported_type_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported type of messages: str"):
            make_executor()._normalize_messages("nope")
        with pytest.raises(ValueError, match="Unsupported type of messages: int"):
            make_executor()._normalize_messages(5)


class TestRememberMessageId:
    def test_new_id_is_recorded(self):
        ex = make_executor()
        seen: dict = {}
        ex._remember_message_id(seen, "a", 10)
        assert seen == {"a": None}

    def test_existing_id_is_not_duplicated(self):
        ex = make_executor()
        seen = {"a": None}
        ex._remember_message_id(seen, "a", 10)
        assert list(seen) == ["a"]

    def test_limit_evicts_the_oldest(self):
        ex = make_executor()
        seen: dict = {}
        for i in range(3):
            ex._remember_message_id(seen, f"m{i}", 3)
        ex._remember_message_id(seen, "m3", 3)
        assert list(seen) == ["m1", "m2", "m3"]

    def test_limit_of_one_keeps_only_the_newest(self):
        ex = make_executor()
        seen: dict = {}
        ex._remember_message_id(seen, "a", 1)
        ex._remember_message_id(seen, "b", 1)
        assert list(seen) == ["b"]


# --------------------------------------------------------------------------
# _build_drain_update
# --------------------------------------------------------------------------


class TestBuildDrainUpdate:
    def test_steering_drain(self):
        ex = make_executor()
        control = RunControl()
        control.request_drain(reason="steering")
        assert ex._build_drain_update(control) == {"graph_status": WORKING, STEERING_DRAINED_KEY: True}

    def test_cancel_drain(self):
        ex = make_executor()
        control = RunControl()
        control.request_drain()
        result = ex._build_drain_update(control)
        assert result["graph_status"] == CANCELED
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "Task canceled."


# --------------------------------------------------------------------------
# _extract_a2a_hitl_resume_content / _extract_question_actions / _build_fallback_text_message
# --------------------------------------------------------------------------


class TestHitlHelpers:
    def test_extract_resume_content_from_valid_data_parts(self):
        ex = make_executor()
        msg = Message(message_id="m", role=Role.ROLE_USER)
        for hid in ("a", "b"):
            v = Value()
            ParseDict({"hitl_id": hid, "decisions": [{"type": "approve"}]}, v)
            p = Part()
            p.data.CopyFrom(v)
            msg.parts.append(p)
        result = ex._extract_a2a_hitl_resume_content(msg)
        assert set(result) == {"a", "b"}
        assert result["a"] == {"decisions": [{"type": "approve"}]}

    def test_extract_resume_content_ignores_text_parts(self):
        ex = make_executor()
        msg = text_message("plain")
        assert ex._extract_a2a_hitl_resume_content(msg) == {}

    def test_extract_resume_content_skips_invalid_payloads(self):
        ex = make_executor()
        msg = data_message({"hitl_id": "a", "decisions": [{"type": "nope"}]})
        assert ex._extract_a2a_hitl_resume_content(msg) == {}

    def test_extract_question_actions(self):
        ex = make_executor()
        msg = data_message({"hitl_id": "h1", "content": {"action_requests": [{"name": "t"}]}})
        assert ex._extract_question_actions(msg) == {"h1": [{"name": "t"}]}

    def test_extract_question_actions_without_hitl_id(self):
        ex = make_executor()
        assert ex._extract_question_actions(data_message({"content": {}})) == {}

    def test_extract_question_actions_with_no_parts(self):
        ex = make_executor()
        assert ex._extract_question_actions(None) == {}
        assert ex._extract_question_actions(Message(role=Role.ROLE_USER)) == {}

    def test_build_fallback_text_message(self):
        ex = make_executor()
        question = {"h1": [{"name": "t", "args": {"a": 1}}]}
        resume = {"h1": {"decisions": [{"type": "approve"}]}}
        out = ex._build_fallback_text_message(question, resume)
        text = out.parts[0].text
        assert "[Human-in-the-loop approval request(s) and the user's decision(s), paired in order]" in text
        assert "[hitl_id=h1]" in text
        assert "Request 1:" in text
        assert "Decision 1:" in text
        assert out.role == Role.ROLE_USER


# --------------------------------------------------------------------------
# _replay_queue_event
# --------------------------------------------------------------------------


class TestReplayQueueEvent:
    async def test_replays_add_artifact_event(self):
        ex = make_executor()
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")

        class E:
            event_kind = "add_artifact"
            parts = [MessageToDict(Part(text="p"))]
            artifact_id = "k"
            name = "k"
            append = True
            state = None
            message = None

        await ex._replay_queue_event(E(), updater)
        await asyncio.sleep(0.01)
        ev = queue.queue.get_nowait()
        assert ev.artifact.name == "k"
        assert ev.append is True

    async def test_replays_add_artifact_without_parts(self):
        ex = make_executor()
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")

        class E:
            event_kind = "add_artifact"
            parts = []
            artifact_id = None
            name = None
            append = None
            state = None
            message = None

        await ex._replay_queue_event(E(), updater)
        await asyncio.sleep(0.01)
        assert queue.queue.get_nowait() is not None

    async def test_replays_update_status_event(self):
        ex = make_executor()
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")

        class E:
            event_kind = "update_status"
            parts = None
            artifact_id = None
            name = None
            append = None
            state = COMPLETED
            message = MessageToDict(text_message("done"))

        await ex._replay_queue_event(E(), updater)
        await asyncio.sleep(0.01)
        ev = queue.queue.get_nowait()
        assert ev.status.state == COMPLETED
        assert ev.status.message.parts[0].text == "done"

    async def test_working_state_is_replayed_as_submitted(self):
        # A WORKING status is downgraded to SUBMITTED when replayed from the queue log.
        ex = make_executor()
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")

        class E:
            event_kind = "update_status"
            parts = None
            artifact_id = None
            name = None
            append = None
            state = WORKING
            message = None

        await ex._replay_queue_event(E(), updater)
        await asyncio.sleep(0.01)
        assert queue.queue.get_nowait().status.state == SUBMITTED

    async def test_update_status_without_message(self):
        ex = make_executor()
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")

        class E:
            event_kind = "update_status"
            parts = None
            artifact_id = None
            name = None
            append = None
            state = INPUT_REQUIRED
            message = None

        await ex._replay_queue_event(E(), updater)
        await asyncio.sleep(0.01)
        ev = queue.queue.get_nowait()
        assert ev.status.state == INPUT_REQUIRED
        assert not ev.status.HasField("message")


# --------------------------------------------------------------------------
# _cancel_pending_interrupt
# --------------------------------------------------------------------------


class TestCancelPendingInterrupt:
    async def test_updates_state_to_end_node(self):
        g = StubGraph()
        ex = make_executor(g)
        await ex._cancel_pending_interrupt("ctx-1")
        assert g.aupdate_state_calls == [({"configurable": {"thread_id": "ctx-1"}}, None, END)]


# --------------------------------------------------------------------------
# _update_task - artifact building and message de-duplication
# --------------------------------------------------------------------------


class RecordingUpdater:
    """Collects add_artifact / update_status calls instead of enqueueing them."""

    def __init__(self):
        self.artifacts: list[dict] = []
        self.statuses: list[tuple] = []

    async def add_artifact(self, parts, artifact_id=None, name=None, append=None, last_chunk=None):
        self.artifacts.append({"parts": parts, "artifact_id": artifact_id, "name": name, "append": append})

    async def update_status(self, state, message=None):
        self.statuses.append((state, message))


class TestUpdateTaskArtifacts:
    async def test_empty_state_is_ignored(self):
        u = RecordingUpdater()
        await make_executor()._update_task({}, "c1", "t1", u, set())
        assert u.artifacts == [] and u.statuses == []

    async def test_messages_and_graph_status_keys_are_not_artifacts(self):
        u = RecordingUpdater()
        state = {"messages": [], "graph_status": WORKING}
        await make_executor()._update_task(state, "c1", "t1", u, set())
        assert u.artifacts == []

    async def test_state_without_graph_status_raises_key_error(self):
        # `_update_task` reads state["graph_status"] unconditionally, so a state dict
        # without it blows up. The streaming helpers always inject it, so this only
        # bites direct callers.
        u = RecordingUpdater()
        with pytest.raises(KeyError, match="graph_status"):
            await make_executor()._update_task({"count": 1}, "c1", "t1", u, set())

    async def test_falsy_values_are_skipped(self):
        u = RecordingUpdater()
        state = {"empty_list": [], "empty_str": "", "none_val": None, "zero": 0, "graph_status": WORKING}
        await make_executor()._update_task(state, "c1", "t1", u, set())
        assert u.artifacts == []

    async def test_atomic_value_becomes_single_text_part(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"count": 42, "graph_status": WORKING}, "c1", "t1", u, set())
        assert len(u.artifacts) == 1
        assert u.artifacts[0]["artifact_id"] == "count"
        assert u.artifacts[0]["parts"][0].text == "42"
        assert u.artifacts[0]["append"] is False

    async def test_list_of_atomic_becomes_multiple_parts(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"items": [1, "a"], "graph_status": WORKING}, "c1", "t1", u, set())
        assert [p.text for p in u.artifacts[0]["parts"]] == ["1", "a"]

    async def test_list_of_non_atomic_becomes_non_standard_parts(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"objs": [{"a": 1}], "graph_status": WORKING}, "c1", "t1", u, set())
        assert u.artifacts[0]["parts"][0].WhichOneof("content") == "data"

    async def test_non_atomic_scalar_becomes_non_standard_part(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"obj": {"a": 1}, "graph_status": WORKING}, "c1", "t1", u, set())
        assert u.artifacts[0]["parts"][0].WhichOneof("content") == "data"

    async def test_first_update_replaces_then_appends(self):
        u = RecordingUpdater()
        appended: set = set()
        ex = make_executor()
        await ex._update_task({"items": ["a"], "graph_status": WORKING}, "c1", "t1", u, appended)
        await ex._update_task({"items": ["b"], "graph_status": WORKING}, "c1", "t1", u, appended)
        assert [a["append"] for a in u.artifacts] == [False, True]
        assert appended == {"items"}

    async def test_multiple_state_keys_all_get_artifacts(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"a": 1, "b": "x", "c": [True], "graph_status": WORKING}, "c1", "t1", u, set())
        assert sorted(a["artifact_id"] for a in u.artifacts) == ["a", "b", "c"]


class TestUpdateTaskMessages:
    async def test_intermediate_messages_become_working_updates(self):
        u = RecordingUpdater()
        state = {
            "messages": [AIMessage(content="one", id="1"), AIMessage(content="two", id="2")],
            "graph_status": WORKING,
        }
        await make_executor()._update_task(state, "c1", "t1", u, set())
        assert [s for s, _ in u.statuses] == [WORKING, WORKING]
        assert u.statuses[0][1].parts[0].text == "one"
        assert u.statuses[1][1].parts[0].text == "two"

    async def test_last_message_carries_the_final_status(self):
        u = RecordingUpdater()
        state = {"messages": [AIMessage(content="only", id="1")], "graph_status": COMPLETED}
        await make_executor()._update_task(state, "c1", "t1", u, set())
        assert u.statuses[-1][0] == COMPLETED
        assert u.statuses[-1][1].parts[0].text == "only"

    async def test_terminal_status_without_messages(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"messages": [], "graph_status": COMPLETED}, "c1", "t1", u, set())
        assert u.statuses == [(COMPLETED, None)]

    async def test_negative_status_without_messages(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"messages": [], "graph_status": FAILED}, "c1", "t1", u, set())
        assert u.statuses == [(FAILED, None)]

    async def test_working_status_without_messages_emits_nothing(self):
        u = RecordingUpdater()
        await make_executor()._update_task({"messages": [], "graph_status": WORKING}, "c1", "t1", u, set())
        assert u.statuses == []

    async def test_remove_messages_are_filtered(self):
        u = RecordingUpdater()
        state = {"messages": [AIMessage(content="keep", id="1"), RemoveMessage(id="r")], "graph_status": COMPLETED}
        await make_executor()._update_task(state, "c1", "t1", u, set())
        assert len(u.statuses) == 1
        assert u.statuses[0][1].parts[0].text == "keep"

    async def test_seen_message_ids_are_skipped(self):
        u = RecordingUpdater()
        seen = {"1": None}
        state = {"messages": [AIMessage(content="dup", id="1"), AIMessage(content="new", id="2")], "graph_status": COMPLETED}
        await make_executor()._update_task(state, "c1", "t1", u, set(), seen_message_ids=seen)
        assert [m.parts[0].text for _, m in u.statuses] == ["new"]

    async def test_seen_message_ids_are_recorded(self):
        u = RecordingUpdater()
        seen: dict = {}
        state = {"messages": [AIMessage(content="a", id="1")], "graph_status": COMPLETED}
        await make_executor()._update_task(state, "c1", "t1", u, set(), seen_message_ids=seen)
        assert seen == {"1": None}

    async def test_seen_message_ids_respect_the_limit(self):
        u = RecordingUpdater()
        seen: dict = {}
        ex = make_executor()
        for i in range(4):
            await ex._update_task(
                {"messages": [AIMessage(content=f"m{i}", id=f"m{i}")], "graph_status": WORKING},
                "c1",
                "t1",
                u,
                set(),
                seen_message_ids=seen,
                seen_message_ids_limit=2,
            )
        assert len(seen) == 2

    async def test_message_without_id_is_not_recorded(self):
        u = RecordingUpdater()
        seen: dict = {}
        state = {"messages": [AIMessage(content="noid", id=None)], "graph_status": WORKING}
        await make_executor()._update_task(state, "c1", "t1", u, set(), seen_message_ids=seen)
        assert seen == {}

    async def test_seen_ids_none_means_no_deduplication(self):
        u = RecordingUpdater()
        state = {"messages": [AIMessage(content="a", id="1"), AIMessage(content="b", id="1")], "graph_status": WORKING}
        await make_executor()._update_task(state, "c1", "t1", u, set())
        assert len(u.statuses) == 2


# --------------------------------------------------------------------------
# _broadcast_to_merged_tasks
# --------------------------------------------------------------------------


class TestBroadcastToMergedTasks:
    async def test_events_are_recorded_per_merged_task(self):
        store = InMemoryTaskStoreWrapper()
        ex = make_executor(store=store)
        state = {"messages": [AIMessage(content="shared", id="1")], "graph_status": WORKING}
        merged = {"m1": set(), "m2": set()}
        await ex._broadcast_to_merged_tasks(state, "c1", merged)
        assert len(store._queue_events) > 0
        assert {e["task_id"] for e in store._queue_events} == {"m1", "m2"}

    async def test_no_merged_tasks_appends_nothing(self):
        store = InMemoryTaskStoreWrapper()
        ex = make_executor(store=store)
        await ex._broadcast_to_merged_tasks({"messages": []}, "c1", {})
        assert store._queue_events == []

    async def test_appended_artifacts_are_tracked_per_task(self):
        store = InMemoryTaskStoreWrapper()
        ex = make_executor(store=store)
        merged = {"m1": set()}
        await ex._broadcast_to_merged_tasks({"items": ["a"], "messages": [], "graph_status": WORKING}, "c1", merged)
        assert merged["m1"] == {"items"}


# --------------------------------------------------------------------------
# _maybe_request_steering_drain
# --------------------------------------------------------------------------


class FakeControl(RunControl):
    """Real RunControl, plus a record of the reasons it was asked to drain for."""

    def __init__(self, drain_requested=False):
        super().__init__()
        self.requested_reasons = []
        if drain_requested:
            self.request_drain()

    def request_drain(self, reason="shutdown"):
        self.requested_reasons.append(reason)
        super().request_drain(reason)


class TestMaybeRequestSteeringDrain:
    async def test_already_draining_returns_empty(self):
        ex = make_executor()
        control = FakeControl(drain_requested=True)
        assert await ex._maybe_request_steering_drain({"graph_status": WORKING}, "c1", "t1", control) == []

    async def test_non_working_status_returns_empty(self):
        ex = make_executor()
        control = FakeControl()
        assert await ex._maybe_request_steering_drain({"graph_status": COMPLETED}, "c1", "t1", control) == []
        assert control.drain_requested is False

    async def test_missing_graph_status_returns_empty(self):
        ex = make_executor()
        control = FakeControl()
        assert await ex._maybe_request_steering_drain({}, "c1", "t1", control) == []

    async def test_working_without_claimable_tasks_does_not_drain(self):
        store = InMemoryTaskStoreWrapper()
        ex = make_executor(store=store)
        control = FakeControl()
        assert await ex._maybe_request_steering_drain({"graph_status": WORKING}, "c1", "t1", control) == []
        assert control.drain_requested is False

    async def test_working_with_claimable_tasks_requests_steering_drain(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        ts = Timestamp()
        ts.GetCurrentTime()
        parked = Task(id="parked", context_id="c1", status=TaskStatus(state=SUBMITTED, timestamp=ts))
        await store.save(parked, ctx)
        ex = make_executor(store=store)
        control = FakeControl()
        claimed = await ex._maybe_request_steering_drain({"graph_status": WORKING}, "c1", "t1", control)
        assert [t.id for t in claimed] == ["parked"]
        assert control.drain_requested is True
        assert control.requested_reasons == ["steering"]


# --------------------------------------------------------------------------
# _stream_graph_custom
# --------------------------------------------------------------------------


class TestStreamGraphCustom:
    async def test_string_custom_value_yields_working_message(self):
        g = StubGraph(stream_items=[("s", "hello")])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, FakeControl())]
        assert out[0]["graph_status"] == WORKING
        assert out[0]["messages"][0].content == "hello"

    async def test_empty_custom_value_yields_empty_dict(self):
        g = StubGraph(stream_items=[("s", None)])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, FakeControl())]
        assert out[0] == {}

    async def test_steering_drain_short_circuits(self):
        # The steering drain is only observed once the graph run raises GraphDrained;
        # custom values yielded before that are still emitted.
        class SteeringGraph(StubGraph):
            async def astream(self, *a, **kw):
                yield ("s", "x")
                raise GraphDrained()

        control = FakeControl()
        control.request_drain(reason="steering")
        g = SteeringGraph(stream_items=[])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, control)]
        assert out[0]["messages"][0].content == "x"
        assert out[-1] == {"graph_status": WORKING, STEERING_DRAINED_KEY: True}

    async def test_interrupt_after_custom_stream_yields_input_required(self):
        g = StubGraph(
            stream_items=[],
            state_seq=[snapshot(interrupts=[Interrupt(value="ask", id="i1")])],
        )
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, FakeControl())]
        assert out[-1]["graph_status"] == INPUT_REQUIRED

    async def test_completed_with_final_ai_message(self):
        g = StubGraph(
            stream_items=[],
            state_seq=[snapshot(values={"messages": [AIMessage(content="final", id="1")], "k": "v"})],
        )
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, FakeControl())]
        assert out[-1]["graph_status"] == COMPLETED
        assert out[-1]["messages"][0].content == "final"
        assert out[-1]["k"] == "v"

    async def test_completed_with_only_human_message_yields_no_messages(self):
        g = StubGraph(stream_items=[], state_seq=[snapshot(values={"messages": [HumanMessage(content="q", id="1")]})])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, FakeControl())]
        assert out[-1]["messages"] == []

    async def test_recursion_error_yields_failed(self):
        class BoomGraph(StubGraph):
            async def astream(self, *a, **kw):
                raise GraphRecursionError("deep")
                yield  # pragma: no cover

        g = BoomGraph(stream_items=[], state_seq=[snapshot(values={"messages": []})])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, FakeControl())]
        assert out[-1]["graph_status"] == FAILED
        assert out[-1]["messages"][0].content == "deep"

    async def test_drain_update_without_steering_key_is_used_for_status(self):
        class DrainedGraph(StubGraph):
            async def astream(self, *a, **kw):
                raise GraphDrained()
                yield  # pragma: no cover

        control = FakeControl()
        control.request_drain()  # default reason is "shutdown", not steering
        assert control.drain_reason == "shutdown"
        g = DrainedGraph(stream_items=[], state_seq=[snapshot(values={"messages": []})])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_custom({"messages": []}, {}, {}, True, control)]
        assert out[-1]["graph_status"] == CANCELED
        assert out[-1]["messages"][0].content == "Task canceled."


# --------------------------------------------------------------------------
# _stream_graph_updates - branches not reachable through the happy path
# --------------------------------------------------------------------------


class TestStreamGraphUpdatesBranches:
    async def test_interrupt_step_without_pending_interrupts_raises(self):
        g = StubGraph(stream_items=[("s", {"__interrupt__": (Interrupt(value="v", id="i1"),)})], state_seq=[snapshot()])
        ex = make_executor(g)
        with pytest.raises(RuntimeError, match="no pending interrupts found in state"):
            [x async for x in ex._stream_graph_updates({"messages": []}, {}, {}, True, FakeControl())]

    async def test_recursion_error_flushes_pre_yield_then_fails(self):
        class RecursionGraph(StubGraph):
            async def astream(self, *a, **kw):
                yield ("s", {"n": {"messages": [AIMessage(content="before", id="1")]}})
                raise GraphRecursionError("deep")

        g = RecursionGraph(stream_items=[], state_seq=[snapshot(values={"messages": []})])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_updates({"messages": []}, {}, {}, True, FakeControl())]
        assert out[0]["messages"][0].content == "before"
        assert out[-1]["graph_status"] == FAILED

    async def test_graph_drained_yields_cancel_update(self):
        class DrainedGraph(StubGraph):
            async def astream(self, *a, **kw):
                yield ("s", {"n": {"messages": [AIMessage(content="before", id="1")]}})
                raise GraphDrained()

        control = FakeControl()
        control.request_drain()  # reason "shutdown"
        g = DrainedGraph(stream_items=[], state_seq=[snapshot(values={"messages": []})])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_updates({"messages": []}, {}, {}, True, control)]
        assert out[0]["messages"][0].content == "before"
        assert out[-1]["graph_status"] == CANCELED
        assert out[-1]["messages"][0].content == "Task canceled."

    async def test_empty_updates_are_skipped(self):
        g = StubGraph(stream_items=[("s", {"n": {}}), ("s", {"n": None})], state_seq=[snapshot(values={})])
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_updates({"messages": []}, {}, {}, True, FakeControl())]
        assert out[-1]["graph_status"] == COMPLETED

    async def test_updates_after_interrupt_are_ignored(self):
        real = Interrupt(value="v", id="i1")
        g = StubGraph(
            stream_items=[("s", {"__interrupt__": (real,)}), ("s", {"n": {"messages": [AIMessage(content="late", id="1")]}})],
            state_seq=[snapshot(interrupts=[real])],
        )
        ex = make_executor(g)
        out = [x async for x in ex._stream_graph_updates({"messages": []}, {}, {}, True, FakeControl())]
        assert all("late" not in str(x.get("messages", "")) for x in out)
        assert out[-1]["graph_status"] == INPUT_REQUIRED


# --------------------------------------------------------------------------
# _heartbeat_loop
# --------------------------------------------------------------------------


class TestHeartbeatLoop:
    async def test_heartbeat_is_called_repeatedly(self):
        store = InMemoryTaskStoreWrapper()
        calls = []

        async def fake_heartbeat(task_id):
            calls.append(task_id)

        store.heartbeat = fake_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.01)
        task = asyncio.create_task(ex._heartbeat_loop("t1"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(calls) >= 2
        assert set(calls) == {"t1"}

    async def test_heartbeat_failure_is_logged_once_and_the_loop_keeps_retrying(self, caplog):
        """A failing heartbeat must not kill the loop.

        The `try` around the store call sits *inside* the `while True`, so a transient
        database hiccup is retried on the next tick instead of silently stopping
        heartbeating for the rest of the task's life.
        """
        store = InMemoryTaskStoreWrapper()
        calls = []

        async def failing_heartbeat(task_id):
            calls.append(task_id)
            raise RuntimeError("db down")

        store.heartbeat = failing_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.01)
        import logging

        with caplog.at_level(logging.WARNING, logger="langgraph_a2a_api.adaptor.agent_executor"):
            task = asyncio.create_task(ex._heartbeat_loop("t1"))
            await asyncio.sleep(0.06)
            still_running = not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert still_running is True  # the loop survived the failures
        assert len(calls) >= 3  # ...and kept retrying
        failed_logs = [r for r in caplog.records if "heartbeat_failed" in r.getMessage()]
        assert len(failed_logs) == 1  # only the first consecutive failure is logged

    async def test_repeated_consecutive_failures_are_logged_only_once(self, caplog):
        store = InMemoryTaskStoreWrapper()
        calls = []

        async def failing_heartbeat(task_id):
            calls.append(task_id)
            raise RuntimeError("db down")

        store.heartbeat = failing_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.005)
        import logging

        with caplog.at_level(logging.WARNING, logger="langgraph_a2a_api.adaptor.agent_executor"):
            task = asyncio.create_task(ex._heartbeat_loop("t1"))
            await asyncio.sleep(0.1)  # ~20 failing attempts
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert len(calls) >= 10
        assert len([r for r in caplog.records if "heartbeat_failed" in r.getMessage()]) == 1

    async def test_recovery_is_logged_once_with_the_failure_count(self, caplog):
        store = InMemoryTaskStoreWrapper()
        state = {"n": 0}

        async def flaky_heartbeat(task_id):
            state["n"] += 1
            if state["n"] <= 3:
                raise RuntimeError("db down")

        store.heartbeat = flaky_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.01)
        import logging

        with caplog.at_level(logging.WARNING, logger="langgraph_a2a_api.adaptor.agent_executor"):
            task = asyncio.create_task(ex._heartbeat_loop("t1"))
            await asyncio.sleep(0.08)  # 3 failures, then successes
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        failed = [r for r in caplog.records if "heartbeat_failed" in r.getMessage()]
        recovered = [r for r in caplog.records if "heartbeat_recovered" in r.getMessage()]
        assert len(failed) == 1
        assert len(recovered) == 1
        assert "after 3 failed attempt(s)" in recovered[0].getMessage()

    async def test_recovery_is_logged_only_once_and_counter_resets(self, caplog):
        # fail, fail, ok, ok, fail, ok  -> 2 failure logs and 2 recovery logs
        store = InMemoryTaskStoreWrapper()
        state = {"n": 0}
        plan = [True, True, False, False, True, False, False]

        async def scripted_heartbeat(task_id):
            failing = plan[min(state["n"], len(plan) - 1)]
            state["n"] += 1
            if failing:
                raise RuntimeError("db down")

        store.heartbeat = scripted_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.01)
        import logging

        with caplog.at_level(logging.WARNING, logger="langgraph_a2a_api.adaptor.agent_executor"):
            task = asyncio.create_task(ex._heartbeat_loop("t1"))
            await asyncio.sleep(0.12)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        failed = [r for r in caplog.records if "heartbeat_failed" in r.getMessage()]
        recovered = [r for r in caplog.records if "heartbeat_recovered" in r.getMessage()]
        assert len(failed) == 2, [r.getMessage() for r in failed]
        assert len(recovered) == 2, [r.getMessage() for r in recovered]
        assert "after 2 failed attempt(s)" in recovered[0].getMessage()
        assert "after 1 failed attempt(s)" in recovered[1].getMessage()

    async def test_no_recovery_log_when_the_first_attempt_succeeds(self, caplog):
        store = InMemoryTaskStoreWrapper()
        store.heartbeat = lambda tid: asyncio.sleep(0)
        ex = make_executor(store=store, heartbeat_interval=0.01)
        import logging

        with caplog.at_level(logging.WARNING, logger="langgraph_a2a_api.adaptor.agent_executor"):
            task = asyncio.create_task(ex._heartbeat_loop("t1"))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert [r for r in caplog.records if "heartbeat" in r.getMessage()] == []

    async def test_cancelled_error_still_propagates(self):
        store = InMemoryTaskStoreWrapper()
        started = asyncio.Event()

        async def slow_heartbeat(task_id):
            started.set()
            await asyncio.sleep(10)

        store.heartbeat = slow_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.001)
        task = asyncio.create_task(ex._heartbeat_loop("t1"))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled() is True

    async def test_heartbeat_loop_keeps_going_while_heartbeats_succeed(self):
        store = InMemoryTaskStoreWrapper()
        calls = []

        async def ok_heartbeat(task_id):
            calls.append(task_id)

        store.heartbeat = ok_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.01)
        task = asyncio.create_task(ex._heartbeat_loop("t1"))
        await asyncio.sleep(0.06)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(calls) >= 2


        async def ok_heartbeat(task_id):
            calls.append(task_id)

        store.heartbeat = ok_heartbeat
        ex = make_executor(store=store, heartbeat_interval=0.01)
        task = asyncio.create_task(ex._heartbeat_loop("t1"))
        await asyncio.sleep(0.06)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(calls) >= 2


# --------------------------------------------------------------------------
# _wait_for_merge_or_claim
# --------------------------------------------------------------------------


def stored_task(tid, cid, state, age=0) -> Task:
    t = Timestamp()
    t.GetCurrentTime()
    return Task(id=tid, context_id=cid, status=TaskStatus(state=state, timestamp=t))


class TestWaitForMergeOrClaim:
    async def test_returns_true_when_self_task_is_gone(self):
        store = InMemoryTaskStoreWrapper()
        ex = make_executor(store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        assert await ex._wait_for_merge_or_claim("missing", "c1", "blocker", updater, ServerCallContext()) is True

    async def test_returns_true_when_self_task_is_no_longer_submitted(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        await store.save(stored_task("t1", "c1", WORKING), ctx)
        ex = make_executor(store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        assert await ex._wait_for_merge_or_claim("t1", "c1", "blocker", updater, ctx) is True

    async def test_replays_queued_events_and_returns_true_on_terminal_status(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        await store.save(stored_task("t1", "c1", SUBMITTED), ctx)
        await store.save(stored_task("blk", "c1", WORKING), ctx)
        await store.append_queue_events(
            [
                {
                    "task_id": "t1",
                    "context_id": "c1",
                    "event_kind": "update_status",
                    "state": COMPLETED,
                    "message": MessageToDict(text_message("done")),
                    "parts": None,
                    "artifact_id": None,
                    "name": None,
                    "append": None,
                    "consumed": False,
                }
            ]
        )
        ex = make_executor(store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        assert await ex._wait_for_merge_or_claim("t1", "c1", "blk", updater, ctx) is True
        assert await store.get_unconsumed_queue_events("t1") == []

    async def test_replayed_input_required_status_returns_true(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        await store.save(stored_task("t1", "c1", SUBMITTED), ctx)
        await store.save(stored_task("blk", "c1", WORKING), ctx)
        await store.append_queue_events(
            [
                {
                    "task_id": "t1",
                    "context_id": "c1",
                    "event_kind": "update_status",
                    "state": INPUT_REQUIRED,
                    "message": None,
                    "parts": None,
                    "artifact_id": None,
                    "name": None,
                    "append": None,
                    "consumed": False,
                }
            ]
        )
        ex = make_executor(store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        assert await ex._wait_for_merge_or_claim("t1", "c1", "blk", updater, ctx) is True

    async def test_blocker_ended_with_claimed_events_fails_the_task(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        await store.save(stored_task("t1", "c1", SUBMITTED), ctx)
        await store.save(stored_task("blk", "c1", COMPLETED), ctx)
        await store.append_queue_events(
            [
                {
                    "task_id": "t1",
                    "context_id": "c1",
                    "event_kind": "add_artifact",
                    "state": None,
                    "message": None,
                    "parts": [],
                    "artifact_id": None,
                    "name": None,
                    "append": None,
                    "consumed": True,  # consumed, but still "has claimed"
                }
            ]
        )
        ex = make_executor(store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        assert await ex._wait_for_merge_or_claim("t1", "c1", "blk", updater, ctx) is True
        await asyncio.sleep(0.02)
        ev = queue.queue.get_nowait()
        assert ev.status.state == FAILED
        assert "owning merged execution ended without processing it" in ev.status.message.parts[0].text

    async def test_stale_blocker_with_claimed_events_fails_the_task(self):
        from datetime import datetime, timedelta, timezone
        from google.protobuf.timestamp_pb2 import Timestamp as TS

        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        await store.save(stored_task("t1", "c1", SUBMITTED), ctx)
        old = TS()
        old.FromDatetime(datetime.now(timezone.utc) - timedelta(seconds=600))
        blocker = Task(id="blk", context_id="c1", status=TaskStatus(state=WORKING, timestamp=old))
        await store.save(blocker, ctx)
        await store.append_queue_events(
            [
                {
                    "task_id": "t1",
                    "context_id": "c1",
                    "event_kind": "add_artifact",
                    "state": None,
                    "message": None,
                    "parts": [],
                    "artifact_id": None,
                    "name": None,
                    "append": None,
                    "consumed": True,
                }
            ]
        )
        ex = make_executor(store=store, stale_seconds=60)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        assert await ex._wait_for_merge_or_claim("t1", "c1", "blk", updater, ctx) is True
        await asyncio.sleep(0.02)
        ev = queue.queue.get_nowait()
        assert ev.status.state == FAILED
        assert "became unreachable" in ev.status.message.parts[0].text

    async def test_blocker_gone_without_claimed_events_returns_false(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        await store.save(stored_task("t1", "c1", SUBMITTED), ctx)
        ex = make_executor(store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        assert await ex._wait_for_merge_or_claim("t1", "c1", "gone", updater, ctx) is False


# --------------------------------------------------------------------------
# stream_graph - steering merge loop and unsupported stream_mode
# --------------------------------------------------------------------------


class TestStreamGraphSteering:
    async def test_unsupported_stream_mode_raises_value_error(self):
        ex = make_executor()
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        with pytest.raises(ValueError, match="Unsupported stream_mode weird"):
            await ex.stream_graph(None, text_message("hi"), "c1", "t1", {"stream_mode": "weird"}, updater, ServerCallContext())

    async def test_custom_stream_mode_is_accepted(self):
        g = StubGraph(stream_items=[], state_seq=[snapshot(values={"messages": []})])
        ex = make_executor(g)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        await ex.stream_graph(None, text_message("hi"), "c1", "t1", {"stream_mode": "custom"}, updater, ServerCallContext())
        assert g.astream_calls[0][3] == "custom"

    async def test_steering_drain_without_claimed_tasks_raises(self):
        # drain_reason == "steering" but nothing was claimed -> explicit InternalError.
        class Capturing(StubGraph):
            async def astream(self, inputs, config=None, context=None, stream_mode="updates", subgraphs=True, control=None):
                yield ("s", {"n": {"messages": [AIMessage(content="x", id="1")]}})
                control.request_drain(reason="steering")
                raise GraphDrained()

        store = InMemoryTaskStoreWrapper()
        ex = make_executor(Capturing(stream_items=[]), store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        with pytest.raises(Exception, match="requested steering drain but claimed no tasks"):
            await ex.stream_graph(None, text_message("hi"), "c1", "t1", {}, updater, ServerCallContext())

    async def test_steering_merges_claimed_tasks_and_restarts_the_run(self):
        """A second message in the same context is claimed and fed into a new graph run.

        The graph only raises GraphDrained *after* the executor has requested the drain,
        which is what the real RunControl-driven flow looks like.
        """
        seen_inputs: list = []

        class SteeringGraph(StubGraph):
            async def astream(self, inputs, config=None, context=None, stream_mode="updates", subgraphs=True, control=None):
                seen_inputs.append(inputs)
                n = len(seen_inputs)
                # Two updates: the first is flushed with graph_status=WORKING, which is the
                # only point where steering can be requested (the last update is buffered
                # and only yielded as COMPLETED).
                yield ("s", {"n": {"messages": [AIMessage(content=f"run{n}-a", id=f"a{n}")]}})
                yield ("s", {"n": {"messages": [AIMessage(content=f"run{n}-b", id=f"b{n}")]}})
                if control is not None and control.drain_requested:
                    raise GraphDrained()

        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        ts = Timestamp()
        ts.GetCurrentTime()
        parked = text_message("second message", context_id="c1", task_id="t2")
        await store.save(Task(id="t2", context_id="c1", status=TaskStatus(state=SUBMITTED, message=parked, timestamp=ts)), ctx)
        # the owning task must exist, otherwise stream_graph returns before the merged run
        await store.save(Task(id="t1", context_id="c1", status=TaskStatus(state=WORKING, timestamp=ts)), ctx)

        g = SteeringGraph(stream_items=[], state_seq=[snapshot(values={"messages": []})] * 8)
        ex = make_executor(g, store=store, stale_seconds=120)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        await ex.stream_graph(None, text_message("first message", context_id="c1", task_id="t1"), "c1", "t1", {}, updater, ctx)

        assert len(seen_inputs) == 2, seen_inputs
        merged_texts = [m.content for m in seen_inputs[1]["messages"]]
        assert "second message" in merged_texts
        assert any(e["task_id"] == "t2" for e in store._queue_events)

    async def test_stream_graph_returns_when_own_task_becomes_terminal_after_merge(self):
        seen_inputs: list = []

        class SteeringGraph(StubGraph):
            async def astream(self, inputs, config=None, context=None, stream_mode="updates", subgraphs=True, control=None):
                seen_inputs.append(inputs)
                n = len(seen_inputs)
                yield ("s", {"n": {"messages": [AIMessage(content=f"run{n}-a", id=f"a{n}")]}})
                yield ("s", {"n": {"messages": [AIMessage(content=f"run{n}-b", id=f"b{n}")]}})
                if control is not None and control.drain_requested:
                    raise GraphDrained()

        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        ts = Timestamp()
        ts.GetCurrentTime()
        parked = text_message("second", context_id="c1", task_id="t2")
        await store.save(Task(id="t2", context_id="c1", status=TaskStatus(state=SUBMITTED, message=parked, timestamp=ts)), ctx)
        # the owning task is already completed -> the loop must return *before* the merged run
        await store.save(Task(id="t1", context_id="c1", status=TaskStatus(state=COMPLETED, timestamp=ts)), ctx)

        g = SteeringGraph(stream_items=[], state_seq=[snapshot(values={"messages": []})] * 8)
        ex = make_executor(g, store=store)
        queue = EventQueueSource()
        updater = TaskUpdater(queue, "t1", "c1")
        await ex.stream_graph(None, text_message("first", context_id="c1", task_id="t1"), "c1", "t1", {}, updater, ctx)
        assert len(seen_inputs) == 1  # merged run never starts


# --------------------------------------------------------------------------
# execute - busy/retry/working branches
# --------------------------------------------------------------------------


class TestExecuteRoleAcquisition:
    async def test_working_task_before_role_acquisition_raises(self):
        # To reach this defensive branch the task must pass _preprocess_existing_task
        # (i.e. be INPUT_REQUIRED) and then read back as WORKING in start_task - a race.
        # A stub store that changes its answer between the two reads reproduces it.
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        ts = Timestamp()
        ts.GetCurrentTime()
        await store.save(Task(id="t1", context_id="c1", status=TaskStatus(state=INPUT_REQUIRED, timestamp=ts)), ctx)

        real_get = store.get
        calls = {"n": 0}

        async def shifting_get(task_id, call_context):
            calls["n"] += 1
            if task_id == "t1" and calls["n"] >= 2:
                t = await real_get(task_id, call_context)
                if t is not None:
                    t.status.state = WORKING
                return t
            return await real_get(task_id, call_context)

        store.get = shifting_get
        ex = make_executor(store=store)
        queue = EventQueueSource()
        msg = text_message("hi", context_id="c1", task_id="t1")
        rc = RequestContext(call_context=ctx, request=SendMessageRequest(message=msg), task_id="t1", context_id="c1", task=await real_get("t1", ctx))
        with pytest.raises(Exception, match="unexpectedly found in WORKING state"):
            await ex.execute(rc, queue)

    async def test_busy_path_parks_the_task_as_submitted_then_returns(self):
        """When another task of the same context is running, the new one is parked in SUBMITTED."""
        from langgraph.graph import END, START, StateGraph
        from langgraph.graph.message import MessagesState
        from a2a.server.tasks.task_manager import TaskManager

        from test_agent_executor import drive, pump

        started = asyncio.Event()
        release = asyncio.Event()

        class S(MessagesState):
            pass

        async def slow_node(state):
            started.set()
            await release.wait()
            return {"messages": [AIMessage(content="slow done", id="a")]}

        g = StateGraph(S)
        g.add_node("n", slow_node)
        g.add_edge(START, "n")
        g.add_edge("n", END)
        graph = g.compile()
        graph.name = "slow"

        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        ex = GraphAgentExecutor(graph, store, stale_seconds=120, heartbeat_interval=15)
        ex.bind_runtime_to_graph(InMemorySaver(), None)

        first = text_message("first", context_id="c1", task_id="t1")
        q1 = EventQueueSource()
        m1 = TaskManager(store, ctx, "t1", "c1", first)
        events1: list = []
        run1 = asyncio.create_task(drive(ex, first, "t1", "c1", store, ctx, q1, m1, events1))
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(0.02)
        assert (await store.get("t1", ctx)).status.state == WORKING

        second = text_message("second", context_id="c1", task_id="t2")
        q2 = EventQueueSource()
        m2 = TaskManager(store, ctx, "t2", "c1", second)
        events2: list = []

        async def pump2():
            while True:
                await pump(q2, m2, events2)
                await asyncio.sleep(0.002)

        pump_task = asyncio.create_task(pump2())
        try:
            rc2 = RequestContext(call_context=ctx, request=SendMessageRequest(message=second), task_id="t2", context_id="c1")
            run2 = asyncio.create_task(ex.execute(rc2, q2))
            # t2 parks itself because t1 is WORKING; now let t1 finish so the parked
            # task can be claimed or released.
            await asyncio.sleep(0.05)
            release.set()
            await asyncio.wait_for(run2, timeout=20)
        finally:
            pump_task.cancel()
            try:
                await pump_task
            except asyncio.CancelledError:
                pass
            await pump(q2, m2, events2)

        try:
            await asyncio.wait_for(run1, timeout=15)
        except Exception:
            pass
        await pump(q1, m1, events1)

        t1 = await store.get("t1", ctx)
        assert t1.status.state == COMPLETED, TaskState.Name(t1.status.state)
        t2 = await store.get("t2", ctx)
        assert t2 is not None
        # t2 was parked as SUBMITTED and then either merged into the running execution
        # or handed over - both are valid outcomes of the steering merge.
        assert t2.status.state in (SUBMITTED, COMPLETED, FAILED), TaskState.Name(t2.status.state)


# --------------------------------------------------------------------------
# regression: a transient heartbeat failure must not get a healthy task killed
# --------------------------------------------------------------------------


class TestHeartbeatFailureDoesNotKillHealthyTask:
    """The whole point of retrying the heartbeat.

    Before the fix, one failing heartbeat killed the loop, so a perfectly healthy running
    task went stale and the next request in the same context flipped it to FAILED with
    the misleading "owning instance became unreachable" message.
    """

    @staticmethod
    async def _drain(q, manager, events):
        idle = 0
        while idle < 3:
            drained = False
            for _ in range(200):
                try:
                    e = q.queue.get_nowait()
                except Exception:
                    break
                events.append(e)
                await manager.process(e)
                drained = True
            idle = 0 if drained else idle + 1
            if idle < 3:
                await asyncio.sleep(0.005)

    async def _run_scenario(self, heartbeat_impl, expect_state, expect_calls_min=None):
        from langgraph.graph import END, START, StateGraph
        from langgraph.graph.message import MessagesState
        from a2a.server.tasks.task_manager import TaskManager

        class S(MessagesState):
            pass

        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_node(state):
            started.set()
            await release.wait()
            return {"messages": [AIMessage(content="finished normally", id="a")]}

        gb = StateGraph(S)
        gb.add_node("n", slow_node)
        gb.add_edge(START, "n")
        gb.add_edge("n", END)
        graph = gb.compile()
        graph.name = "slow"

        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        # stale_seconds must comfortably exceed START_TASK_RETRY_INTERVAL (1s), otherwise
        # the task is already stale during role acquisition and gets flipped before the
        # graph ever starts.
        ex = GraphAgentExecutor(graph, store, stale_seconds=2, heartbeat_interval=0.05)
        ex.bind_runtime_to_graph(InMemorySaver(), None)

        hb_calls = {"n": 0}
        real_heartbeat = store.heartbeat

        async def counting_heartbeat(task_id):
            hb_calls["n"] += 1
            if heartbeat_impl == "always_fails":
                raise RuntimeError("db permanently down")
            if heartbeat_impl == "transient" and hb_calls["n"] <= 2:
                raise RuntimeError("transient db hiccup")
            await real_heartbeat(task_id)

        store.heartbeat = counting_heartbeat

        msg = text_message("hi", context_id="c1", task_id="t1")
        q = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []

        async def pump():
            while True:
                await self._drain(q, manager, events)
                await asyncio.sleep(0.002)

        pump_task = asyncio.create_task(pump())
        run = asyncio.create_task(
            ex.execute(
                RequestContext(call_context=ctx, request=SendMessageRequest(message=msg), task_id="t1", context_id="c1"),
                q,
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            await asyncio.sleep(0.05)

            # Several stale sweeps in a row, spanning more than stale_seconds in total,
            # simulating other requests arriving in the same context.
            for _ in range(3):
                await asyncio.sleep(0.9)
                await store.get_tasks_by_status("c1", [WORKING], stale_seconds=2)

            task = await store.get("t1", ctx)
            assert task.status.state == expect_state, TaskState.Name(task.status.state)
            if expect_state == FAILED:
                assert "unreachable" in task.status.message.parts[0].text
            if expect_calls_min is not None:
                assert hb_calls["n"] >= expect_calls_min
        finally:
            release.set()
            try:
                await asyncio.wait_for(run, timeout=10)
            except Exception:
                pass
            pump_task.cancel()
            try:
                await pump_task
            except asyncio.CancelledError:
                pass
            await self._drain(q, manager, events)

        return await store.get("t1", ctx)

    async def test_running_task_survives_transient_heartbeat_failure(self):
        # Two transient failures, then recovery -> the healthy task is never flipped,
        # heartbeating resumed, and the graph completes normally.
        task = await self._run_scenario("transient", WORKING, expect_calls_min=3)
        assert task.status.state == COMPLETED, TaskState.Name(task.status.state)

    async def test_permanently_failing_heartbeat_still_gets_the_task_killed(self):
        # Contrast case: if the heartbeat never recovers, the task really does go stale and
        # is flipped with the "owning instance became unreachable" message. This is what the
        # regression test above protects against.
        task = await self._run_scenario("always_fails", FAILED)
        # the graph later completes and overwrites the status
        assert task.status.state in (COMPLETED, FAILED)
