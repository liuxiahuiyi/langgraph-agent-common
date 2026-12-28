"""Edge-case tests for ``langgraph_a2a_api.adaptor.agent_executor``.

The executor is driven end-to-end with a real (tiny) LangGraph graph, a real
``InMemoryTaskStoreWrapper`` and a real ``TaskManager`` that plays the role the A2A
request handler normally plays: draining the event queue and persisting task state.
No model endpoint, database or network is involved.
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events.event_queue_v2 import EventQueueSource
from a2a.server.tasks.task_manager import TaskManager
from a2a.types import CancelTaskRequest, Message, Part, Role, SendMessageRequest, Task, TaskState, TaskStatus
from google.protobuf.timestamp_pb2 import Timestamp
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.types import interrupt

from langgraph_a2a_api.adaptor.agent_executor import (
    DRAIN_REASON_STEERING,
    GraphAgentExecutor,
    TaskContextFilter,
    TASK_STATE_CANCELED,
    TASK_STATE_COMPLETED,
    TASK_STATE_FAILED,
    TASK_STATE_INPUT_REQUIRED,
    TASK_STATE_SUBMITTED,
    TASK_STATE_WORKING,
)
from langgraph_a2a_api.tasks.task_store import InMemoryTaskStoreWrapper
from test_task_store_memory import ts_age

STATE = TaskState.Value


# --------------------------------------------------------------------------
# graph builders
# --------------------------------------------------------------------------


def build_graph(name="fake_agent", node_fn=None, state_schema=MessagesState):
    """Compile a tiny real graph."""
    if node_fn is None:

        async def node_fn(state):
            return {"messages": [AIMessage(content="answer", id="ai-1")]}

    g = StateGraph(state_schema)
    g.add_node("n", node_fn)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    graph = g.compile()
    graph.name = name
    return graph


def interrupt_graph(hitl_id="int-1", question=None, resume_to="resumed-answer"):
    """A graph that raises an interrupt on first run and finishes when resumed."""
    calls = {"n": 0}

    async def node(state):
        calls["n"] += 1
        value = interrupt(question if question is not None else {"action_requests": [{"name": "t", "args": {}, "id": hitl_id}]})
        return {"messages": [AIMessage(content=f"{resume_to}:{value}", id="ai-int")]}

    return build_graph("interrupt_agent", node_fn=node), calls


def failing_graph(exc):
    async def node(state):
        raise exc

    return build_graph("failing_agent", node_fn=node)


def slow_graph(delay=0.3, result="slow-answer"):
    started = asyncio.Event()

    async def node(state):
        started.set()
        await asyncio.sleep(delay)
        return {"messages": [AIMessage(content=result, id="ai-slow")]}

    return build_graph("slow_agent", node_fn=node), started


# --------------------------------------------------------------------------
# fixtures / helpers
# --------------------------------------------------------------------------


def text_message(text, *, mid=None, context_id=None, task_id=None, role=Role.ROLE_USER) -> Message:
    return Message(
        message_id=mid or str(uuid.uuid4()),
        context_id=context_id or "",
        task_id=task_id or "",
        role=role,
        parts=[Part(text=text)],
    )


def make_context(msg, task_id, context_id, task=None, call_context=None) -> RequestContext:
    return RequestContext(
        call_context=call_context or ServerCallContext(),
        request=SendMessageRequest(message=msg),
        task_id=task_id,
        context_id=context_id,
        task=task,
    )


async def pump(queue: EventQueueSource, manager: TaskManager, collected: list, rounds=12) -> None:
    """Drain the event queue and apply events to the store, like the request handler does.

    ``EventQueueSource`` moves events from its incoming queue to the sink queues from a
    background dispatcher task, so a bare ``sleep(0)`` is not enough to make an event
    visible - we poll with a small delay until the queue stays empty for a few rounds.
    """
    idle = 0
    while idle < 3:
        drained = False
        for _ in range(200):
            try:
                event = queue.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            except Exception:  # culsans raises QueueShutDown once the source is closed
                return
            collected.append(event)
            await manager.process(event)
            drained = True
        idle = 0 if drained else idle + 1
        if idle < 3:
            await asyncio.sleep(0.005)


def states_seen(events) -> list[str]:
    out = []
    for e in events:
        name = type(e).__name__
        if name == "Task":
            out.append(TaskState.Name(e.status.state))
        elif name == "TaskStatusUpdateEvent":
            out.append(TaskState.Name(e.status.state))
    return out


def artifacts_seen(events) -> list[str]:
    return [e.artifact.name for e in events if type(e).__name__ == "TaskArtifactUpdateEvent"]


def texts_in(task) -> list[str]:
    out = []
    for h in task.history:
        for p in h.parts:
            if p.WhichOneof("content") == "text":
                out.append(p.text)
    for p in task.status.message.parts if task.status.HasField("message") else []:
        if p.WhichOneof("content") == "text":
            out.append(p.text)
    return out


async def drive(executor, msg, task_id, context_id, store, ctx, queue, manager, events, ctx_task=None):
    """Run executor.execute() while continuously draining the event queue into the store.

    The A2A request handler normally does this; here the test plays that role so the
    executor's "wait until my task is visible" loop can make progress.
    """
    rc = make_context(msg, task_id, context_id, task=ctx_task, call_context=ctx)
    run = asyncio.create_task(executor.execute(rc, queue))
    try:
        while not run.done():
            await pump(queue, manager, events)
            await asyncio.sleep(0.002)
        await run
    finally:
        await pump(queue, manager, events)
    return run


async def run_once(graph, msg, task_id, context_id, store=None, stale_seconds=120, heartbeat_interval=15):
    """Execute one message end to end and return (executor, store, context, queue, events)."""
    store = store if store is not None else InMemoryTaskStoreWrapper()
    ctx = ServerCallContext()
    executor = GraphAgentExecutor(graph, store, stale_seconds=stale_seconds, heartbeat_interval=heartbeat_interval)
    executor.bind_runtime_to_graph(InMemorySaver(), None)
    queue = EventQueueSource()
    manager = TaskManager(store, ctx, task_id, context_id, msg)
    events: list = []
    await drive(executor, msg, task_id, context_id, store, ctx, queue, manager, events)
    return executor, store, ctx, queue, events


# --------------------------------------------------------------------------
# TaskContextFilter
# --------------------------------------------------------------------------


class TestTaskContextFilter:
    def test_adds_task_and_context_ids(self):
        import logging

        from langgraph_a2a_api.adaptor.agent_executor import context_id_var, task_id_var

        token_t = task_id_var.set("t-1")
        token_c = context_id_var.set("c-1")
        try:
            record = logging.LogRecord("n", logging.INFO, __file__, 1, "msg", None, None)
            assert TaskContextFilter().filter(record) is True
            assert record.task_id == "t-1"
            assert record.context_id == "c-1"
        finally:
            task_id_var.reset(token_t)
            context_id_var.reset(token_c)

    def test_defaults_are_none(self):
        import logging

        record = logging.LogRecord("n", logging.INFO, __file__, 1, "msg", None, None)
        assert TaskContextFilter().filter(record) is True
        assert record.task_id is None
        assert record.context_id is None


# --------------------------------------------------------------------------
# basic happy paths
# --------------------------------------------------------------------------


class TestExecuteHappyPath:
    async def test_new_task_completes(self):
        msg = text_message("hi", context_id="c1", task_id="t1")
        _, store, ctx, _, events = await run_once(build_graph(), msg, "t1", "c1")
        task = await store.get("t1", ctx)
        assert task is not None
        assert task.status.state == TASK_STATE_COMPLETED

    async def test_agent_answer_reaches_the_task(self):
        msg = text_message("hi", context_id="c1", task_id="t1")
        _, store, ctx, _, _ = await run_once(build_graph(), msg, "t1", "c1")
        assert "answer" in texts_in(await store.get("t1", ctx))

    async def test_user_message_reaches_the_graph(self):
        seen = {}

        async def node(state):
            seen["messages"] = [m.content for m in state["messages"]]
            return {"messages": [AIMessage(content="ok", id="a")]}

        msg = text_message("hello world", context_id="c1", task_id="t1")
        await run_once(build_graph(node_fn=node), msg, "t1", "c1")
        assert seen["messages"] == ["hello world"]

    async def test_goes_through_working_then_completed(self):
        msg = text_message("hi", context_id="c1", task_id="t1")
        _, _, _, _, events = await run_once(build_graph(), msg, "t1", "c1")
        seen = states_seen(events)
        assert "TASK_STATE_SUBMITTED" in seen or "TASK_STATE_WORKING" in seen
        assert seen[-1] == "TASK_STATE_COMPLETED"

    async def test_non_message_state_keys_become_artifacts(self):
        class S(MessagesState):
            report: str = ""

        async def node(state):
            return {"messages": [AIMessage(content="done", id="a")], "report": "the-report"}

        msg = text_message("hi", context_id="c1", task_id="t1")
        _, store, ctx, _, events = await run_once(build_graph(node_fn=node, state_schema=S), msg, "t1", "c1")
        assert "report" in artifacts_seen(events)
        task = await store.get("t1", ctx)
        assert any(a.name == "report" for a in task.artifacts)

    async def test_thread_id_is_the_context_id(self):
        seen = {}

        async def node(state):
            from langgraph.config import get_config

            seen["thread"] = get_config()["configurable"]["thread_id"]
            return {"messages": [AIMessage(content="ok", id="a")]}

        msg = text_message("hi", context_id="ctx-xyz", task_id="t1")
        await run_once(build_graph(node_fn=node), msg, "t1", "ctx-xyz")
        assert seen["thread"] == "ctx-xyz"

    async def test_task_id_is_injected_into_configurable(self):
        seen = {}

        async def node(state):
            from langgraph.config import get_config

            cfg = get_config()["configurable"]
            seen.update({k: cfg.get(k) for k in ("task_id", "graph_id", "assistant_id", "thread_id")})
            return {"messages": [AIMessage(content="ok", id="a")]}

        msg = text_message("hi", context_id="c1", task_id="t-42")
        await run_once(build_graph("named_agent", node_fn=node), msg, "t-42", "c1")
        assert seen == {
            "task_id": "t-42",
            "graph_id": "named_agent",
            "assistant_id": "named_agent",
            "thread_id": "c1",
        }


class TestExecuteValidation:
    async def test_unbound_checkpointer_raises(self):
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        msg = text_message("hi", context_id="c1", task_id="t1")
        queue = EventQueueSource()
        with pytest.raises(Exception, match="Checkpointer of langgraph is not initialized"):
            await executor.execute(make_context(msg, "t1", "c1"), queue)

    async def test_missing_message_raises_invalid_params(self):
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        queue = EventQueueSource()
        rc = RequestContext(call_context=ServerCallContext(), request=None, task_id="t1", context_id="c1")
        with pytest.raises(Exception, match="Request message is required"):
            await executor.execute(rc, queue)

    async def test_new_message_for_terminal_task_is_rejected(self):
        msg1 = text_message("hi", context_id="c1", task_id="t1")
        executor, store, ctx, _, _ = await run_once(build_graph(), msg1, "t1", "c1")
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_COMPLETED

        msg2 = text_message("again", context_id="c1", task_id="t1")
        queue = EventQueueSource()
        rc = make_context(msg2, "t1", "c1", task=await store.get("t1", ctx), call_context=ctx)
        with pytest.raises(Exception, match="cannot accept a new message while in state"):
            await executor.execute(rc, queue)

    async def test_task_in_submitted_state_is_rejected_as_new_message(self):
        # A pre-existing SUBMITTED task reached through current_task is a "new message
        # to an existing task" from the executor's point of view, which is rejected.
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        ts = Timestamp()
        ts.GetCurrentTime()
        existing = Task(id="t1", context_id="c1", status=TaskStatus(state=TASK_STATE_SUBMITTED, timestamp=ts))
        await store.save(existing, ctx)
        executor = GraphAgentExecutor(build_graph(), store)
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        msg = text_message("hi", context_id="c1", task_id="t1")
        rc = make_context(msg, "t1", "c1", task=await store.get("t1", ctx), call_context=ctx)
        with pytest.raises(Exception, match="cannot accept a new message while in state"):
            await executor.execute(rc, EventQueueSource())


class TestExecuteFailure:
    async def test_graph_exception_leaves_task_working_and_reraises(self):
        # Verified behaviour: only GraphRecursionError is translated into a FAILED task.
        # Any other exception is re-raised as InternalError and the task is *left in
        # WORKING* - it is not marked FAILED. It only becomes FAILED later, when the
        # stale-task recovery sweeps it with the "owning instance became unreachable"
        # message.
        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        with pytest.raises(Exception, match="boom"):
            await run_once(failing_graph(RuntimeError("boom")), msg, "t1", "c1", store=store)
        task = await store.get("t1", ServerCallContext())
        assert task.status.state == TASK_STATE_WORKING

    async def test_exception_message_is_readable_in_the_raised_error(self):
        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        with pytest.raises(Exception, match="boom"):
            await run_once(failing_graph(RuntimeError("boom")), msg, "t1", "c1", store=store)

    async def test_failure_with_empty_error_gets_a_fallback_message(self):
        class Silent(Exception):
            def __str__(self):
                return ""

        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        with pytest.raises(Exception, match="Silent"):
            await run_once(failing_graph(Silent()), msg, "t1", "c1", store=store)

    async def test_object_repr_only_error_gets_a_fallback_message(self):
        class ObjectReprError(Exception):
            def __str__(self):
                return str(object())  # "<object object at 0x...>"

        err = ObjectReprError()
        assert "<object object" in str(err)  # sanity: this is the branch condition
        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        with pytest.raises(Exception, match="no readable error detail"):
            await run_once(failing_graph(err), msg, "t1", "c1", store=store)

    async def test_stale_recovery_eventually_fails_the_abandoned_task(self):
        # Follow-up consequence of the above: the WORKING task left behind by a failing
        # graph is flipped by the next stale sweep, with the zombie message.
        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        executor = GraphAgentExecutor(failing_graph(RuntimeError("boom")), store, stale_seconds=120, heartbeat_interval=15)
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        ctx = ServerCallContext()
        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []
        with pytest.raises(Exception):
            await drive(executor, msg, "t1", "c1", store, ctx, queue, manager, events)
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_WORKING

        # age the task past the threshold, then sweep
        aged = await store.get("t1", ctx)
        aged.status.timestamp.CopyFrom(ts_age(600))
        await store.save(aged, ctx)
        await store.get_tasks_by_status("c1", [TASK_STATE_WORKING], stale_seconds=120)
        task = await store.get("t1", ctx)
        assert task.status.state == TASK_STATE_FAILED
        assert "unreachable" in task.status.message.parts[0].text

    async def test_zero_stale_threshold_flips_the_task_before_the_graph_runs(self):
        """Sharp edge, deterministic form.

        ``_is_stale(task, stale_seconds)`` compares the task's timestamp against
        ``now - stale_seconds``. With ``stale_seconds=0`` every existing timestamp is in
        the past, so the task is *always* considered stale. Role acquisition therefore
        flips it to FAILED before the graph is ever invoked, ``execute()`` takes the
        "terminated" path and returns normally - the caller never sees the graph's
        exception at all.

        Using 0 rather than a small positive number removes the race against
        ``START_TASK_RETRY_INTERVAL`` (1s) that made the earlier version of this test
        flaky under load.
        """
        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        executor = GraphAgentExecutor(failing_graph(RuntimeError("boom")), store, stale_seconds=0, heartbeat_interval=15)
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        ctx = ServerCallContext()
        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []
        await drive(executor, msg, "t1", "c1", store, ctx, queue, manager, events)  # no raise
        task = await store.get("t1", ctx)
        assert task.status.state == TASK_STATE_FAILED
        # the orphan-flip message, because the task was still SUBMITTED when it was swept
        assert "never picked up by its owning instance" in task.status.message.parts[0].text

    async def test_positive_stale_threshold_lets_the_graph_run_and_raise(self):
        """Contrast case: with a normal threshold the graph does run and its error propagates."""
        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        executor = GraphAgentExecutor(failing_graph(RuntimeError("boom")), store, stale_seconds=120, heartbeat_interval=15)
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        ctx = ServerCallContext()
        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []
        with pytest.raises(Exception, match="boom"):
            await drive(executor, msg, "t1", "c1", store, ctx, queue, manager, events)
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_WORKING

    async def test_recursion_error_marks_task_failed(self):
        from langgraph.errors import GraphRecursionError

        async def node(state):
            raise GraphRecursionError("too deep")

        msg = text_message("hi", context_id="c1", task_id="t1")
        store = InMemoryTaskStoreWrapper()
        # GraphRecursionError *is* translated: the task ends FAILED and nothing is raised.
        await run_once(build_graph(node_fn=node), msg, "t1", "c1", store=store)
        task = await store.get("t1", ServerCallContext())
        assert task.status.state == TASK_STATE_FAILED
        assert "too deep" in texts_in(task)


class TestHumanInTheLoop:
    async def test_interrupt_moves_task_to_input_required(self):
        graph, calls = interrupt_graph()
        msg = text_message("do it", context_id="c1", task_id="t1")
        _, store, ctx, _, _ = await run_once(graph, msg, "t1", "c1")
        task = await store.get("t1", ctx)
        assert task.status.state == TASK_STATE_INPUT_REQUIRED
        assert calls["n"] == 1

    async def test_interrupt_payload_is_in_the_status_message(self):
        graph, _ = interrupt_graph(question={"action_requests": [{"name": "passthrough", "args": {"text": "x"}, "id": "int-1"}]})
        msg = text_message("do it", context_id="c1", task_id="t1")
        _, store, ctx, _, _ = await run_once(graph, msg, "t1", "c1")
        task = await store.get("t1", ctx)
        data_parts = [p for p in task.status.message.parts if p.WhichOneof("content") == "data"]
        assert len(data_parts) == 1
        from google.protobuf.json_format import MessageToDict

        payload = MessageToDict(data_parts[0].data)
        assert payload["content"]["action_requests"][0]["name"] == "passthrough"

    async def test_valid_resume_completes_the_task(self):
        graph, _ = interrupt_graph(question={"action_requests": [{"name": "t", "args": {}, "id": "int-1"}]})
        msg = text_message("do it", context_id="c1", task_id="t1")
        executor, store, ctx, _, _ = await run_once(graph, msg, "t1", "c1")
        task = await store.get("t1", ctx)
        assert task.status.state == TASK_STATE_INPUT_REQUIRED

        # The real interrupt id is generated by langgraph and exposed as "hitl_id" in
        # the status message's data part - it is *not* the id we put in action_requests.
        from google.protobuf.json_format import MessageToDict, ParseDict
        from google.protobuf.struct_pb2 import Value

        data_parts = [p for p in task.status.message.parts if p.WhichOneof("content") == "data"]
        real_hitl_id = MessageToDict(data_parts[0].data)["hitl_id"]
        assert real_hitl_id != "int-1"

        resume_msg = Message(
            message_id=str(uuid.uuid4()),
            context_id="c1",
            task_id="t1",
            role=Role.ROLE_USER,
        )
        data = {"hitl_id": real_hitl_id, "decisions": [{"type": "approve"}]}
        value = Value()
        ParseDict(data, value)
        p = Part()
        p.data.CopyFrom(value)
        resume_msg.parts.append(p)

        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", resume_msg)
        events: list = []
        await drive(executor, resume_msg, "t1", "c1", store, ctx, queue, manager, events, ctx_task=await store.get("t1", ctx))
        task = await store.get("t1", ctx)
        assert task.status.state == TASK_STATE_COMPLETED

    async def test_mismatched_resume_produces_validation_error_artifact(self):
        graph, _ = interrupt_graph(question={"action_requests": [{"name": "t", "args": {}, "id": "int-1"}]})
        msg = text_message("do it", context_id="c1", task_id="t1")
        executor, store, ctx, _, _ = await run_once(graph, msg, "t1", "c1")

        bad = {"hitl_id": "wrong-id", "decisions": [{"type": "approve"}]}
        from google.protobuf.struct_pb2 import Value
        from google.protobuf.json_format import ParseDict

        resume_msg = Message(message_id=str(uuid.uuid4()), context_id="c1", task_id="t1", role=Role.ROLE_USER)
        v = Value()
        ParseDict(bad, v)
        p = Part()
        p.data.CopyFrom(v)
        resume_msg.parts.append(p)

        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", resume_msg)
        events: list = []
        await drive(executor, resume_msg, "t1", "c1", store, ctx, queue, manager, events, ctx_task=await store.get("t1", ctx))
        assert "hitl_validation_error" in artifacts_seen(events)
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_INPUT_REQUIRED

    async def test_text_only_message_on_input_required_is_rejected(self):
        graph, _ = interrupt_graph()
        msg = text_message("do it", context_id="c1", task_id="t1")
        executor, store, ctx, _, _ = await run_once(graph, msg, "t1", "c1")
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_INPUT_REQUIRED

        plain = text_message("just text", context_id="c1", task_id="t1")
        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", plain)
        events: list = []
        await drive(executor, plain, "t1", "c1", store, ctx, queue, manager, events, ctx_task=await store.get("t1", ctx))
        assert "hitl_validation_error" in artifacts_seen(events)

    async def test_cancel_while_input_required_marks_canceled(self):
        graph, _ = interrupt_graph()
        msg = text_message("do it", context_id="c1", task_id="t1")
        executor, store, ctx, _, _ = await run_once(graph, msg, "t1", "c1")
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_INPUT_REQUIRED

        cancel_req = CancelTaskRequest(id="t1")
        rc = RequestContext(call_context=ctx, request=cancel_req, task_id="t1", context_id="c1", task=await store.get("t1", ctx))
        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []
        await executor.cancel(rc, queue)
        await pump(queue, manager, events)
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_CANCELED


class TestCancel:
    async def test_cancel_requires_task_id(self):
        # The task id is read from current_task, else from the incoming message, so a
        # message must be present (with an empty task_id) to reach the validation branch.
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        req = CancelTaskRequest(id="")
        msg = text_message("x", context_id="c1", task_id="")
        rc = RequestContext(call_context=ServerCallContext(), request=req, task_id=None, context_id="c1")
        rc._params = SendMessageRequest(message=msg)
        with pytest.raises(Exception, match="Must assign task_id"):
            await executor.cancel(rc, EventQueueSource())

    async def test_cancel_requires_context_id(self):
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        req = CancelTaskRequest(id="t1")
        msg = text_message("x", context_id="", task_id="t1")
        rc = RequestContext(call_context=ServerCallContext(), request=req, task_id="t1", context_id=None)
        rc._params = SendMessageRequest(message=msg)
        with pytest.raises(Exception, match="Can not match context_id"):
            await executor.cancel(rc, EventQueueSource())

    async def test_cancel_without_message_raises_attribute_error(self):
        # Current behaviour: no message and no current_task -> AttributeError, not InvalidParamsError.
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        rc = RequestContext(call_context=ServerCallContext(), request=CancelTaskRequest(), task_id=None, context_id="c1")
        with pytest.raises(AttributeError):
            await executor.cancel(rc, EventQueueSource())

    async def test_cancel_unknown_task_is_noop(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        executor = GraphAgentExecutor(build_graph(), store)
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        req = CancelTaskRequest(id="ghost")
        msg = text_message("x", context_id="c1", task_id="ghost")
        rc = RequestContext(call_context=ctx, request=req, task_id="ghost", context_id="c1")
        rc._params = SendMessageRequest(message=msg)
        await executor.cancel(rc, EventQueueSource())  # must not raise

    async def test_cancel_terminal_task_is_noop(self):
        msg = text_message("hi", context_id="c1", task_id="t1")
        executor, store, ctx, _, _ = await run_once(build_graph(), msg, "t1", "c1")
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_COMPLETED
        req = CancelTaskRequest(id="t1")
        rc = RequestContext(call_context=ctx, request=req, task_id="t1", context_id="c1", task=await store.get("t1", ctx))
        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []
        await executor.cancel(rc, queue)
        await pump(queue, manager, events)
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_COMPLETED

    async def test_cancel_submitted_task_marks_canceled(self):
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        ts = Timestamp()
        ts.GetCurrentTime()
        await store.save(Task(id="t1", context_id="c1", status=TaskStatus(state=TASK_STATE_SUBMITTED, timestamp=ts)), ctx)
        executor = GraphAgentExecutor(build_graph(), store)
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        msg = text_message("hi", context_id="c1", task_id="t1")
        req = CancelTaskRequest(id="t1")
        rc = RequestContext(call_context=ctx, request=req, task_id="t1", context_id="c1", task=await store.get("t1", ctx))
        queue = EventQueueSource()
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []
        await executor.cancel(rc, queue)
        await pump(queue, manager, events)
        assert (await store.get("t1", ctx)).status.state == TASK_STATE_CANCELED


class TestCancelRunningTask:
    async def test_cancel_running_task_drains_it(self):
        graph, started = slow_graph(delay=5)
        store = InMemoryTaskStoreWrapper()
        ctx = ServerCallContext()
        executor = GraphAgentExecutor(graph, store, stale_seconds=120, heartbeat_interval=15)
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        queue = EventQueueSource()
        msg = text_message("hi", context_id="c1", task_id="t1")
        manager = TaskManager(store, ctx, "t1", "c1", msg)
        events: list = []

        async def pump_loop():
            for _ in range(20000):
                await pump(queue, manager, events)
                await asyncio.sleep(0.002)

        pt = asyncio.create_task(pump_loop())
        run = asyncio.create_task(executor.execute(make_context(msg, "t1", "c1"), queue))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            await asyncio.sleep(0.05)
            req = CancelTaskRequest(id="t1")
            rc = RequestContext(call_context=ctx, request=req, task_id="t1", context_id="c1", task=await store.get("t1", ctx))
            await asyncio.wait_for(executor.cancel(rc, queue), timeout=15)
        finally:
            run.cancel()
            try:
                await run
            except (asyncio.CancelledError, Exception):
                pass
            pt.cancel()
            try:
                await pt
            except asyncio.CancelledError:
                pass
            await pump(queue, manager, events)
        task = await store.get("t1", ctx)
        assert task is None or task.status.state in (TASK_STATE_CANCELED, TASK_STATE_COMPLETED, TASK_STATE_FAILED)


class TestHeartbeatAndRunControls:
    async def test_run_controls_are_cleared_after_completion(self):
        msg = text_message("hi", context_id="c1", task_id="t1")
        executor, _, _, _, _ = await run_once(build_graph(), msg, "t1", "c1")
        assert executor.run_controls == {}

    async def test_bind_runtime_without_store(self):
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        executor.bind_runtime_to_graph(InMemorySaver(), None)
        assert executor.graph_with_ck is not None

    async def test_bind_runtime_with_store(self):
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        from langgraph.store.memory import InMemoryStore

        executor.bind_runtime_to_graph(InMemorySaver(), InMemoryStore())
        assert executor.graph_with_ck is not None

    def test_defaults(self):
        executor = GraphAgentExecutor(build_graph(), InMemoryTaskStoreWrapper())
        assert executor.stale_seconds == 120
        assert executor.heartbeat_interval == 15
        assert executor.run_controls == {}


class TestConstants:
    def test_task_state_constants(self):
        assert TASK_STATE_SUBMITTED == STATE("TASK_STATE_SUBMITTED")
        assert TASK_STATE_WORKING == STATE("TASK_STATE_WORKING")
        assert TASK_STATE_COMPLETED == STATE("TASK_STATE_COMPLETED")
        assert TASK_STATE_CANCELED == STATE("TASK_STATE_CANCELED")
        assert TASK_STATE_FAILED == STATE("TASK_STATE_FAILED")
        assert TASK_STATE_INPUT_REQUIRED == STATE("TASK_STATE_INPUT_REQUIRED")

    def test_negative_graph_state_contains_terminal_failures(self):
        from langgraph_a2a_api.adaptor.agent_executor import negative_graph_state

        assert negative_graph_state == {
            TASK_STATE_CANCELED,
            TASK_STATE_FAILED,
            STATE("TASK_STATE_REJECTED"),
        }

    def test_drain_reason_steering(self):
        assert DRAIN_REASON_STEERING == "steering"
