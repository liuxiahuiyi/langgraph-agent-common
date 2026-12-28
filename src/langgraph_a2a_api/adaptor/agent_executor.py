import logging
from collections.abc import AsyncIterable
from typing import Any, Union
import asyncio
import contextvars
import json
import uuid
from datetime import datetime, timezone

from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.timestamp_pb2 import Timestamp

from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import AnyMessage, AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from langgraph.types import Command, Overwrite
from langgraph.typing import ContextT
from langgraph.errors import GraphRecursionError, GraphDrained
from langgraph.graph import END
from langgraph.runtime import RunControl

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater, TaskStore
from a2a.server.context import ServerCallContext
from a2a.types import Task, Message, Part, TaskState, TaskStatus, Role
from a2a.utils.errors import InternalError, InvalidParamsError
from a2a.helpers import new_text_message

from .conversion import a2a_message_to_langgraph, langgraph_message_to_a2a, any_content_to_langgraph, langgraph_part_to_a2a
from langgraph_aux.utils.types import atomic_type
from langgraph_aux.utils.lock import AsyncResourceLock
from langgraph_aux.preprocessing.sanitize_messages import sanitize_messages_for_llm
from langgraph_aux.preprocessing.hitl_validator import validate_HITLResponse
from langgraph_aux.runtime.interrupts import get_interrupts

logger = logging.getLogger(__name__)

task_id_var = contextvars.ContextVar("task_id", default = None)
context_id_var = contextvars.ContextVar("context_id", default = None)


class TaskContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.task_id = task_id_var.get()
        record.context_id = context_id_var.get()
        return True


TASK_STATE_SUBMITTED = TaskState.Value("TASK_STATE_SUBMITTED")
TASK_STATE_WORKING = TaskState.Value("TASK_STATE_WORKING")
TASK_STATE_COMPLETED = TaskState.Value("TASK_STATE_COMPLETED")
TASK_STATE_FAILED = TaskState.Value("TASK_STATE_FAILED")
TASK_STATE_CANCELED = TaskState.Value("TASK_STATE_CANCELED")
TASK_STATE_INPUT_REQUIRED = TaskState.Value("TASK_STATE_INPUT_REQUIRED")
TASK_STATE_REJECTED = TaskState.Value("TASK_STATE_REJECTED")

negative_graph_state = {TASK_STATE_CANCELED, TASK_STATE_FAILED, TASK_STATE_REJECTED}

STEERING_DRAINED_KEY = "_steering_drained"
DRAIN_REASON_STEERING = "steering"
START_TASK_RETRY_INTERVAL = 1
START_TASK_RETRY_MAX_ATTEMPTS = 30

class _QueueEventRecorder:
    def __init__(self, task_id: str, context_id: str, events: list, consumed: bool = False):
        self.task_id = task_id
        self.context_id = context_id
        self.events = events
        self.consumed = consumed

    async def add_artifact(self, parts: list[Part], artifact_id: str | None = None, name: str | None = None, metadata: dict[str, Any] | None = None, append: bool | None = None, last_chunk: bool | None = None, extensions: list[str] | None = None) -> None:
        self.events.append({
            "task_id": self.task_id,
            "context_id": self.context_id,
            "event_kind": "add_artifact",
            "state": None,
            "message": None,
            "parts": [MessageToDict(p) for p in parts],
            "artifact_id": artifact_id,
            "name": name,
            "append": append,
            "consumed": self.consumed,
        })

    async def update_status(self, state: int, message: Message | None = None, timestamp: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        self.events.append({
            "task_id": self.task_id,
            "context_id": self.context_id,
            "event_kind": "update_status",
            "state": state,
            "message": MessageToDict(message) if message else None,
            "parts": None,
            "artifact_id": None,
            "name": None,
            "append": None,
            "consumed": self.consumed,
        })

class GraphAgentExecutor(AgentExecutor):
    def __init__(self, graph: CompiledStateGraph, task_store: TaskStore, stale_seconds: int = 120, heartbeat_interval: int = 15):
        super().__init__()
        self.graph = graph
        self.graph_with_ck = None
        self.task_store = task_store
        self.run_controls: dict[str, RunControl] = {}
        self.lock = AsyncResourceLock()
        self.stale_seconds = stale_seconds
        self.heartbeat_interval = heartbeat_interval

    def bind_runtime_to_graph(self, checkpointer: BaseCheckpointSaver, store: BaseStore | None = None):
        runtime = {"checkpointer": checkpointer}
        if store is not None:
            runtime["store"] = store
        self.graph_with_ck = self.graph.copy(runtime)

    async def _heartbeat_loop(self, task_id: str) -> None:
        failed_attempts = 0
        try:
            while True:
                await asyncio.sleep(self.heartbeat_interval)
                try:
                    await self.task_store.heartbeat(task_id)
                except Exception:
                    failed_attempts += 1
                    if failed_attempts == 1:
                        logger.warning("event=heartbeat_failed: heartbeat write failed, last_updated may go stale", exc_info=True)
                    continue
                if failed_attempts:
                    logger.warning("event=heartbeat_recovered: heartbeat write succeeded again after %d failed attempt(s)", failed_attempts)
                    failed_attempts = 0
        except asyncio.CancelledError:
            raise

    async def _replay_queue_event(self, event, updater: TaskUpdater) -> None:
        if event.event_kind == "add_artifact":
            await updater.add_artifact(
                parts = [ParseDict(p, Part()) for p in event.parts] if event.parts else [],
                artifact_id = event.artifact_id,
                name = event.name,
                append = bool(event.append),
                last_chunk = False,
            )
        elif event.event_kind == "update_status":
            message = ParseDict(event.message, Message()) if event.message else None
            state = TASK_STATE_SUBMITTED if event.state == TASK_STATE_WORKING else event.state
            await updater.update_status(state = state, message = message)

    async def _wait_for_merge_or_claim(self, task_id: str, context_id: str, blocker_task_id: str, updater: TaskUpdater, call_context: ServerCallContext) -> bool:
        poll_interval = 2
        while True:
            self_task = await self.task_store.get(task_id, call_context)
            if self_task is None or self_task.status.state != TASK_STATE_SUBMITTED:
                return True

            blocker_task = await self.task_store.get(blocker_task_id, call_context)
            blocker_ended = blocker_task is None or blocker_task.status.state == TASK_STATE_COMPLETED or blocker_task.status.state == TASK_STATE_INPUT_REQUIRED or blocker_task.status.state in negative_graph_state
            blocker_fresh = await self.task_store.last_updated_is_fresh(blocker_task_id, self.stale_seconds)
            events = await self.task_store.get_unconsumed_queue_events(task_id)
            for event in events:
                await self.task_store.mark_queue_event_consumed(event.row_id)
                await self._replay_queue_event(event, updater)
                if event.event_kind == "update_status" and (event.state == TASK_STATE_COMPLETED or event.state in negative_graph_state):
                    return True
                if event.event_kind == "update_status" and event.state == TASK_STATE_INPUT_REQUIRED:
                    return True

            if blocker_ended or not blocker_fresh:
                has_claimed = await self.task_store.queue_has_any_event(task_id)
                if has_claimed:
                    message = "Task failed because its owning merged execution ended without processing it." if blocker_ended else "Task failed because its owning merged execution became unreachable."
                    await updater.update_status(TASK_STATE_FAILED, new_text_message(message))
                    return True
                return False

            await asyncio.sleep(poll_interval)

    async def stream_graph(self, raw_message: Message | None, pending_message: Message, context_id: str, task_id: str, metadata: dict[str, Any], updater: TaskUpdater, call_context: ServerCallContext):
        context = MessageToDict(pending_message.metadata) if pending_message and pending_message.metadata else {}
        try:
            recursion_limit = int(float(metadata.get("recursion_limit", 300)))
        except (ValueError, TypeError):
            recursion_limit = 300
        stream_mode = metadata.get("stream_mode", "updates")
        subgraphs = metadata.get("subgraphs", True)

        config = {
            "configurable": {
                **metadata,
                "thread_id": context_id,
                "graph_id": self.graph.get_name(),
                "assistant_id": self.graph.get_name(),
                "task_id": task_id,
            },
            "recursion_limit": recursion_limit,
        }

        inputs, appended_artifacts = await self._build_initial_inputs(raw_message, pending_message, config, subgraphs)
        merged_task_appended_artifacts = {}
        seen_message_ids: dict = {}
        seen_message_ids_limit = recursion_limit * 2

        while True:
            run_control = RunControl()
            self.run_controls[task_id] = run_control
            claimed_tasks = []
            try:
                if stream_mode == "updates":
                    async for updates in self._stream_graph_updates(inputs, config, context, subgraphs, run_control):
                        if updates.get(STEERING_DRAINED_KEY):
                            continue
                        if merged_task_appended_artifacts:
                            await self._broadcast_to_merged_tasks(updates, context_id, merged_task_appended_artifacts)
                        await self._update_task(updates, context_id, task_id, updater, appended_artifacts, seen_message_ids, seen_message_ids_limit)
                        claimed = await self._maybe_request_steering_drain(updates, context_id, task_id, run_control)

                        if claimed:
                            claimed_tasks = claimed
                elif stream_mode == "custom":
                    async for custom in self._stream_graph_custom(inputs, config, context, subgraphs, run_control):
                        if custom.get(STEERING_DRAINED_KEY):
                            continue
                        if merged_task_appended_artifacts:
                            await self._broadcast_to_merged_tasks(custom, context_id, merged_task_appended_artifacts)
                        await self._update_task(custom, context_id, task_id, updater, appended_artifacts, seen_message_ids, seen_message_ids_limit)
                        claimed = await self._maybe_request_steering_drain(custom, context_id, task_id, run_control)
                        if claimed:
                            claimed_tasks = claimed
                else:
                    raise ValueError(f"Unsupported stream_mode {stream_mode}.")
            finally:
                self.run_controls.pop(task_id, None)

            if run_control.drain_reason != DRAIN_REASON_STEERING:
                break

            if not claimed_tasks:
                raise InternalError(message=f"Task {task_id} requested steering drain but claimed no tasks, this should be unreachable.")
            claimed_sorted = sorted(claimed_tasks, key = lambda t: t.status.timestamp.ToDatetime())
            placeholder_events = []
            for t in claimed_sorted:
                recorder = _QueueEventRecorder(t.id, context_id, placeholder_events, consumed = True)
                await recorder.update_status(TASK_STATE_SUBMITTED)
            await self.task_store.append_queue_events(placeholder_events)
            for claimed_task in claimed_sorted:
                merged_task_appended_artifacts[claimed_task.id] = set()
            inputs = {"messages": sanitize_messages_for_llm([a2a_message_to_langgraph(t.status.message) for t in claimed_sorted])}

            self_task = await self.task_store.get(task_id, call_context)
            if self_task is None or self_task.status.state in negative_graph_state or self_task.status.state == TASK_STATE_COMPLETED:
                return

    async def _cancel_pending_interrupt(self, context_id: str) -> None:
        config = {
            "configurable": {
                "thread_id": context_id,
            },
        }
        await self.graph_with_ck.aupdate_state(config, None, as_node=END)

    def _extract_a2a_hitl_resume_content(self, message: Message) -> dict:
        resume_content = {}
        for p in message.parts:
            if not p.HasField("data"):
                continue
            data_dict = MessageToDict(p.data)
            if validate_HITLResponse(data_dict):
                resume_content[data_dict["hitl_id"]] = {"decisions": data_dict["decisions"]}
        return resume_content

    def _extract_question_actions(self, question_message: Message) -> dict:
        actions = {}
        if not question_message or not question_message.parts:
            return actions
        for p in question_message.parts:
            if not p.HasField("data"):
                continue
            data_dict = MessageToDict(p.data)
            hitl_id = data_dict.get("hitl_id")
            if hitl_id is not None:
                actions[hitl_id] = data_dict.get("content", {}).get("action_requests", [])
        return actions

    def _build_fallback_text_message(self, question_actions: dict, resume_content: dict) -> Message:
        fragments = []
        for hitl_id, action_requests in question_actions.items():
            decisions = resume_content[hitl_id]["decisions"]
            fragments.append(f"[hitl_id={hitl_id}]")
            for i, (action_request, decision) in enumerate(zip(action_requests, decisions), start = 1):
                fragments.append(f"  Request {i}: {json.dumps(action_request, ensure_ascii=False)}")
                fragments.append(f"  Decision {i}: {json.dumps(decision, ensure_ascii=False)}")
        text = "[Human-in-the-loop approval request(s) and the user's decision(s), paired in order]\n" + "\n".join(fragments)
        return new_text_message(text, role = Role.ROLE_USER)

    async def _preprocess_existing_task(self, task_id: str, context_id: str, message: Message, call_context: ServerCallContext, event_queue: EventQueue, updater: TaskUpdater) -> tuple[bool, Message | None, Message | None]:
        exist_task = await self.task_store.get(task_id, call_context)
        if exist_task is None:
            ts = Timestamp()
            ts.FromDatetime(datetime.now(timezone.utc))
            enqueue_task = Task(
                id = task_id,
                context_id = context_id,
                status = TaskStatus(state = TASK_STATE_SUBMITTED, timestamp = ts),
            )
            await event_queue.enqueue_event(enqueue_task)
            return (True, None, message)

        if exist_task.status.state == TASK_STATE_INPUT_REQUIRED:
            resume_content = self._extract_a2a_hitl_resume_content(message)
            question_actions = self._extract_question_actions(exist_task.status.message)
            unmatched_reasons = []
            for hitl_id, action_requests in question_actions.items():
                if hitl_id not in resume_content:
                    unmatched_reasons.append(f"{hitl_id} (missing answer)")
                elif len(resume_content[hitl_id]["decisions"]) != len(action_requests):
                    unmatched_reasons.append(f"{hitl_id} (expected {len(action_requests)} decisions, got {len(resume_content[hitl_id]['decisions'])})")
            if unmatched_reasons:
                error_text = f"Answer for task {task_id} does not match the pending HITL question (state={TaskState.Name(exist_task.status.state)}), unmatched hitl_id: {sorted(unmatched_reasons)}."
                await updater.add_artifact(
                    parts = [Part(text = error_text)],
                    name = "hitl_validation_error",
                    append = False,
                    last_chunk = True,
                )
                return (False, None, None)
            raw_message = Message()
            raw_message.CopyFrom(message)
            pending_message = self._build_fallback_text_message(question_actions, resume_content)
            await self.task_store.clear_queue_events(task_id)
            return (True, raw_message, pending_message)

        logger.error(f"event=preprocess_invalid_state: task cannot accept a new message while in state {TaskState.Name(exist_task.status.state)}")
        raise InternalError(message=f"Task {task_id} cannot accept a new message while in state {TaskState.Name(exist_task.status.state)}.")

    async def _build_initial_inputs(self, raw_message: Message | None, pending_message: Message, config: dict, subgraphs: bool):
        appended_artifacts = set()

        current_state = await self.graph_with_ck.aget_state(config, subgraphs=subgraphs)
        current_interrupts = await get_interrupts(current_state, subgraphs, self.graph_with_ck)

        if raw_message is not None:
            resume_content = self._extract_a2a_hitl_resume_content(raw_message)
            if current_interrupts and resume_content and set(c.id for c in current_interrupts) == set(resume_content.keys()):
                inputs = Command(resume = resume_content)
                for k, v in current_state.values.items():
                    if k in {"messages", "graph_status"} or not v or not isinstance(v, (list, set, tuple)):
                        continue
                    appended_artifacts.add(k)
                return inputs, appended_artifacts

        if current_interrupts:
            await self._cancel_pending_interrupt(config["configurable"]["thread_id"])

        langgraph_pending_message = a2a_message_to_langgraph(pending_message)
        inputs = {"messages": sanitize_messages_for_llm([langgraph_pending_message])}
        return inputs, appended_artifacts

    async def _maybe_request_steering_drain(self, updates: dict[str, Any], context_id: str, task_id: str, run_control: RunControl) -> list[Task]:
        if run_control.drain_requested:
            return []
        if updates.get("graph_status") != TASK_STATE_WORKING:
            return []
        claimable = await self.task_store.claim_submitted_tasks(context_id, task_id, self.stale_seconds)
        if claimable:
            run_control.request_drain(reason = DRAIN_REASON_STEERING)
        return claimable

    async def _broadcast_to_merged_tasks(self, updates: dict[str, Any], context_id: str, merged_task_appended_artifacts: dict) -> None:
        events = []
        for merged_task_id, appended_artifacts in merged_task_appended_artifacts.items():
            recorder = _QueueEventRecorder(merged_task_id, context_id, events)
            await self._update_task(updates, context_id, merged_task_id, recorder, appended_artifacts)
        await self.task_store.append_queue_events(events)

    def _normalize_messages(self, messages: Any) -> list[AnyMessage]:
        if messages is None:
            return []
        if isinstance(messages, Overwrite):
            messages = messages.value
        if isinstance(messages, list):
            return messages
        raise ValueError(f"Unsupported type of messages: {type(messages).__name__}")

    def _remember_message_id(self, seen_message_ids: dict, message_id: str, limit: int) -> None:
        if message_id in seen_message_ids:
            return
        if len(seen_message_ids) >= limit:
            oldest = next(iter(seen_message_ids))
            del seen_message_ids[oldest]
        seen_message_ids[message_id] = None

    async def _update_task(self, state: dict[str, Any], context_id: str, task_id: str, updater: TaskUpdater, appended_artifacts: set, seen_message_ids: dict | None = None, seen_message_ids_limit: int = 600):
        if not state:
            return
        for k, v in state.items():
            append = False
            if k in {"messages", "graph_status"} or not v:
                continue
            if isinstance(v, (list, set, tuple)):
                parts = []
                for part in v:
                    if isinstance(part, atomic_type):
                        parts.append(langgraph_part_to_a2a(str(part)))
                    else:
                        parts.append(langgraph_part_to_a2a({"type": "non_standard", "value": part}))
                if k in appended_artifacts:
                    append = True
                else:
                    appended_artifacts.add(k)
            elif isinstance(v, atomic_type):
                parts = [langgraph_part_to_a2a(str(v))]
            else:
                parts = [langgraph_part_to_a2a({"type": "non_standard", "value": v})]

            await updater.add_artifact(
                parts = parts,
                artifact_id = k,
                name = k,
                append = append,
                last_chunk = False,
            )
        messages = [
            message for message in state.get("messages", [])
            if not isinstance(message, RemoveMessage) and (seen_message_ids is None or message.id is None or message.id not in seen_message_ids)
        ]
        for message in messages[0:-1]:
            await updater.update_status(
                state = TASK_STATE_WORKING,
                message = langgraph_message_to_a2a(message, context_id, task_id),
            )

        if state["graph_status"] == TASK_STATE_COMPLETED or state["graph_status"] in negative_graph_state or len(messages) > 0:
            await updater.update_status(
                state = state["graph_status"],
                message = langgraph_message_to_a2a(messages[-1], context_id, task_id) if len(messages) > 0 else None,
            )

        if seen_message_ids is not None:
            for message in messages:
                if message.id is not None:
                    self._remember_message_id(seen_message_ids, message.id, seen_message_ids_limit)

    def _build_drain_update(self, control: RunControl) -> dict[str, Any]:
        if control.drain_reason == DRAIN_REASON_STEERING:
            return {"graph_status": TASK_STATE_WORKING, STEERING_DRAINED_KEY: True}
        return {"graph_status": TASK_STATE_CANCELED, "messages": [AIMessage(content="Task canceled.")]}

    async def _stream_graph_updates(self, inputs: Union[dict[str, list[AnyMessage]], Command], config: RunnableConfig, context: ContextT, subgraphs: bool, control: RunControl) -> AsyncIterable[dict[str, Any]]:
        graph_status = TASK_STATE_WORKING
        break_out = False
        pre_yield = None
        try:
            async for space, updates in self.graph_with_ck.astream(inputs, config = config, context = context, stream_mode = "updates", subgraphs = subgraphs, control = control):
                if break_out:
                    continue
                for step, update in updates.items():
                    if break_out:
                        continue
                    if not update:
                        continue
                    if pre_yield is not None:
                        yield pre_yield
                        pre_yield = None
                    if step == "__interrupt__":
                        break_out = True
                    else:
                        messages = self._normalize_messages(update.get("messages"))
                        graph_status = TASK_STATE_WORKING
                        pre_yield = {
                            **update,
                            "messages": messages,
                            "graph_status": graph_status,
                        }
            if not break_out:
                graph_status = TASK_STATE_COMPLETED
                yield {
                    **(pre_yield or {}),
                    "graph_status": graph_status,
                }
            else:
                current_state_after = await self.graph_with_ck.aget_state(config, subgraphs=subgraphs)
                current_interrupts_after = await get_interrupts(current_state_after, subgraphs, self.graph_with_ck)
                if not current_interrupts_after:
                    raise RuntimeError("__interrupt__ step encountered but no pending interrupts found in state.")
                graph_status = TASK_STATE_INPUT_REQUIRED
                yield {
                    "messages": [AIMessage(content=any_content_to_langgraph([{"hitl_id": interrupt.id, "content": interrupt.value} for interrupt in current_interrupts_after]))],
                    "graph_status": graph_status,
                }


        except GraphRecursionError as e:
            if pre_yield is not None:
                yield pre_yield
            graph_status = TASK_STATE_FAILED
            yield {
                "messages": [AIMessage(content=str(e))],
                "graph_status": graph_status,
            }
        except GraphDrained:
            if pre_yield is not None:
                yield pre_yield
            yield self._build_drain_update(control)
    async def _stream_graph_custom(self, inputs: Union[dict[str, list[AnyMessage]], Command], config: RunnableConfig, context: ContextT, subgraphs: bool, control: RunControl) -> AsyncIterable[dict[str, Any]]:
        graph_recursion_error = None
        drain_update = None
        try:
            async for space, custom in self.graph_with_ck.astream(inputs, config = config, context = context, stream_mode = "custom", subgraphs = subgraphs, control = control):
                if not custom:
                    yield {}
                    continue
                yield {
                    "messages": [AIMessage(content=any_content_to_langgraph(custom))],
                    "graph_status": TASK_STATE_WORKING,
                }
        except GraphRecursionError as e:
            graph_recursion_error = str(e)
        except GraphDrained:
            drain_update = self._build_drain_update(control)

        if drain_update is not None and drain_update.get(STEERING_DRAINED_KEY):
            yield drain_update
            return

        current_state_after = await self.graph_with_ck.aget_state(config, subgraphs=subgraphs)
        current_interrupts_after = await get_interrupts(current_state_after, subgraphs, self.graph_with_ck)
        if current_interrupts_after:
            yield {
                "messages": [AIMessage(content=any_content_to_langgraph([{"hitl_id": interrupt.id, "content": interrupt.value} for interrupt in current_interrupts_after]))],
                "graph_status": TASK_STATE_INPUT_REQUIRED,
            }
        else:
            if graph_recursion_error:
                graph_status = TASK_STATE_FAILED
                messages_raw = [AIMessage(content=graph_recursion_error)]
            elif drain_update is not None:
                graph_status = drain_update["graph_status"]
                messages_raw = drain_update["messages"]
            else:
                graph_status = TASK_STATE_COMPLETED
                messages_raw = self._normalize_messages(current_state_after.values.get("messages"))
            if len(messages_raw) > 0 and not isinstance(messages_raw[-1], HumanMessage) and messages_raw[-1].content:
                messages = [messages_raw[-1]]
            else:
                messages = []
            yield {
                **current_state_after.values,
                "graph_status": graph_status,
                "messages": messages,
            }

    async def _await_status_landed(self, task_id: str, expected_state: int, call_context: ServerCallContext) -> None:
        retry_count = 0
        while True:
            self_task = await self.task_store.get(task_id, call_context)
            if self_task is not None and self_task.status.state == expected_state:
                return
            retry_count += 1
            if retry_count > START_TASK_RETRY_MAX_ATTEMPTS:
                raise InternalError(message=f"Task {task_id} status update to {TaskState.Name(expected_state)} is not visible yet after {retry_count} retries.")
            await asyncio.sleep(START_TASK_RETRY_INTERVAL)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if not self.graph_with_ck:
            logger.error("event=checkpointer_not_bound: checkpointer of langgraph is not initialized")
            raise InternalError(message="Checkpointer of langgraph is not initialized.")
        if not context.message:
            logger.error("event=execute_missing_message: request message is required")
            raise InvalidParamsError(message="Request message is required.")

        task_id = context.current_task.id if context.current_task else context.message.task_id or str(uuid.uuid4())
        context_id = context.current_task.context_id if context.current_task else context.message.context_id or str(uuid.uuid4())
        task_id_var.set(task_id)
        context_id_var.set(context_id)
        updater = TaskUpdater(event_queue, task_id, context_id)

        proceed, raw_message, pending_message = await self._preprocess_existing_task(task_id, context_id, context.message, context.call_context, event_queue, updater)
        if not proceed:
            return

        heartbeat_task = asyncio.create_task(self._heartbeat_loop(task_id))

        @self.lock.async_resource_lock(context_id)
        async def start_task() -> tuple[str, Task | None]:
            working_tasks = await self.task_store.get_tasks_by_status(context_id, [TASK_STATE_WORKING], stale_seconds = self.stale_seconds)
            self_task = await self.task_store.get(task_id, context.call_context)

            if self_task is None:
                return ("retry", None)

            if self_task.status.state in negative_graph_state or self_task.status.state == TASK_STATE_COMPLETED:
                return ("terminated", None)

            if self_task.status.state == TASK_STATE_WORKING:
                raise InternalError(message=f"Task {task_id} unexpectedly found in WORKING state before acquiring the execution role.")

            for working_task in working_tasks:
                await updater.update_status(TASK_STATE_SUBMITTED, pending_message)
                await self._await_status_landed(task_id, TASK_STATE_SUBMITTED, context.call_context)
                return ("busy", working_task)

            await updater.start_work(None)
            await self._await_status_landed(task_id, TASK_STATE_WORKING, context.call_context)
            return ("started", None)

        try:
            retry_count = 0
            while True:
                role, blocker = await start_task()
                if role == "terminated":
                    return
                if role == "retry":
                    retry_count += 1
                    if retry_count > START_TASK_RETRY_MAX_ATTEMPTS:
                        raise InternalError(message=f"Task {task_id} is not visible in task store after {retry_count} retries.")
                    await asyncio.sleep(START_TASK_RETRY_INTERVAL)
                    continue
                if role == "busy":
                    done = await self._wait_for_merge_or_claim(task_id, context_id, blocker.id, updater, context.call_context)
                    if not done:
                        retry_count += 1
                        if retry_count > START_TASK_RETRY_MAX_ATTEMPTS:
                            raise InternalError(message=f"Task {task_id} failed to acquire execution role after {retry_count} retries.")
                        await asyncio.sleep(START_TASK_RETRY_INTERVAL)
                        continue
                    return
                if role == "started":
                    break
                raise InternalError(message=f"Task {task_id} start_task() returned unexpected role: {role}.")

            await self.stream_graph(raw_message, pending_message, context_id, task_id, context.metadata or {}, updater, context.call_context)
        except Exception as e:
            logger.error("event=execute_failed: aborted during role acquisition or graph streaming", exc_info=True)
            error_text = str(e)
            if not error_text or "<object object" in error_text:
                error_text = f"Task failed with {type(e).__name__} (no readable error detail)"
            raise InternalError(message=error_text)

        except asyncio.CancelledError:
            try:
                await updater.cancel(new_text_message("Task canceled."))
            except Exception:
                logger.warning("event=task_cancel_terminal_race: skip cancel message", exc_info=True)
            raise
        finally:
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions = True)
            await asyncio.sleep(0)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.current_task.id if context.current_task else context.message.task_id or None
        if not task_id:
            logger.error("event=cancel_missing_task_id: must assign task_id for canceling task")
            raise InvalidParamsError(message="Must assign task_id for canceling task.")
        context_id = context.current_task.context_id if context.current_task else context.message.context_id or None
        if not context_id:
            logger.error(f"event=cancel_missing_context_id: can not match context_id for canceling task {task_id}")
            raise InvalidParamsError(message=f"Can not match context_id for canceling task {task_id}.")
        task_id_var.set(task_id)
        context_id_var.set(context_id)

        cancel_updater = TaskUpdater(event_queue, task_id, context_id)

        @self.lock.async_resource_lock(context_id)
        async def decide_cancel() -> bool:
            exist_task = await self.task_store.get(task_id, context.call_context)
            if exist_task is None:
                return False
            if exist_task.status.state == TASK_STATE_INPUT_REQUIRED:
                config = {
                    "configurable": {
                        "thread_id": context_id,
                    },
                }
                try:
                    await self.graph_with_ck.aupdate_state(config, None, as_node=END)
                except Exception:
                    logger.warning("event=cancel_input_required_race: aupdate_state failed", exc_info=True)
                finally:
                    try:
                        await cancel_updater.update_status(TASK_STATE_CANCELED, message=None)
                    except Exception:
                        logger.error("event=cancel_input_required_status_update_failed: failed to write CANCELED status", exc_info=True)
                return False

            if task_id in self.run_controls:
                self.run_controls[task_id].request_drain()
                return True
            if exist_task.status.state != TASK_STATE_COMPLETED and exist_task.status.state not in negative_graph_state:
                await cancel_updater.update_status(TASK_STATE_CANCELED, message=None)
                return False
            return False

        needs_drain_wait = await decide_cancel()
        if needs_drain_wait:
            for _ in range(60):
                if task_id not in self.run_controls:
                    break
                await asyncio.sleep(2)
            self.run_controls.pop(task_id, None)


