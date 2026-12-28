import logging
from collections.abc import AsyncIterator
from typing import Any, Union

from langchain_core.messages import AnyMessage, AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from langgraph.types import Command, Overwrite
from langgraph.errors import GraphRecursionError

from langgraph_aux.runtime.interrupts import get_interrupts

from .conversion import (
    langgraph_content_to_openai,
    langgraph_message_to_openai_delta,
    interrupts_to_openai_content,
    parse_interrupt_resume,
)
from ..models.openai_types import StreamChoiceDelta, DeltaAudio
from langgraph_a2a_api.adaptor.conversion import any_content_to_langgraph

from openai.types.chat import ChatCompletionMessage

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


class GraphExecutor:
    def __init__(self, graph: CompiledStateGraph):
        self.graph = graph
        self.graph_with_ck: CompiledStateGraph | None = None

    def bind_runtime(self, checkpointer: BaseCheckpointSaver, store: BaseStore | None = None):
        runtime = {"checkpointer": checkpointer}
        if store is not None:
            runtime["store"] = store
        self.graph_with_ck = self.graph.copy(runtime)

    async def invoke(
        self,
        user_content: str | list,
        context_id: str,
        metadata: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> tuple[ChatCompletionMessage, str]:
        if not self.graph_with_ck:
            raise RuntimeError("Graph runtime not initialized. Call bind_runtime first.")

        config, subgraphs = self._build_config(context_id, metadata)
        inputs = await self._prepare_inputs(user_content, config, subgraphs)

        try:
            result = await self.graph_with_ck.ainvoke(inputs, config=config, context=context or {})
        except GraphRecursionError as e:
            return ChatCompletionMessage(role="assistant", content=str(e)), "stop"

        state = await self.graph_with_ck.aget_state(config, subgraphs=subgraphs)
        interrupts = await get_interrupts(state, subgraphs, self.graph_with_ck)
        if interrupts:
            content = interrupts_to_openai_content(interrupts)
            return ChatCompletionMessage(role="assistant", content=content), "stop"

        messages = result.get("messages", [])
        messages = [m for m in messages if not isinstance(m, RemoveMessage)]
        if messages and isinstance(messages[-1], AIMessage):
            content, audio = langgraph_content_to_openai(messages[-1].content)
            return ChatCompletionMessage(role="assistant", content=content, audio=audio), "stop"
        else:
            return ChatCompletionMessage(role="assistant", content=""), "stop"

    async def stream(
        self,
        user_content: str | list,
        context_id: str,
        stream_mode: str = "updates",
        metadata: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> AsyncIterator[tuple[StreamChoiceDelta | None, str | None]]:
        if not self.graph_with_ck:
            raise RuntimeError("Graph runtime not initialized. Call bind_runtime first.")

        config, subgraphs = self._build_config(context_id, metadata)
        inputs = await self._prepare_inputs(user_content, config, subgraphs)

        if stream_mode == "custom":
            async for chunk in self._stream_custom(inputs, config, context or {}, subgraphs):
                yield chunk
        else:
            async for chunk in self._stream_updates(inputs, config, context or {}, subgraphs):
                yield chunk

    async def _stream_updates(
        self,
        inputs: Union[dict[str, list[AnyMessage]], Command],
        config: RunnableConfig,
        context: dict[str, Any],
        subgraphs: bool,
    ) -> AsyncIterator[tuple[StreamChoiceDelta | None, str | None]]:
        break_out = False
        try:
            async for _space, updates in self.graph_with_ck.astream(
                inputs, config=config, context=context, stream_mode="updates", subgraphs=subgraphs
            ):
                if break_out:
                    continue
                for step, update in updates.items():
                    if break_out:
                        continue
                    if not update:
                        continue
                    if step == "__interrupt__":
                        break_out = True
                    else:
                        messages = self._normalize_messages(update.get("messages"))
                        for msg in messages:
                            if isinstance(msg, RemoveMessage):
                                continue
                            delta = langgraph_message_to_openai_delta(msg)
                            if delta:
                                yield delta, None
        except GraphRecursionError as e:
            yield StreamChoiceDelta(content=str(e)), "stop"
            return

        if break_out:
            state = await self.graph_with_ck.aget_state(config, subgraphs=subgraphs)
            interrupts = await get_interrupts(state, subgraphs, self.graph_with_ck)
            if interrupts:
                content = interrupts_to_openai_content(interrupts)
                yield StreamChoiceDelta(content=content), "stop"
            else:
                yield None, "stop"
        else:
            yield None, "stop"

    async def _stream_custom(
        self,
        inputs: Union[dict[str, list[AnyMessage]], Command],
        config: RunnableConfig,
        context: dict[str, Any],
        subgraphs: bool,
    ) -> AsyncIterator[tuple[StreamChoiceDelta | None, str | None]]:
        try:
            async for _space, custom in self.graph_with_ck.astream(
                inputs, config=config, context=context, stream_mode="custom", subgraphs=subgraphs
            ):
                if not custom:
                    continue
                if isinstance(custom, str):
                    yield StreamChoiceDelta(content=custom), None
                else:
                    content, audio = langgraph_content_to_openai(any_content_to_langgraph(custom))
                    yield StreamChoiceDelta(content=content, audio=DeltaAudio(data=audio.data) if audio else None), None
        except GraphRecursionError as e:
            yield StreamChoiceDelta(content=str(e)), "stop"
            return

        state = await self.graph_with_ck.aget_state(config, subgraphs=subgraphs)
        interrupts = await get_interrupts(state, subgraphs, self.graph_with_ck)
        if interrupts:
            content = interrupts_to_openai_content(interrupts)
            yield StreamChoiceDelta(content=content), "stop"
            return

        messages = self._normalize_messages(state.values.get("messages"))
        if messages and not isinstance(messages[-1], (HumanMessage, RemoveMessage)) and messages[-1].content:
            delta = langgraph_message_to_openai_delta(messages[-1])
            if delta:
                yield delta, "stop"
                return
        yield None, "stop"

    async def _prepare_inputs(
        self,
        user_content: str | list,
        config: RunnableConfig,
        subgraphs: bool,
    ) -> Union[dict[str, list[AnyMessage]], Command]:
        current_state = await self.graph_with_ck.aget_state(config, subgraphs=subgraphs)
        current_interrupts = await get_interrupts(current_state, subgraphs, self.graph_with_ck)

        if current_interrupts:
            resume_data = parse_interrupt_resume(user_content)
            if resume_data is None:
                raise ValueError(
                    "Graph has pending interrupts requiring a valid resume payload."
                )
            current_interrupt_ids = [c.id for c in current_interrupts]
            resume_content = {
                item["hitl_id"]: {"decisions": item["decisions"]}
                for item in resume_data
            }
            if set(current_interrupt_ids) != set(resume_content.keys()):
                raise ValueError(
                    f"Resume payload must address all pending interrupt IDs: "
                    f"{current_interrupt_ids}. Got: {list(resume_content.keys())}"
                )
            return Command(resume=resume_content)
        else:
            user_message = HumanMessage(content=user_content)
            return {"messages": [user_message]}

    def _build_config(self, context_id: str, metadata: dict[str, Any] | None) -> tuple[RunnableConfig, bool]:
        # ``metadata`` is optional: the HTTP routes always supply the control keys,
        # but callers of invoke()/stream() may pass None or a partial dict.
        metadata = dict(metadata or {})
        subgraphs = metadata.pop("subgraphs", True)
        raw_limit = metadata.pop("recursion_limit", 300)
        try:
            recursion_limit = int(float(raw_limit))
        except (TypeError, ValueError):
            recursion_limit = 300

        config = {
            "configurable": {
                **metadata,
                "thread_id": context_id,
                "graph_id": self.graph.get_name(),
                "assistant_id": self.graph.get_name(),
            },
            "recursion_limit": recursion_limit,
        }
        return config, subgraphs

    def _normalize_messages(self, messages: Any) -> list[AnyMessage]:
        if messages is None:
            return []
        if isinstance(messages, Overwrite):
            messages = messages.value
        if isinstance(messages, list):
            return messages
        return []
