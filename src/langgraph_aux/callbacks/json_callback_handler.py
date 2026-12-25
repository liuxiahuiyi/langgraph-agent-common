from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional, Union
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import _convert_to_message
from langchain_core.outputs import LLMResult
from langgraph.types import Command

from langgraph_aux.preprocessing.sanitize_to_jsonable_python import sanitize_to_jsonable_python


def get_system_timestamp() -> int:
    return int(datetime.now().timestamp() * 1000)


class JsonCallbackHandler(AsyncCallbackHandler, ABC):

    def __init__(self, graph_id: str, event_whitelist: Optional[set[str]] = None):
        self.graph_id = graph_id
        self._event_whitelist = event_whitelist

    @abstractmethod
    async def _send_payload(self, payload: dict[str, Any]) -> None:
        ...

    def format_content(self, content: Union[dict[str, Any], Command, list[Any]]) -> Optional[dict[str, Any]]:
        if isinstance(content, Command):
            return self._format_command(content)
        elif isinstance(content, BaseMessage):
            return {"messages": [self._format_message(content)]}
        elif isinstance(content, dict):
            return self._format_state(content)
        elif isinstance(content, list):
            merged: dict[str, Any] = {}
            for item in content:
                result = self.format_content(item)
                if result is None:
                    continue
                for k, v in result.items():
                    if isinstance(v, (list, set)):
                        existing = merged.get(k)
                        if existing is None:
                            merged[k] = []
                        elif not isinstance(existing, list):
                            merged[k] = [existing]
                        merged[k].extend(v)
                    else:
                        merged[k] = v
            return merged or None
        elif content is not None:
            result = sanitize_to_jsonable_python(content)
            if result and not isinstance(result, dict):
                return {"value": result}
            else:
                return result
        else:
            return None

    def _format_message(self, msg: Any) -> dict:
        if not isinstance(msg, BaseMessage):
            if isinstance(msg, dict):
                try:
                    msg = _convert_to_message(msg)
                except Exception:
                    pass
        if isinstance(msg, BaseMessage):
            return msg.model_dump(include={"content", "type", "id", "tool_calls", "name", "tool_call_id", "artifact", "status"})
        return sanitize_to_jsonable_python(msg)

    def _format_state(self, state: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for key, value in state.items():
            if key == "messages" and isinstance(value, list):
                result[key] = [self._format_message(msg) for msg in value]
            else:
                result[key] = sanitize_to_jsonable_python(value)
        return result

    def _format_command(self, cmd: Command) -> dict[str, Any]:
        result = {}
        if cmd.update and isinstance(cmd.update, dict):
            result = {**result, **self._format_state(cmd.update)}
        if cmd.resume:
            result["resume"] = sanitize_to_jsonable_python(cmd.resume)
        return result

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        if self._event_whitelist is not None and "chat_model_start" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "chat_model_start",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": sanitize_to_jsonable_python(metadata),
            "content": self.format_content({"messages": messages[0]}) if messages else None,
            "error": None,
            "device": sanitize_to_jsonable_python(serialized),
            "context_id": metadata.get("thread_id", None) if metadata else None,
            "task_id": metadata.get("task_id", None) if metadata else None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "llm_end" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "llm_end",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": None,
            "content": self.format_content({"messages": [response.generations[0][0].message]}) if response.generations and response.generations[0] else None,
            "error": None,
            "device": None,
            "context_id": None,
            "task_id": None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "llm_error" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "llm_error",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": None,
            "content": None,
            "error": str(error),
            "device": None,
            "context_id": None,
            "task_id": None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "chain_start" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "chain_start",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": sanitize_to_jsonable_python(metadata),
            "content": self.format_content(inputs),
            "error": None,
            "device": None,
            "context_id": metadata.get("thread_id", None) if metadata else None,
            "task_id": metadata.get("task_id", None) if metadata else None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "chain_end" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "chain_end",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": None,
            "content": self.format_content(outputs),
            "error": None,
            "device": None,
            "context_id": None,
            "task_id": None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "chain_error" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "chain_error",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": None,
            "content": None,
            "error": str(error),
            "device": None,
            "context_id": None,
            "task_id": None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        inputs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "tool_start" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "tool_start",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": sanitize_to_jsonable_python(metadata),
            "content": self.format_content(inputs),
            "error": None,
            "device": sanitize_to_jsonable_python(serialized),
            "context_id": metadata.get("thread_id", None) if metadata else None,
            "task_id": metadata.get("task_id", None) if metadata else None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "tool_end" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "tool_end",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": None,
            "content": self.format_content(output),
            "error": None,
            "device": None,
            "context_id": None,
            "task_id": None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        if self._event_whitelist is not None and "tool_error" not in self._event_whitelist:
            return
        payload = {
            "graph_id": self.graph_id,
            "stage": "tool_error",
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "metadata": None,
            "content": None,
            "error": str(error),
            "device": None,
            "context_id": None,
            "task_id": None,
            "trace_time": get_system_timestamp(),
        }
        await self._send_payload(payload)
