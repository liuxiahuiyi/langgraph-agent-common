from typing import Any, Union
import base64
import uuid

from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value

from a2a.types import Message, Part, Role

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.messages.content import KNOWN_BLOCK_TYPES

from langgraph_aux.utils.types import atomic_type
from langgraph_aux.preprocessing.sanitize_to_jsonable_python import sanitize_to_jsonable_python


def a2a_part_to_langgraph(part: Part) -> Union[str, dict[str, Any]]:
    part_type = part.WhichOneof("content")
    if part_type == "text":
        return {
            "type": "text",
            "text": part.text,
        }
    elif part_type == "data":
        data = MessageToDict(part.data)
        if isinstance(data, dict) and data.get("type") in KNOWN_BLOCK_TYPES:
            return data
        return {
            "type": "non_standard",
            "value": data,
        }
    elif part_type == "raw":
        file_block = {
            "type": "file",
            "base64": base64.b64encode(part.raw).decode("ascii"),
        }
        if part.media_type:
            file_block["mime_type"] = part.media_type
        if part.filename:
            file_block["extras"] = {"filename": part.filename}
        return file_block
    elif part_type == "url":
        file_block = {
            "type": "file",
            "url": part.url,
        }
        if part.media_type:
            file_block["mime_type"] = part.media_type
        if part.filename:
            file_block["extras"] = {"filename": part.filename}
        return file_block
    else:
        raise ValueError(f"Unknown a2a part type {part}.")


def langgraph_part_to_a2a(part: Union[str, dict[str, Any]]) -> Part:
    if isinstance(part, str):
        return Part(text = part)
    elif isinstance(part, dict) and part.get("type") in KNOWN_BLOCK_TYPES:
        part_type = part.get("type")
        if part_type == "text":
            return Part(text = part.get("text", ""))
        elif part_type == "reasoning":
            return Part(text = part.get("reasoning", ""))
        elif part_type in {"image", "audio", "video", "file"}:
            proto = Part()
            if "base64" in part:
                proto.raw = base64.b64decode(part["base64"])
            elif "url" in part:
                proto.url = part["url"]
            else:
                raise ValueError(f"Unknown langgraph file part type {part}.")
            if part.get("mime_type"):
                proto.media_type = part["mime_type"]
            extras = part.get("extras")
            if isinstance(extras, dict) and extras.get("filename"):
                proto.filename = extras["filename"]
            return proto
        elif part_type == "non_standard":
            raw = sanitize_to_jsonable_python(part["value"])
            value = ParseDict(raw, Value())
            proto = Part()
            proto.data.CopyFrom(value)
            return proto
        else:
            raw = sanitize_to_jsonable_python(part)
            value = ParseDict(raw, Value())
            proto = Part()
            proto.data.CopyFrom(value)
            return proto
    else:
        raise ValueError(f"Unknown langgraph part {part}.")

def a2a_message_to_langgraph(message: Message) -> AnyMessage:
    if message.parts and len(message.parts) == 1 and message.parts[0].WhichOneof("content") == "text":
        content = message.parts[0].text
    elif message.parts:
        content = [a2a_part_to_langgraph(part) for part in message.parts]
    else:
        content = ""
    if message.role == Role.Value("ROLE_USER"):
        return HumanMessage(
            id = message.message_id or str(uuid.uuid4()),
            content = content,
        )
    else:
        return AIMessage(
            id = message.message_id or str(uuid.uuid4()),
            content = content,
        )


def langgraph_content_to_a2a(content) -> list[Part]:
    if isinstance(content, str):
        return [langgraph_part_to_a2a(content)]
    return [langgraph_part_to_a2a(part) for part in content]


def _truncate_tool_result(value: Any, max_chars: int = 8192) -> Any:
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + f"\n...(truncated, {len(value)} chars total)"
    return value


def langgraph_message_to_a2a(message: AnyMessage, context_id: str, task_id: str) -> Message:
    if isinstance(message, HumanMessage):
        role = Role.Value("ROLE_USER")
        parts = langgraph_content_to_a2a(message.content)
    elif isinstance(message, AIMessage):
        role = Role.Value("ROLE_AGENT")
        parts = langgraph_content_to_a2a(message.content)
        if message.tool_calls:
            parts.extend([
                langgraph_part_to_a2a({"type": "non_standard", "value": {**tc, "type": "tool_call"}})
                for tc in message.tool_calls
            ])
        if message.invalid_tool_calls:
            parts.extend([
                langgraph_part_to_a2a({"type": "non_standard", "value": {**tc, "type": "invalid_tool_call"}})
                for tc in message.invalid_tool_calls
            ])
    elif isinstance(message, ToolMessage):
        role = Role.Value("ROLE_AGENT")
        result = _truncate_tool_result(message.content)
        tool_result = {"type": "tool_result", "tool_call_id": message.tool_call_id, "result": result}
        parts = [langgraph_part_to_a2a({"type": "non_standard", "value": tool_result})]
    else:
        role = Role.Value("ROLE_AGENT")
        parts = langgraph_content_to_a2a(message.content)
    metadata = {"author": message.name} if message.name else None
    return Message(
        role = role,
        parts = parts,
        message_id = message.id or str(uuid.uuid4()),
        task_id = task_id or "",
        context_id = context_id or "",
        metadata = metadata,
    )


def any_content_to_langgraph(custom: Any) -> Union[str, list[Union[str, dict[str, Any]]]]:
    if isinstance(custom, atomic_type):
        content = str(custom)
    elif isinstance(custom, list):
        content = []
        for part in custom:
            if isinstance(part, atomic_type):
                content.append(str(part))
            elif isinstance(part, dict):
                content.append({"type": "non_standard", "value": part})
            else:
                raise ValueError(f"Unsupported type of langgraph content part {part}.")
        if len(content) == 1 and isinstance(content[0], str):
            content = content[0]
    elif isinstance(custom, dict):
        content = [{"type": "non_standard", "value": custom}]
    else:
        raise ValueError(f"Unsupported type of langgraph message content {custom}.")
    try:
        HumanMessage(content = content)
    except Exception:
        raise ValueError(f"Unsupported type of langgraph message content {custom}.")
    return content
