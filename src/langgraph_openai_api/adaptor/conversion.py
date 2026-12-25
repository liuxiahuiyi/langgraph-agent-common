import json
import time
import uuid
from typing import Any, Union

from langchain_core.messages import AnyMessage, AIMessage, HumanMessage, ToolMessage

from langgraph_aux.preprocessing.hitl_validator import validate_HITLResponse
from ..models.openai_types import ChatMessageContent, StreamChoiceDelta, DeltaAudio

from openai.types.chat.chat_completion_audio import ChatCompletionAudio
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall, ChoiceDeltaToolCallFunction


def openai_content_to_langgraph(content: str | list[ChatMessageContent]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        converted = _openai_part_to_langgraph(part)
        if converted is not None:
            parts.append(converted)
    if not parts:
        return ""
    if len(parts) == 1 and isinstance(parts[0], dict) and parts[0].get("type") == "text":
        return parts[0]["text"]
    return parts


def _openai_part_to_langgraph(part: ChatMessageContent) -> dict[str, Any] | None:
    if part.type == "text":
        if not part.text:
            return None
        return {"type": "text", "text": part.text}
    elif part.type == "image_url":
        image_url = getattr(part, "image_url", None)
        if not image_url:
            return None
        url = image_url.get("url") if isinstance(image_url, dict) else str(image_url)
        if url.startswith("data:"):
            meta, _, base64_data = url.partition(",")
            parts = meta.split(";")
            mime_type = parts[0].replace("data:", "")
            return {"type": "image", "base64": base64_data, "mime_type": mime_type}
        else:
            return {"type": "image", "url": url}
    elif part.type == "input_audio":
        input_audio = getattr(part, "input_audio", None)
        if not input_audio:
            return None
        if isinstance(input_audio, dict):
            data = input_audio.get("data", "")
            fmt = input_audio.get("format", "wav")
        else:
            data = str(input_audio)
            fmt = "wav"
        return {"type": "audio", "base64": data, "mime_type": f"audio/{fmt}"}
    elif part.type == "file":
        file_data = getattr(part, "file", None)
        if not file_data:
            return None
        if isinstance(file_data, dict):
            base64_data = file_data.get("file_data")
            filename = file_data.get("filename")
        else:
            base64_data = None
            filename = None
        if not base64_data:
            return None
        result: dict[str, Any] = {"type": "file", "base64": base64_data}
        if filename:
            mime_type = _guess_mime_type(filename)
            if mime_type:
                result["mime_type"] = mime_type
            result["extras"] = {"filename": filename}
        return result
    else:
        raise ValueError(f"Unsupported content part type: '{part.type}'. Allowed types: text, image_url, input_audio, file.")


def _guess_mime_type(filename: str) -> str | None:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    mime_map = {
        "pdf": "application/pdf",
        "txt": "text/plain",
        "csv": "text/csv",
        "json": "application/json",
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "mp3": "audio/mp3",
        "wav": "audio/wav",
        "mp4": "video/mp4",
    }
    return mime_map.get(ext)


def langgraph_content_to_openai(content: Union[str, list[Any]]) -> tuple[str | None, ChatCompletionAudio | None]:
    if isinstance(content, str):
        return content, None
    text_parts = []
    audio = None
    for part in content:
        if isinstance(part, str):
            text_parts.append(part)
        elif isinstance(part, dict):
            part_type = part.get("type", "")
            if part_type in ("text", "reasoning"):
                text_parts.append(part.get("text", "") or part.get("reasoning", ""))
            elif part_type == "audio":
                base64_data = part.get("base64", "")
                transcript = "".join(text_parts)
                audio = ChatCompletionAudio(
                    id=f"audio_{uuid.uuid4().hex[:24]}",
                    data=base64_data,
                    expires_at=int(time.time()) + 3600,
                    transcript=transcript,
                )
            else:
                text_parts.append(json.dumps(part, ensure_ascii=False))
        else:
            text_parts.append(str(part))
    text = "".join(text_parts) or None
    return text, audio


def interrupts_to_openai_content(interrupts: list[Any]) -> str:
    payload = [{"hitl_id": interrupt.id, "content": interrupt.value} for interrupt in interrupts]
    return json.dumps(payload, ensure_ascii=False)


def parse_interrupt_resume(content: str | list) -> list[dict[str, Any]] | None:
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
        content = "".join(text_parts)
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None
    if not parsed:
        return None
    valid_items = [item for item in parsed if validate_HITLResponse(item)]
    return valid_items if valid_items else None


def langgraph_message_to_openai_delta(msg: AnyMessage) -> StreamChoiceDelta | None:
    if isinstance(msg, AIMessage):
        content, audio = langgraph_content_to_openai(msg.content) if msg.content else (None, None)
        tool_calls = None
        if msg.tool_calls:
            tool_calls = [
                ChoiceDeltaToolCall(
                    index=i,
                    id=tc.get("id") or tc.get("tool_call_id") or "",
                    type="function",
                    function=ChoiceDeltaToolCallFunction(
                        name=tc.get("name", ""),
                        arguments=json.dumps(tc.get("args", {}), ensure_ascii=False) if isinstance(tc.get("args"), dict) else tc.get("args", ""),
                    ),
                )
                for i, tc in enumerate(msg.tool_calls)
            ]
        delta_audio = DeltaAudio(data=audio.data) if audio else None
        return StreamChoiceDelta(content=content, audio=delta_audio, tool_calls=tool_calls)
    elif isinstance(msg, HumanMessage):
        content, _ = langgraph_content_to_openai(msg.content) if msg.content else (None, None)
        return StreamChoiceDelta(role="user", content=content)
    elif isinstance(msg, ToolMessage):
        result = json.dumps({"tool_call_id": msg.tool_call_id, "content": msg.content}, ensure_ascii=False)
        return StreamChoiceDelta(content=result)
    else:
        content, _ = langgraph_content_to_openai(msg.content) if msg.content else (None, None)
        return StreamChoiceDelta(content=content)
