import json
from langchain_core.messages import AnyMessage


LLM_SAFE_CONTENT_TYPES = {"text", "image", "audio", "file", "text-plain", "video"}


def sanitize_messages_for_llm(messages: list[AnyMessage]) -> list[AnyMessage]:
    result = []
    for msg in messages:
        if isinstance(msg.content, str):
            result.append(msg)
            continue
        if not isinstance(msg.content, list):
            raise ValueError(f"Unexpected message content type: {type(msg.content).__name__}, value: {msg.content}")
        sanitized = []
        for part in msg.content:
            if isinstance(part, str):
                sanitized.append(part)
            elif isinstance(part, dict) and part.get("type") in LLM_SAFE_CONTENT_TYPES:
                sanitized.append(part)
            elif isinstance(part, dict):
                value = part.get("value", part)
                sanitized.append({
                    "type": "text",
                    "text": json.dumps(value, ensure_ascii=False, default=str),
                })
            else:
                raise ValueError(f"Unexpected content part type: {type(part).__name__}, value: {part}")
        if not sanitized:
            result.append(msg.__class__(id=msg.id, content=""))
        else:
            result.append(msg.__class__(id=msg.id, content=sanitized))
    return result
