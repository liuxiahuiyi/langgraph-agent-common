import re
from typing import Any

from google.protobuf.message import Message as ProtoMessage
from google.protobuf.json_format import MessageToDict
from pydantic_core import to_jsonable_python

_DEFAULT_OBJECT_REPR = re.compile(r"^<.+ object at 0x[0-9a-fA-F]+>$")


def sanitize_to_jsonable_python(value: Any) -> Any:
    try:
        return to_jsonable_python(
            value,
            bytes_mode="base64",
            fallback=_fallback,
        )
    except ValueError as e:
        if "circular reference" in str(e).lower():
            return f"<unserializable:circular-reference:{type(value).__name__}>"
        raise


def _fallback(obj: Any) -> Any:
    if isinstance(obj, ProtoMessage):
        return MessageToDict(obj)
    text = str(obj)
    if _DEFAULT_OBJECT_REPR.match(text):
        return f"<unserializable:{type(obj).__name__}>"
    return text
