"""Edge-case tests for ``sanitize_to_jsonable_python``."""

from __future__ import annotations

import base64
import datetime
import decimal
import uuid
from dataclasses import dataclass

import pytest
from google.protobuf.struct_pb2 import Value
from google.protobuf.json_format import ParseDict
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from langgraph_aux.preprocessing.sanitize_to_jsonable_python import (
    _fallback,
    sanitize_to_jsonable_python,
)


class Plain:
    """An object whose ``repr`` matches the default ``<... object at 0x...>`` form."""


class WithCustomRepr:
    def __repr__(self) -> str:  # pragma: no cover - exercised through _fallback
        return "custom-repr"


class TestPrimitives:
    @pytest.mark.parametrize(
        "value",
        [None, True, False, 0, -1, 3.5, "", "text", [], {}, [1, 2], {"a": 1}],
    )
    def test_json_native_values_pass_through(self, value):
        assert sanitize_to_jsonable_python(value) == value

    def test_bytes_are_base64_encoded(self):
        result = sanitize_to_jsonable_python(b"abc")
        assert result == "YWJj"

    def test_empty_bytes(self):
        assert sanitize_to_jsonable_python(b"") == ""

    def test_non_utf8_bytes_round_trip(self):
        # pydantic_core encodes bytes with URL-safe base64 (RFC 4648 section 5),
        # so the alphabet uses "-_" instead of "+/".
        raw = b"\xff\xfe\x00\x01"
        result = sanitize_to_jsonable_python(raw)
        assert result == base64.urlsafe_b64encode(raw).decode("ascii")
        assert base64.urlsafe_b64decode(result) == raw
        assert result != base64.b64encode(raw).decode("ascii")  # standard base64 differs

    def test_url_safe_base64_differs_from_standard_for_non_ascii(self):
        raw = b"\xff\xfe\x00\x01"
        assert sanitize_to_jsonable_python(raw) == "__4AAQ=="
        assert base64.b64encode(raw).decode("ascii") == "//4AAQ=="

    def test_set_becomes_list(self):
        assert sorted(sanitize_to_jsonable_python({2, 1})) == [1, 2]

    def test_tuple_becomes_list(self):
        assert sanitize_to_jsonable_python((1, 2)) == [1, 2]

    def test_frozenset_becomes_list(self):
        assert sorted(sanitize_to_jsonable_python(frozenset({"b", "a"}))) == ["a", "b"]

    def test_decimal_becomes_string(self):
        assert sanitize_to_jsonable_python(decimal.Decimal("1.5")) == "1.5"

    def test_datetime_becomes_isoformat(self):
        dt = datetime.datetime(2024, 1, 2, 3, 4, 5)
        assert sanitize_to_jsonable_python(dt) == dt.isoformat()

    def test_date_becomes_isoformat(self):
        d = datetime.date(2024, 1, 2)
        assert sanitize_to_jsonable_python(d) == d.isoformat()

    def test_uuid_becomes_string(self):
        u = uuid.UUID(int=0)
        assert sanitize_to_jsonable_python(u) == str(u)

    def test_nested_structures_are_converted_recursively(self):
        value = {"a": [1, b"x", (2, 3)], "b": {"c": {1}}}
        result = sanitize_to_jsonable_python(value)
        assert result["a"] == [1, "eA==", [2, 3]]
        assert result["b"]["c"] == [1]


class TestObjects:
    def test_default_repr_object_becomes_placeholder(self):
        result = sanitize_to_jsonable_python(Plain())
        assert result.startswith("<unserializable:")
        assert result.endswith(":Plain>")

    def test_custom_repr_object_becomes_its_repr(self):
        assert sanitize_to_jsonable_python(WithCustomRepr()) == "custom-repr"

    def test_pydantic_model_is_dumped(self):
        class M(BaseModel):
            a: int

        assert sanitize_to_jsonable_python(M(a=1)) == {"a": 1}

    def test_pydantic_model_bytes_are_utf8_decoded_not_base64(self):
        # Inside a pydantic model, bytes go through model_dump(mode="json"),
        # which decodes them as UTF-8 rather than base64-encoding them.
        class M(BaseModel):
            a: int
            b: bytes

        assert sanitize_to_jsonable_python(M(a=1, b=b"x")) == {"a": 1, "b": "x"}

    def test_pydantic_model_with_non_utf8_bytes_raises(self):
        # Known limitation: non-UTF-8 bytes inside a pydantic model are not
        # sanitised, they raise. Callers that accept arbitrary model metadata
        # (e.g. the trace callback handler) will fail on such input.
        class M(BaseModel):
            b: bytes

        with pytest.raises(UnicodeDecodeError):
            sanitize_to_jsonable_python(M(b=b"\xff\xfe"))

    def test_dataclass_is_converted(self):
        @dataclass
        class D:
            a: int
            b: str

        assert sanitize_to_jsonable_python(D(1, "s")) == {"a": 1, "b": "s"}

    def test_langchain_message_becomes_dict(self):
        result = sanitize_to_jsonable_python(HumanMessage(content="hi", id="m1"))
        assert isinstance(result, dict)
        assert result["content"] == "hi"

    def test_protobuf_message_becomes_dict(self):
        value = Value()
        ParseDict({"a": [1, None, "x"]}, value)
        assert sanitize_to_jsonable_python(value) == {"a": [1, None, "x"]}

    def test_fallback_handles_protobuf_directly(self):
        value = Value()
        ParseDict({"k": 1}, value)
        assert _fallback(value) == {"k": 1.0}

    def test_fallback_uses_repr_when_not_default_object_repr(self):
        assert _fallback(WithCustomRepr()) == "custom-repr"

    def test_fallback_detects_default_object_repr(self):
        assert _fallback(Plain()).startswith("<unserializable:")


class TestCircularReferences:
    def test_self_referencing_dict_becomes_placeholder(self):
        d: dict = {}
        d["self"] = d
        assert sanitize_to_jsonable_python(d) == "<unserializable:circular-reference:dict>"

    def test_self_referencing_list_becomes_placeholder(self):
        lst: list = []
        lst.append(lst)
        result = sanitize_to_jsonable_python(lst)
        assert result == "<unserializable:circular-reference:list>"

    def test_indirect_cycle_becomes_placeholder(self):
        a: dict = {}
        b: dict = {"a": a}
        a["b"] = b
        result = sanitize_to_jsonable_python(a)
        assert isinstance(result, str)
        assert result.startswith("<unserializable:circular-reference:")

    def test_non_circular_shared_reference_is_fine(self):
        shared = {"x": 1}
        result = sanitize_to_jsonable_python({"a": shared, "b": shared})
        assert result == {"a": {"x": 1}, "b": {"x": 1}}


class TestIdempotenceAndJsonSafety:
    def test_result_is_json_serialisable_for_mixed_input(self):
        import json

        value = {
            "bytes": b"z",
            "dt": datetime.datetime(2024, 1, 1),
            "obj": Plain(),
            "set": {1},
            "msg": AIMessage(content="a", id="1"),
        }
        json.dumps(sanitize_to_jsonable_python(value))

    def test_sanitize_is_idempotent(self):
        once = sanitize_to_jsonable_python({"a": b"x", "b": Plain()})
        assert sanitize_to_jsonable_python(once) == once
