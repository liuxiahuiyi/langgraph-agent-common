"""Edge-case tests for ``sanitize_messages_for_llm``."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langgraph_aux.preprocessing.sanitize_messages import (
    LLM_SAFE_CONTENT_TYPES,
    sanitize_messages_for_llm,
)


def _unsafe_message(content, cls=HumanMessage, mid="id-1"):
    """Build a message whose content bypasses pydantic validation.

    ``HumanMessage(content=5)`` raises ``ValidationError`` at construction time, so the
    non-list / non-str branches of ``sanitize_messages_for_llm`` are only reachable when
    validation is bypassed (e.g. ``model_construct`` or attribute assignment).
    """
    msg = cls(content="placeholder", id=mid)
    object.__setattr__(msg, "content", content)
    return msg


class TestStringContent:
    def test_string_content_is_returned_unchanged(self):
        msg = HumanMessage(content="hello", id="1")
        result = sanitize_messages_for_llm([msg])
        assert len(result) == 1
        assert result[0].content == "hello"
        assert result[0].id == "1"

    def test_string_content_message_is_the_same_object(self):
        msg = HumanMessage(content="hello", id="1")
        assert sanitize_messages_for_llm([msg])[0] is msg

    def test_empty_string_content(self):
        assert sanitize_messages_for_llm([HumanMessage(content="")])[0].content == ""

    def test_empty_message_list(self):
        assert sanitize_messages_for_llm([]) == []


class TestSafeContentParts:
    @pytest.mark.parametrize("part_type", sorted(LLM_SAFE_CONTENT_TYPES))
    def test_safe_part_types_are_kept_verbatim(self, part_type):
        part = {"type": part_type, "payload": "x"}
        result = sanitize_messages_for_llm([HumanMessage(content=[part], id="1")])
        assert result[0].content == [part]

    def test_plain_string_parts_are_kept(self):
        result = sanitize_messages_for_llm([HumanMessage(content=["a", "b"], id="1")])
        assert result[0].content == ["a", "b"]

    def test_mixed_safe_parts_preserve_order(self):
        parts = ["first", {"type": "text", "text": "t"}, {"type": "image", "url": "u"}]
        result = sanitize_messages_for_llm([HumanMessage(content=parts, id="1")])
        assert result[0].content == parts

    def test_input_message_is_not_mutated(self):
        original = [{"type": "non_standard", "value": {"a": 1}}]
        msg = HumanMessage(content=list(original), id="1")
        sanitize_messages_for_llm([msg])
        assert msg.content == original


class TestNonStandardParts:
    def test_non_standard_value_is_json_encoded_into_text(self):
        part = {"type": "non_standard", "value": {"a": "中文", "b": [1, None]}}
        result = sanitize_messages_for_llm([HumanMessage(content=[part], id="1")])
        assert result[0].content == [
            {"type": "text", "text": json.dumps(part["value"], ensure_ascii=False)}
        ]

    def test_non_standard_without_value_key_encodes_whole_part(self):
        part = {"type": "weird", "x": 1}
        result = sanitize_messages_for_llm([HumanMessage(content=[part], id="1")])
        assert result[0].content[0]["type"] == "text"
        assert json.loads(result[0].content[0]["text"]) == part

    def test_json_encoding_keeps_non_ascii_readable(self):
        part = {"type": "non_standard", "value": {"k": "值"}}
        result = sanitize_messages_for_llm([HumanMessage(content=[part], id="1")])
        assert "值" in result[0].content[0]["text"]

    def test_json_encoding_falls_back_to_str_for_unserialisable(self):
        class Opaque:
            def __str__(self):
                return "opaque-value"

        part = {"type": "non_standard", "value": {"o": Opaque()}}
        result = sanitize_messages_for_llm([HumanMessage(content=[part], id="1")])
        assert "opaque-value" in result[0].content[0]["text"]

    def test_multiple_messages_are_all_sanitised(self):
        msgs = [
            HumanMessage(content=[{"type": "non_standard", "value": 1}], id="a"),
            AIMessage(content=[{"type": "non_standard", "value": 2}], id="b"),
        ]
        result = sanitize_messages_for_llm(msgs)
        assert [m.content[0]["text"] for m in result] == ["1", "2"]


class TestMessageClassPreserved:
    @pytest.mark.parametrize("cls", [HumanMessage, AIMessage, SystemMessage])
    def test_message_class_is_preserved(self, cls):
        msg = cls(content=[{"type": "non_standard", "value": 1}], id="x")
        result = sanitize_messages_for_llm([msg])
        assert type(result[0]) is cls
        assert result[0].id == "x"

    def test_tool_message_with_string_content_kept(self):
        msg = ToolMessage(content="result", tool_call_id="tc1", id="t1")
        result = sanitize_messages_for_llm([msg])
        assert result[0].content == "result"


class TestEmptyAndInvalidContent:
    def test_empty_list_content_becomes_empty_string(self):
        msg = HumanMessage(content=[], id="1")
        result = sanitize_messages_for_llm([msg])
        assert result[0].content == ""
        assert type(result[0]) is HumanMessage
        assert result[0].id == "1"

    def test_non_str_non_list_content_raises_value_error(self):
        msg = _unsafe_message(5)
        with pytest.raises(ValueError, match="Unexpected message content type: int"):
            sanitize_messages_for_llm([msg])

    def test_none_content_raises_value_error(self):
        msg = _unsafe_message(None)
        with pytest.raises(ValueError, match="Unexpected message content type: NoneType"):
            sanitize_messages_for_llm([msg])

    def test_dict_content_raises_value_error(self):
        msg = _unsafe_message({"type": "text"})
        with pytest.raises(ValueError, match="Unexpected message content type: dict"):
            sanitize_messages_for_llm([msg])

    def test_unsupported_part_type_raises_value_error(self):
        msg = _unsafe_message([5])
        with pytest.raises(ValueError, match="Unexpected content part type: int"):
            sanitize_messages_for_llm([msg])

    def test_none_part_raises_value_error(self):
        msg = _unsafe_message([None])
        with pytest.raises(ValueError, match="Unexpected content part type: NoneType"):
            sanitize_messages_for_llm([msg])

    def test_error_message_includes_offending_value(self):
        msg = _unsafe_message(["ok", 3.5])
        with pytest.raises(ValueError, match=r"3\.5"):
            sanitize_messages_for_llm([msg])

    def test_error_on_second_message_aborts_whole_call(self):
        good = HumanMessage(content="fine", id="1")
        bad = _unsafe_message(5, mid="2")
        with pytest.raises(ValueError):
            sanitize_messages_for_llm([good, bad])
