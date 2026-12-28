"""Edge-case tests for ``langgraph_a2a_api.adaptor.conversion``."""

from __future__ import annotations

import base64
import uuid

import pytest
from a2a.types import Message, Part, Role
from google.protobuf.json_format import ParseDict
from google.protobuf.struct_pb2 import Value
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langgraph_a2a_api.adaptor.conversion import (
    _truncate_tool_result,
    a2a_message_to_langgraph,
    a2a_part_to_langgraph,
    any_content_to_langgraph,
    langgraph_content_to_a2a,
    langgraph_message_to_a2a,
    langgraph_part_to_a2a,
)


def data_part(payload) -> Part:
    value = Value()
    ParseDict(payload, value)
    part = Part()
    part.data.CopyFrom(value)
    return part


# --------------------------------------------------------------------------
# a2a_part_to_langgraph
# --------------------------------------------------------------------------


class TestA2APartToLanggraph:
    def test_text_part(self):
        assert a2a_part_to_langgraph(Part(text="hello")) == {"type": "text", "text": "hello"}

    def test_empty_text_part(self):
        assert a2a_part_to_langgraph(Part(text="")) == {"type": "text", "text": ""}

    def test_data_part_with_known_block_type_is_passed_through(self):
        part = data_part({"type": "text", "text": "x"})
        assert a2a_part_to_langgraph(part) == {"type": "text", "text": "x"}

    def test_data_part_with_unknown_type_becomes_non_standard(self):
        result = a2a_part_to_langgraph(data_part({"k": 1}))
        assert result == {"type": "non_standard", "value": {"k": 1.0}}

    def test_data_part_with_non_text_known_block_type(self):
        part = data_part({"type": "image", "url": "http://x/y.png"})
        assert a2a_part_to_langgraph(part) == {"type": "image", "url": "http://x/y.png"}

    def test_data_part_nested_structures(self):
        result = a2a_part_to_langgraph(data_part({"a": {"b": [1, 2]}, "c": None}))
        assert result["type"] == "non_standard"
        assert result["value"] == {"a": {"b": [1.0, 2.0]}, "c": None}

    def test_raw_part_becomes_base64_file_block(self):
        result = a2a_part_to_langgraph(Part(raw=b"hi", media_type="text/plain", filename="a.txt"))
        assert result == {
            "type": "file",
            "base64": base64.b64encode(b"hi").decode("ascii"),
            "mime_type": "text/plain",
            "extras": {"filename": "a.txt"},
        }

    def test_raw_part_without_optional_fields(self):
        assert a2a_part_to_langgraph(Part(raw=b"x")) == {
            "type": "file",
            "base64": base64.b64encode(b"x").decode("ascii"),
        }

    def test_raw_part_empty_bytes(self):
        assert a2a_part_to_langgraph(Part(raw=b"")) == {"type": "file", "base64": ""}

    def test_raw_part_binary_content_round_trips(self):
        blob = bytes(range(256))
        result = a2a_part_to_langgraph(Part(raw=blob))
        assert base64.b64decode(result["base64"]) == blob

    def test_url_part(self):
        result = a2a_part_to_langgraph(Part(url="https://example.com/f", media_type="image/png", filename="p.png"))
        assert result == {
            "type": "file",
            "url": "https://example.com/f",
            "mime_type": "image/png",
            "extras": {"filename": "p.png"},
        }

    def test_url_part_without_optional_fields(self):
        assert a2a_part_to_langgraph(Part(url="http://x/y")) == {"type": "file", "url": "http://x/y"}

    def test_empty_part_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown a2a part type"):
            a2a_part_to_langgraph(Part())


# --------------------------------------------------------------------------
# langgraph_part_to_a2a
# --------------------------------------------------------------------------


class TestLanggraphPartToA2A:
    def test_string_becomes_text_part(self):
        assert langgraph_part_to_a2a("hello").text == "hello"

    def test_empty_string(self):
        assert langgraph_part_to_a2a("").text == ""

    def test_text_block(self):
        assert langgraph_part_to_a2a({"type": "text", "text": "t"}).text == "t"

    def test_text_block_missing_text_key_gives_empty_string(self):
        assert langgraph_part_to_a2a({"type": "text"}).text == ""

    def test_reasoning_block(self):
        assert langgraph_part_to_a2a({"type": "reasoning", "reasoning": "why"}).text == "why"

    @pytest.mark.parametrize("part_type", ["image", "audio", "video", "file"])
    def test_file_like_block_with_base64(self, part_type):
        part = langgraph_part_to_a2a({"type": part_type, "base64": base64.b64encode(b"z").decode()})
        assert part.raw == b"z"

    def test_file_block_with_url(self):
        part = langgraph_part_to_a2a({"type": "file", "url": "http://x/y", "mime_type": "text/csv"})
        assert part.url == "http://x/y"
        assert part.media_type == "text/csv"

    def test_file_block_with_extras_filename(self):
        part = langgraph_part_to_a2a({"type": "file", "url": "http://x/y", "extras": {"filename": "n.csv"}})
        assert part.filename == "n.csv"

    def test_file_block_without_base64_or_url_raises(self):
        with pytest.raises(ValueError, match="Unknown langgraph file part type"):
            langgraph_part_to_a2a({"type": "image"})

    def test_non_standard_block_becomes_data_part(self):
        part = langgraph_part_to_a2a({"type": "non_standard", "value": {"a": [1, None]}})
        assert part.WhichOneof("content") == "data"
        from google.protobuf.json_format import MessageToDict

        assert MessageToDict(part.data) == {"a": [1.0, None]}

    def test_unknown_known_block_type_becomes_data_part(self):
        # "text-plain" is in KNOWN_BLOCK_TYPES but has no dedicated branch
        part = langgraph_part_to_a2a({"type": "text-plain", "text": "x"})
        assert part.WhichOneof("content") == "data"

    def test_dict_without_type_is_treated_as_non_standard(self):
        with pytest.raises(ValueError, match="Unknown langgraph part"):
            langgraph_part_to_a2a({"no_type": 1})

    @pytest.mark.parametrize("value", [5, 3.5, None, ["a"], object()])
    def test_non_str_non_dict_raises(self, value):
        with pytest.raises(ValueError, match="Unknown langgraph part"):
            langgraph_part_to_a2a(value)


# --------------------------------------------------------------------------
# a2a_message_to_langgraph
# --------------------------------------------------------------------------


class TestA2AMessageToLanggraph:
    def _msg(self, **kw):
        return Message(**kw)

    def test_single_text_part_becomes_string_content(self):
        m = a2a_message_to_langgraph(self._msg(role=Role.ROLE_USER, message_id="m1", parts=[Part(text="hi")]))
        assert isinstance(m, HumanMessage)
        assert m.content == "hi"
        assert m.id == "m1"

    def test_multiple_parts_become_list_content(self):
        m = a2a_message_to_langgraph(
            self._msg(role=Role.ROLE_USER, message_id="m1", parts=[Part(text="a"), Part(text="b")])
        )
        assert m.content == [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]

    def test_no_parts_gives_empty_string_content(self):
        m = a2a_message_to_langgraph(self._msg(role=Role.ROLE_USER, message_id="m1"))
        assert m.content == ""

    def test_role_user_gives_human_message(self):
        m = a2a_message_to_langgraph(self._msg(role=Role.ROLE_USER, message_id="m"))
        assert isinstance(m, HumanMessage)

    def test_role_agent_gives_ai_message(self):
        m = a2a_message_to_langgraph(self._msg(role=Role.ROLE_AGENT, message_id="m", parts=[Part(text="x")]))
        assert isinstance(m, AIMessage)

    def test_missing_message_id_generates_uuid(self):
        m = a2a_message_to_langgraph(self._msg(role=Role.ROLE_USER))
        uuid.UUID(m.id)  # raises if not a valid UUID

    def test_data_part_only_becomes_list(self):
        m = a2a_message_to_langgraph(self._msg(role=Role.ROLE_USER, message_id="m", parts=[data_part({"k": 1})]))
        assert m.content == [{"type": "non_standard", "value": {"k": 1.0}}]


# --------------------------------------------------------------------------
# langgraph_message_to_a2a
# --------------------------------------------------------------------------


class TestLanggraphMessageToA2A:
    def test_human_message(self):
        m = langgraph_message_to_a2a(HumanMessage(content="hi", id="i1"), "ctx", "task")
        assert m.role == Role.ROLE_USER
        assert m.parts[0].text == "hi"
        assert (m.message_id, m.context_id, m.task_id) == ("i1", "ctx", "task")

    def test_ai_message(self):
        m = langgraph_message_to_a2a(AIMessage(content="hello", id="i2"), "c", "t")
        assert m.role == Role.ROLE_AGENT
        assert m.parts[0].text == "hello"

    def test_ai_message_with_tool_calls(self):
        # AIMessage(content="") still yields one empty text part, so the tool call
        # lands in parts[1].
        msg = AIMessage(content="", id="i3", tool_calls=[{"name": "t", "args": {"a": 1}, "id": "c1"}])
        m = langgraph_message_to_a2a(msg, "c", "t")
        assert len(m.parts) == 2
        assert m.parts[0].text == ""
        from google.protobuf.json_format import MessageToDict

        payload = MessageToDict(m.parts[1].data)
        assert payload["type"] == "tool_call"
        assert payload["name"] == "t"
        assert payload["id"] == "c1"
        assert payload["args"] == {"a": 1.0}

    def test_ai_message_with_invalid_tool_calls(self):
        msg = AIMessage(
            content="",
            id="i4",
            invalid_tool_calls=[{"name": "bad", "args": "{", "id": "c2", "error": "parse"}],
        )
        m = langgraph_message_to_a2a(msg, "c", "t")
        from google.protobuf.json_format import MessageToDict

        payload = MessageToDict(m.parts[1].data)
        assert payload["type"] == "invalid_tool_call"
        assert payload["error"] == "parse"
        assert payload["args"] == "{"

    def test_ai_message_with_content_and_tool_calls_orders_parts(self):
        msg = AIMessage(content="thinking", id="i5", tool_calls=[{"name": "t", "args": {}, "id": "c"}])
        m = langgraph_message_to_a2a(msg, "c", "t")
        assert m.parts[0].text == "thinking"
        assert m.parts[1].WhichOneof("content") == "data"

    def test_ai_message_with_both_valid_and_invalid_tool_calls(self):
        msg = AIMessage(
            content="",
            id="i6",
            tool_calls=[{"name": "ok", "args": {}, "id": "c1"}],
            invalid_tool_calls=[{"name": "bad", "args": "{", "id": "c2", "error": "e"}],
        )
        m = langgraph_message_to_a2a(msg, "c", "t")
        from google.protobuf.json_format import MessageToDict

        types = [MessageToDict(p.data).get("type") for p in m.parts if p.WhichOneof("content") == "data"]
        assert types == ["tool_call", "invalid_tool_call"]

    def test_tool_message(self):
        m = langgraph_message_to_a2a(ToolMessage(content="result", tool_call_id="tc1", id="t1"), "c", "t")
        from google.protobuf.json_format import MessageToDict

        payload = MessageToDict(m.parts[0].data)
        assert payload == {"type": "tool_result", "tool_call_id": "tc1", "result": "result"}
        assert m.role == Role.ROLE_AGENT

    def test_tool_message_long_result_is_truncated(self):
        m = langgraph_message_to_a2a(ToolMessage(content="x" * 9000, tool_call_id="tc"), "c", "t")
        from google.protobuf.json_format import MessageToDict

        result = MessageToDict(m.parts[0].data)["result"]
        assert len(result) < 9000
        assert "truncated" in result
        assert "9000 chars total" in result

    def test_system_message_falls_to_generic_branch(self):
        m = langgraph_message_to_a2a(SystemMessage(content="sys", id="s1"), "c", "t")
        assert m.role == Role.ROLE_AGENT
        assert m.parts[0].text == "sys"

    def test_message_name_becomes_metadata_author(self):
        m = langgraph_message_to_a2a(AIMessage(content="x", id="i", name="bot"), "c", "t")
        from google.protobuf.json_format import MessageToDict

        assert MessageToDict(m.metadata) == {"author": "bot"}

    def test_no_name_gives_no_metadata(self):
        m = langgraph_message_to_a2a(AIMessage(content="x", id="i"), "c", "t")
        assert dict(m.metadata) == {}

    def test_langchain_auto_id_is_passed_through(self):
        # langchain_core always assigns an id ("lc_<uuid>") when none is given,
        # so the uuid fallback is not reached here.
        m = langgraph_message_to_a2a(HumanMessage(content="x"), "c", "t")
        assert m.message_id.startswith("lc_")

    def test_empty_message_id_triggers_uuid_fallback(self):
        m = langgraph_message_to_a2a(HumanMessage(content="x", id=""), "c", "t")
        uuid.UUID(m.message_id)  # raises if not a valid UUID

    def test_empty_context_and_task_id_become_empty_strings(self):
        m = langgraph_message_to_a2a(HumanMessage(content="x", id="i"), None, None)
        assert m.context_id == ""
        assert m.task_id == ""


class TestTruncateToolResult:
    def test_short_string_unchanged(self):
        assert _truncate_tool_result("abc") == "abc"

    def test_exactly_at_limit_unchanged(self):
        assert _truncate_tool_result("x" * 8192) == "x" * 8192

    def test_over_limit_is_truncated_with_marker(self):
        out = _truncate_tool_result("x" * 9000)
        assert out.startswith("x" * 8192)
        assert "truncated, 9000 chars total" in out

    def test_custom_limit(self):
        assert _truncate_tool_result("abcdef", max_chars=3) == "abc\n...(truncated, 6 chars total)"

    def test_non_string_values_pass_through(self):
        assert _truncate_tool_result({"a": 1}) == {"a": 1}
        assert _truncate_tool_result(None) is None
        assert _truncate_tool_result([1, 2]) == [1, 2]

    def test_empty_string(self):
        assert _truncate_tool_result("") == ""


# --------------------------------------------------------------------------
# langgraph_content_to_a2a / any_content_to_langgraph
# --------------------------------------------------------------------------


class TestLanggraphContentToA2A:
    def test_string_content(self):
        parts = langgraph_content_to_a2a("hello")
        assert len(parts) == 1 and parts[0].text == "hello"

    def test_list_of_parts(self):
        parts = langgraph_content_to_a2a([{"type": "text", "text": "a"}, "b"])
        assert [p.text for p in parts] == ["a", "b"]

    def test_empty_list(self):
        assert langgraph_content_to_a2a([]) == []

    def test_empty_string_gives_single_empty_text_part(self):
        parts = langgraph_content_to_a2a("")
        assert len(parts) == 1 and parts[0].text == ""


class TestAnyContentToLanggraph:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("abc", "abc"),
            (5, "5"),
            (3.5, "3.5"),
            (True, "True"),
            (2j, "2j"),
            (b"x", "b'x'"),
        ],
    )
    def test_atomic_types_are_stringified(self, value, expected):
        assert any_content_to_langgraph(value) == expected

    def test_single_element_list_of_atomic_becomes_bare_string(self):
        assert any_content_to_langgraph([1]) == "1"

    def test_multi_element_list_of_atomic(self):
        assert any_content_to_langgraph([1, 2]) == ["1", "2"]

    def test_list_of_dicts_becomes_non_standard_parts(self):
        assert any_content_to_langgraph([{"a": 1}]) == [{"type": "non_standard", "value": {"a": 1}}]

    def test_dict_becomes_single_non_standard_part(self):
        assert any_content_to_langgraph({"a": 1}) == [{"type": "non_standard", "value": {"a": 1}}]

    def test_empty_list(self):
        assert any_content_to_langgraph([]) == []

    def test_empty_dict(self):
        assert any_content_to_langgraph({}) == [{"type": "non_standard", "value": {}}]

    def test_none_raises(self):
        with pytest.raises(ValueError, match="Unsupported type of langgraph message content"):
            any_content_to_langgraph(None)

    def test_unsupported_part_in_list_raises(self):
        with pytest.raises(ValueError, match="Unsupported type of langgraph content part"):
            any_content_to_langgraph([object()])

    def test_unsupported_object_raises(self):
        with pytest.raises(ValueError, match="Unsupported type of langgraph message content"):
            any_content_to_langgraph(object())
