"""Edge-case tests for ``langgraph_openai_api.adaptor.conversion``."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Interrupt

from langgraph_openai_api.adaptor.conversion import (
    _guess_mime_type,
    interrupts_to_openai_content,
    langgraph_content_to_openai,
    langgraph_message_to_openai_delta,
    openai_content_to_langgraph,
    parse_interrupt_resume,
)
from langgraph_openai_api.models.openai_types import ChatMessageContent


def part(**kw) -> ChatMessageContent:
    return ChatMessageContent(**kw)


# --------------------------------------------------------------------------
# openai_content_to_langgraph
# --------------------------------------------------------------------------


class TestOpenAIContentToLanggraph:
    def test_string_passthrough(self):
        assert openai_content_to_langgraph("hello") == "hello"

    def test_empty_string(self):
        assert openai_content_to_langgraph("") == ""

    def test_list_with_single_text_part_is_flattened(self):
        assert openai_content_to_langgraph([part(type="text", text="hi")]) == "hi"

    def test_list_with_multiple_text_parts(self):
        result = openai_content_to_langgraph([part(type="text", text="a"), part(type="text", text="b")])
        assert result == [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]

    def test_empty_text_part_is_dropped(self):
        assert openai_content_to_langgraph([part(type="text", text="")]) == ""
        assert openai_content_to_langgraph([part(type="text")]) == ""

    def test_empty_list(self):
        assert openai_content_to_langgraph([]) == ""

    def test_image_url_http(self):
        p = part(type="image_url", image_url={"url": "https://x/y.png"})
        assert openai_content_to_langgraph([p]) == [{"type": "image", "url": "https://x/y.png"}]

    def test_image_url_data_uri(self):
        p = part(type="image_url", image_url={"url": "data:image/png;base64,AAAA"})
        assert openai_content_to_langgraph([p]) == [
            {"type": "image", "base64": "AAAA", "mime_type": "image/png"}
        ]

    def test_image_url_as_plain_string(self):
        p = part(type="image_url", image_url="https://x/y.png")
        assert openai_content_to_langgraph([p]) == [{"type": "image", "url": "https://x/y.png"}]

    def test_image_url_missing_is_dropped(self):
        assert openai_content_to_langgraph([part(type="image_url")]) == ""

    def test_input_audio_dict(self):
        p = part(type="input_audio", input_audio={"data": "ZZZ", "format": "mp3"})
        assert openai_content_to_langgraph([p]) == [
            {"type": "audio", "base64": "ZZZ", "mime_type": "audio/mp3"}
        ]

    def test_input_audio_default_format_is_wav(self):
        p = part(type="input_audio", input_audio={"data": "ZZZ"})
        assert openai_content_to_langgraph([p]) == [
            {"type": "audio", "base64": "ZZZ", "mime_type": "audio/wav"}
        ]

    def test_input_audio_as_plain_string(self):
        p = part(type="input_audio", input_audio="ZZZ")
        assert openai_content_to_langgraph([p]) == [
            {"type": "audio", "base64": "ZZZ", "mime_type": "audio/wav"}
        ]

    def test_input_audio_missing_is_dropped(self):
        assert openai_content_to_langgraph([part(type="input_audio")]) == ""

    def test_file_part_with_known_extension(self):
        p = part(type="file", file={"file_data": "BBB", "filename": "doc.pdf"})
        assert openai_content_to_langgraph([p]) == [
            {
                "type": "file",
                "base64": "BBB",
                "mime_type": "application/pdf",
                "extras": {"filename": "doc.pdf"},
            }
        ]

    def test_file_part_with_unknown_extension_has_no_mime_type(self):
        p = part(type="file", file={"file_data": "BBB", "filename": "weird.xyz"})
        result = openai_content_to_langgraph([p])[0]
        assert "mime_type" not in result
        assert result["extras"] == {"filename": "weird.xyz"}

    def test_file_part_without_filename(self):
        p = part(type="file", file={"file_data": "BBB"})
        assert openai_content_to_langgraph([p]) == [{"type": "file", "base64": "BBB"}]

    def test_file_part_without_file_data_is_dropped(self):
        assert openai_content_to_langgraph([part(type="file", file={"filename": "a.txt"})]) == ""

    def test_file_part_with_non_dict_file_is_dropped(self):
        assert openai_content_to_langgraph([part(type="file", file="BBB")]) == ""

    def test_file_part_missing_is_dropped(self):
        assert openai_content_to_langgraph([part(type="file")]) == ""

    def test_unsupported_part_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported content part type: 'audio_url'"):
            openai_content_to_langgraph([part(type="audio_url")])

    def test_mixed_parts_preserve_order_and_drop_empties(self):
        parts = [
            part(type="text", text=""),
            part(type="text", text="keep"),
            part(type="image_url", image_url={"url": "https://x/y.png"}),
            part(type="input_audio"),
        ]
        result = openai_content_to_langgraph(parts)
        assert [p.get("text") or p.get("type") for p in result] == ["keep", "image"]


class TestGuessMimeType:
    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("a.pdf", "application/pdf"),
            ("a.txt", "text/plain"),
            ("a.csv", "text/csv"),
            ("a.json", "application/json"),
            ("a.png", "image/png"),
            ("a.jpg", "image/jpeg"),
            ("a.jpeg", "image/jpeg"),
            ("a.gif", "image/gif"),
            ("a.mp3", "audio/mp3"),
            ("a.wav", "audio/wav"),
            ("a.mp4", "video/mp4"),
            ("A.PDF", "application/pdf"),
            ("a.unknown", None),
            ("noext", None),
            ("", None),
        ],
    )
    def test_mapping(self, filename, expected):
        assert _guess_mime_type(filename) == expected


# --------------------------------------------------------------------------
# langgraph_content_to_openai
# --------------------------------------------------------------------------


class TestLanggraphContentToOpenAI:
    def test_string_content(self):
        assert langgraph_content_to_openai("hi") == ("hi", None)

    def test_empty_string(self):
        assert langgraph_content_to_openai("") == ("", None)

    def test_list_of_strings_concatenates(self):
        assert langgraph_content_to_openai(["a", "b"]) == ("ab", None)

    def test_text_and_reasoning_blocks(self):
        assert langgraph_content_to_openai(
            [{"type": "text", "text": "t"}, {"type": "reasoning", "reasoning": "r"}]
        ) == ("tr", None)

    def test_text_block_with_empty_text_falls_back_to_reasoning_key(self):
        assert langgraph_content_to_openai([{"type": "text", "reasoning": "rr"}]) == ("rr", None)

    def test_unknown_block_is_json_encoded(self):
        result, audio = langgraph_content_to_openai([{"type": "custom", "k": 1}])
        assert json.loads(result) == {"type": "custom", "k": 1}
        assert audio is None

    def test_non_dict_non_str_part_is_stringified(self):
        assert langgraph_content_to_openai([5]) == ("5", None)

    def test_empty_list_gives_none(self):
        assert langgraph_content_to_openai([]) == (None, None)

    def test_empty_text_blocks_give_none(self):
        assert langgraph_content_to_openai([{"type": "text", "text": ""}]) == (None, None)

    def test_audio_block_produces_chat_completion_audio(self):
        result, audio = langgraph_content_to_openai(
            [{"type": "text", "text": "hi"}, {"type": "audio", "base64": "AAA", "mime_type": "audio/mp3"}]
        )
        assert result == "hi"
        assert audio is not None
        assert audio.data == "AAA"
        assert audio.transcript == "hi"
        assert audio.id.startswith("audio_")
        assert audio.expires_at > 0

    def test_audio_without_preceding_text_has_empty_transcript(self):
        result, audio = langgraph_content_to_openai([{"type": "audio", "base64": "AAA"}])
        assert result is None
        assert audio.transcript == ""

    def test_non_ascii_is_preserved(self):
        assert langgraph_content_to_openai([{"type": "text", "text": "中文"}]) == ("中文", None)


# --------------------------------------------------------------------------
# interrupts <-> openai content
# --------------------------------------------------------------------------


class TestInterruptsToOpenAIContent:
    def test_serialises_id_and_value(self):
        interrupts = [Interrupt(value={"a": 1}, id="i1"), Interrupt(value="v2", id="i2")]
        result = interrupts_to_openai_content(interrupts)
        assert json.loads(result) == [
            {"hitl_id": "i1", "content": {"a": 1}},
            {"hitl_id": "i2", "content": "v2"},
        ]

    def test_empty_list(self):
        assert interrupts_to_openai_content([]) == "[]"

    def test_non_ascii_is_not_escaped(self):
        result = interrupts_to_openai_content([Interrupt(value={"t": "值"}, id="i")])
        assert "值" in result


class TestParseInterruptResume:
    def _valid(self, hid="i1"):
        return {"hitl_id": hid, "decisions": [{"type": "approve"}]}

    def test_json_string_with_single_item(self):
        assert parse_interrupt_resume(json.dumps([self._valid()])) == [self._valid()]

    def test_json_string_with_multiple_items(self):
        items = [self._valid("a"), self._valid("b")]
        assert parse_interrupt_resume(json.dumps(items)) == items

    def test_list_content_with_text_parts_is_joined(self):
        content = [{"type": "text", "text": json.dumps([self._valid()])}]
        assert parse_interrupt_resume(content) == [self._valid()]

    def test_list_content_with_multiple_text_parts_is_concatenated(self):
        raw = json.dumps([self._valid()])
        content = [{"type": "text", "text": raw[:5]}, {"type": "text", "text": raw[5:]}]
        assert parse_interrupt_resume(content) == [self._valid()]

    def test_list_content_with_non_text_parts_ignored(self):
        content = [{"type": "image", "url": "x"}]
        assert parse_interrupt_resume(content) is None

    @pytest.mark.parametrize("content", ["", "not json", "{}", "[]", '"a string"', "null", "123"])
    def test_invalid_json_shapes_give_none(self, content):
        assert parse_interrupt_resume(content) is None

    def test_empty_list_content_gives_none(self):
        assert parse_interrupt_resume([]) is None

    def test_non_json_input_gives_none(self):
        assert parse_interrupt_resume(None) is None

    def test_items_failing_hitl_validation_are_dropped(self):
        bad = {"hitl_id": "i", "decisions": [{"type": "nope"}]}
        assert parse_interrupt_resume(json.dumps([bad])) is None

    def test_mix_of_valid_and_invalid_keeps_only_valid(self):
        bad = {"hitl_id": "i", "decisions": [{"type": "nope"}]}
        result = parse_interrupt_resume(json.dumps([self._valid(), bad]))
        assert result == [self._valid()]

    def test_empty_decisions_list_is_accepted_by_the_schema(self):
        # HITLResponseModel only requires a list of decisions, so [] is valid and kept.
        item = {"hitl_id": "i", "decisions": []}
        assert parse_interrupt_resume(json.dumps([item])) == [item]

    def test_list_of_non_dicts_gives_none(self):
        assert parse_interrupt_resume(json.dumps([1, 2, 3])) is None


# --------------------------------------------------------------------------
# langgraph_message_to_openai_delta
# --------------------------------------------------------------------------


class TestLanggraphMessageToOpenAIDelta:
    def test_ai_message_text(self):
        d = langgraph_message_to_openai_delta(AIMessage(content="hello", id="1"))
        assert d.content == "hello"
        assert d.tool_calls is None
        assert d.audio is None

    def test_ai_message_empty_content(self):
        d = langgraph_message_to_openai_delta(AIMessage(content="", id="1"))
        assert d.content is None

    def test_ai_message_tool_calls(self):
        msg = AIMessage(content="", id="1", tool_calls=[{"name": "t", "args": {"a": 1}, "id": "c1"}])
        d = langgraph_message_to_openai_delta(msg)
        assert len(d.tool_calls) == 1
        tc = d.tool_calls[0]
        assert (tc.index, tc.id, tc.type) == (0, "c1", "function")
        assert tc.function.name == "t"
        assert json.loads(tc.function.arguments) == {"a": 1}

    def test_ai_message_tool_call_args_are_json_encoded(self):
        # AIMessage validates that tool_calls[].args is a dict, so the non-dict branch
        # of langgraph_message_to_openai_delta is only reachable via a hand-built object.
        msg = AIMessage(content="", id="1", tool_calls=[{"name": "t", "args": {"a": 1, "b": "中"}, "id": "c"}])
        d = langgraph_message_to_openai_delta(msg)
        assert json.loads(d.tool_calls[0].function.arguments) == {"a": 1, "b": "中"}
        assert "中" in d.tool_calls[0].function.arguments  # ensure_ascii=False

    def test_ai_message_tool_call_missing_id_uses_empty_string(self):
        msg = AIMessage(content="", id="1", tool_calls=[{"name": "t", "args": {}, "id": None}])
        d = langgraph_message_to_openai_delta(msg)
        assert d.tool_calls[0].id == ""

    def test_ai_message_multiple_tool_calls_are_indexed(self):
        msg = AIMessage(
            content="", id="1",
            tool_calls=[{"name": "a", "args": {}, "id": "1"}, {"name": "b", "args": {}, "id": "2"}],
        )
        d = langgraph_message_to_openai_delta(msg)
        assert [tc.index for tc in d.tool_calls] == [0, 1]

    def test_human_message_gets_role_user(self):
        d = langgraph_message_to_openai_delta(HumanMessage(content="q", id="1"))
        assert d.role == "user"
        assert d.content == "q"

    def test_tool_message_is_json_encoded(self):
        d = langgraph_message_to_openai_delta(ToolMessage(content="res", tool_call_id="tc1", id="t"))
        assert json.loads(d.content) == {"tool_call_id": "tc1", "content": "res"}

    def test_system_message_is_generic_branch(self):
        d = langgraph_message_to_openai_delta(SystemMessage(content="sys", id="1"))
        assert d.content == "sys"

    def test_ai_message_with_audio(self):
        msg = AIMessage(content=[{"type": "audio", "base64": "AAA"}], id="1")
        d = langgraph_message_to_openai_delta(msg)
        assert d.audio is not None
        assert d.audio.data == "AAA"
