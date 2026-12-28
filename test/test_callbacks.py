"""Edge-case tests for ``langgraph_aux.callbacks``."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.types import Command

from langgraph_aux.callbacks import get_local_file_handler
from langgraph_aux.callbacks.json_callback_handler import (
    JsonCallbackHandler,
    get_system_timestamp,
)


class RecordingHandler(JsonCallbackHandler):
    def __init__(self, graph_id="g", event_whitelist=None):
        super().__init__(graph_id, event_whitelist=event_whitelist)
        self.payloads: list[dict] = []

    async def _send_payload(self, payload):
        self.payloads.append(payload)


# --------------------------------------------------------------------------
# get_system_timestamp
# --------------------------------------------------------------------------


class TestSystemTimestamp:
    def test_returns_millisecond_epoch(self):
        ts = get_system_timestamp()
        assert isinstance(ts, int)
        assert ts > 10**12  # 2001-09-09 in ms
        # roughly "now"
        assert abs(ts - int(datetime.now().timestamp() * 1000)) < 5000

    def test_is_non_decreasing(self):
        assert get_system_timestamp() <= get_system_timestamp()


# --------------------------------------------------------------------------
# format_content
# --------------------------------------------------------------------------


class TestFormatContent:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (None, None),
            ({}, {}),
            (0, 0),
            ("hi", {"value": "hi"}),
            (5, {"value": 5}),
            (3.5, {"value": 3.5}),
            (True, {"value": True}),
            (b"z", {"value": "eg=="}),
        ],
    )
    def test_scalars_and_containers(self, value, expected):
        assert RecordingHandler().format_content(value) == expected

    def test_empty_list_is_none(self):
        assert RecordingHandler().format_content([]) is None

    def test_list_of_dicts_merges_keys(self):
        result = RecordingHandler().format_content([{"a": 1}, {"b": 2}])
        assert result == {"a": 1, "b": 2}

    def test_list_of_messages_is_merged(self):
        result = RecordingHandler().format_content(
            [HumanMessage(content="a", id="1"), AIMessage(content="b", id="2")]
        )
        assert [m["content"] for m in result["messages"]] == ["a", "b"]

    def test_merging_scalars_with_lists_promotes_to_list(self):
        # a scalar first, then a list under the same key
        result = RecordingHandler().format_content([{"k": 1}, {"k": [2, 3]}])
        assert result == {"k": [1, 2, 3]}

    def test_merging_lists_under_same_key_concatenates(self):
        result = RecordingHandler().format_content([{"k": [1]}, {"k": [2]}])
        assert result == {"k": [1, 2]}

    def test_none_items_in_list_are_skipped(self):
        assert RecordingHandler().format_content([None]) is None

    def test_single_message_is_wrapped(self):
        result = RecordingHandler().format_content(HumanMessage(content="x", id="1"))
        assert result == {"messages": [{"content": "x", "type": "human", "name": None, "id": "1"}]}

    def test_tuple_becomes_value_list(self):
        assert RecordingHandler().format_content((1, 2)) == {"value": [1, 2]}

    def test_set_becomes_value_list(self):
        result = RecordingHandler().format_content({1})
        assert result == {"value": [1]}

    def test_command_with_update_and_resume(self):
        cmd = Command(update={"messages": [HumanMessage(content="u", id="3")], "k": 1}, resume={"a": 1})
        result = RecordingHandler().format_content(cmd)
        assert result["k"] == 1
        assert result["resume"] == {"a": 1}
        assert [m["content"] for m in result["messages"]] == ["u"]

    def test_command_with_resume_only(self):
        assert RecordingHandler().format_content(Command(resume="r")) == {"resume": "r"}

    def test_empty_command(self):
        assert RecordingHandler().format_content(Command()) == {}

    def test_command_update_not_dict_is_ignored(self):
        cmd = Command(update="not-a-dict", resume="r")
        assert RecordingHandler().format_content(cmd) == {"resume": "r"}

    def test_state_dict_messages_are_formatted(self):
        state = {"messages": [HumanMessage(content="a", id="1")], "n": 1}
        result = RecordingHandler().format_content(state)
        assert result["n"] == 1
        assert result["messages"][0]["content"] == "a"

    def test_state_dict_non_list_messages_are_sanitised(self):
        result = RecordingHandler().format_content({"messages": "not-a-list", "n": 1})
        assert result == {"messages": "not-a-list", "n": 1}

    def test_state_dict_values_are_sanitised(self):
        result = RecordingHandler().format_content({"b": b"x", "o": object()})
        assert result["b"] == "eA=="
        assert result["o"].startswith("<unserializable:")


class TestFormatMessage:
    def test_base_message_fields(self):
        result = RecordingHandler()._format_message(AIMessage(content="a", id="1"))
        assert result["content"] == "a"
        assert result["type"] == "ai"

    def test_langchain_dict_is_converted_to_message(self):
        result = RecordingHandler()._format_message({"role": "user", "content": "d"})
        assert result["content"] == "d"
        assert result["type"] == "human"

    def test_unconvertible_dict_is_sanitised(self):
        assert RecordingHandler()._format_message({"nope": 1}) == {"nope": 1}

    def test_plain_scalar_is_sanitised(self):
        assert RecordingHandler()._format_message("plain") == "plain"

    def test_tool_message_keeps_tool_call_id(self):
        from langchain_core.messages import ToolMessage

        result = RecordingHandler()._format_message(
            ToolMessage(content="r", tool_call_id="tc1", id="t1")
        )
        assert result["tool_call_id"] == "tc1"


# --------------------------------------------------------------------------
# lifecycle callbacks
# --------------------------------------------------------------------------


class TestCallbackPayloads:
    def _run_id(self):
        return uuid.uuid4()

    async def test_chain_start_payload_envelope(self):
        h = RecordingHandler("my-graph")
        run_id, parent_id = self._run_id(), self._run_id()
        await h.on_chain_start(
            {},
            {"messages": [HumanMessage(content="q", id="1")]},
            run_id=run_id,
            parent_run_id=parent_id,
            tags=["tag1"],
            metadata={"thread_id": "ctx1", "task_id": "t1"},
        )
        p = h.payloads[0]
        assert p["graph_id"] == "my-graph"
        assert p["stage"] == "chain_start"
        assert p["run_id"] == str(run_id)
        assert p["parent_run_id"] == str(parent_id)
        assert p["tags"] == ["tag1"]
        assert p["context_id"] == "ctx1"
        assert p["task_id"] == "t1"
        assert p["error"] is None
        assert isinstance(p["trace_time"], int)
        assert [m["content"] for m in p["content"]["messages"]] == ["q"]

    async def test_chain_start_without_metadata_gives_none_ids(self):
        h = RecordingHandler()
        await h.on_chain_start({}, {"a": 1}, run_id=self._run_id())
        p = h.payloads[0]
        assert p["context_id"] is None
        assert p["task_id"] is None
        assert p["parent_run_id"] is None

    async def test_chain_start_with_none_metadata(self):
        h = RecordingHandler()
        await h.on_chain_start({}, {"a": 1}, run_id=self._run_id(), metadata=None)
        assert h.payloads[0]["context_id"] is None

    async def test_all_eleven_stages_are_emitted(self):
        h = RecordingHandler()
        rid = self._run_id()
        await h.on_chat_model_start({}, [[HumanMessage(content="q", id="1")]], run_id=rid)
        await h.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage(content="a", id="2"))]]),
            run_id=rid,
        )
        await h.on_llm_error(ValueError("bad"), run_id=rid)
        await h.on_chain_start({}, {"a": 1}, run_id=rid)
        await h.on_chain_end({"a": 1}, run_id=rid)
        await h.on_chain_error(RuntimeError("e"), run_id=rid)
        await h.on_tool_start({}, "in", run_id=rid)
        await h.on_tool_end("out", run_id=rid)
        await h.on_tool_error(KeyError("k"), run_id=rid)
        assert [p["stage"] for p in h.payloads] == [
            "chat_model_start",
            "llm_end",
            "llm_error",
            "chain_start",
            "chain_end",
            "chain_error",
            "tool_start",
            "tool_end",
            "tool_error",
        ]

    async def test_chat_model_start_with_empty_message_batches(self):
        h = RecordingHandler()
        await h.on_chat_model_start({}, [], run_id=self._run_id())
        assert h.payloads[0]["content"] is None

    async def test_llm_end_with_empty_generations(self):
        h = RecordingHandler()
        await h.on_llm_end(LLMResult(generations=[]), run_id=self._run_id())
        assert h.payloads[0]["content"] is None

    async def test_llm_end_with_empty_first_batch(self):
        h = RecordingHandler()
        await h.on_llm_end(LLMResult(generations=[[]]), run_id=self._run_id())
        assert h.payloads[0]["content"] is None

    async def test_error_stages_carry_error_string_and_no_content(self):
        h = RecordingHandler()
        rid = self._run_id()
        await h.on_llm_error(ValueError("bad value"), run_id=rid)
        await h.on_chain_error(RuntimeError("chain boom"), run_id=rid)
        await h.on_tool_error(KeyError("missing"), run_id=rid)
        assert [p["error"] for p in h.payloads] == ["bad value", "chain boom", "'missing'"]
        assert all(p["content"] is None for p in h.payloads)

    async def test_tool_start_includes_serialised_device(self):
        h = RecordingHandler()
        await h.on_tool_start(
            {"name": "my_tool", "id": ["x"]},
            "input",
            run_id=self._run_id(),
            inputs={"x": 1},
            metadata={"thread_id": "c", "task_id": "t"},
        )
        p = h.payloads[0]
        assert p["device"] == {"name": "my_tool", "id": ["x"]}
        assert p["content"] == {"x": 1}
        assert (p["context_id"], p["task_id"]) == ("c", "t")

    async def test_payload_is_json_serialisable(self):
        h = RecordingHandler()
        await h.on_chain_start({}, {"messages": [HumanMessage(content="q", id="1")], "b": b"x"}, run_id=self._run_id())
        json.dumps(h.payloads[0])


class TestEventWhitelist:
    async def test_only_whitelisted_stage_is_emitted(self):
        h = RecordingHandler(event_whitelist={"chain_start"})
        rid = uuid.uuid4()
        await h.on_chain_start({}, {"a": 1}, run_id=rid)
        await h.on_chain_end({"a": 1}, run_id=rid)
        assert [p["stage"] for p in h.payloads] == ["chain_start"]

    async def test_empty_whitelist_emits_nothing(self):
        h = RecordingHandler(event_whitelist=set())
        rid = uuid.uuid4()
        await h.on_chain_start({}, {"a": 1}, run_id=rid)
        await h.on_chain_end({"a": 1}, run_id=rid)
        await h.on_tool_error(Exception("x"), run_id=rid)
        assert h.payloads == []

    async def test_none_whitelist_emits_everything(self):
        h = RecordingHandler(event_whitelist=None)
        rid = uuid.uuid4()
        await h.on_chain_start({}, {"a": 1}, run_id=rid)
        await h.on_tool_end("o", run_id=rid)
        assert len(h.payloads) == 2

    @pytest.mark.parametrize(
        "stage,call",
        [
            ("chat_model_start", lambda h, r: h.on_chat_model_start({}, [], run_id=r)),
            ("llm_end", lambda h, r: h.on_llm_end(LLMResult(generations=[]), run_id=r)),
            ("llm_error", lambda h, r: h.on_llm_error(Exception("x"), run_id=r)),
            ("chain_start", lambda h, r: h.on_chain_start({}, {}, run_id=r)),
            ("chain_end", lambda h, r: h.on_chain_end({}, run_id=r)),
            ("chain_error", lambda h, r: h.on_chain_error(Exception("x"), run_id=r)),
            ("tool_start", lambda h, r: h.on_tool_start({}, "s", run_id=r)),
            ("tool_end", lambda h, r: h.on_tool_end("o", run_id=r)),
            ("tool_error", lambda h, r: h.on_tool_error(Exception("x"), run_id=r)),
        ],
    )
    async def test_each_stage_can_be_whitelisted_individually(self, stage, call):
        h = RecordingHandler(event_whitelist={stage})
        await call(h, uuid.uuid4())
        assert [p["stage"] for p in h.payloads] == [stage]

    async def test_whitelisted_out_stage_produces_no_payload(self):
        h = RecordingHandler(event_whitelist={"chain_end"})
        await h.on_chain_start({}, {}, run_id=uuid.uuid4())
        assert h.payloads == []


# --------------------------------------------------------------------------
# LocalFileCallbackHandler
# --------------------------------------------------------------------------


class TestLocalFileHandler:
    def test_factory_builds_handler_with_enum(self, tmp_path):
        h = get_local_file_handler("g", str(tmp_path))
        assert h.graph_id == "g"
        assert h.output_dir == str(tmp_path)
        assert h.time_split.value == "day"
        assert h._event_whitelist is None

    def test_factory_accepts_hour_split(self, tmp_path):
        h = get_local_file_handler("g", str(tmp_path), time_split="hour")
        assert h.time_split.value == "hour"

    def test_factory_accepts_event_whitelist(self, tmp_path):
        h = get_local_file_handler("g", str(tmp_path), event_whitelist={"chain_start"})
        assert h._event_whitelist == {"chain_start"}

    def test_factory_rejects_unknown_time_split(self, tmp_path):
        with pytest.raises(ValueError):
            get_local_file_handler("g", str(tmp_path), time_split="minute")

    def test_output_directory_is_created_recursively(self, tmp_path):
        target = tmp_path / "a" / "b" / "c"
        assert not target.exists()
        get_local_file_handler("g", str(target))
        assert target.is_dir()

    def test_existing_directory_is_accepted(self, tmp_path):
        get_local_file_handler("g", str(tmp_path))
        get_local_file_handler("g", str(tmp_path))

    async def test_writes_one_json_line_per_event(self, tmp_path):
        h = get_local_file_handler("g", str(tmp_path))
        rid = uuid.uuid4()
        await h.on_chain_start({}, {"a": 1}, run_id=rid)
        await h.on_chain_end({"a": 1}, run_id=rid)
        files = list(tmp_path.iterdir())
        assert len(files) == 1
        lines = files[0].read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        assert [json.loads(line)["stage"] for line in lines] == ["chain_start", "chain_end"]

    async def test_day_file_name_format(self, tmp_path):
        h = get_local_file_handler("mygraph", str(tmp_path), time_split="day")
        await h.on_chain_end({}, run_id=uuid.uuid4())
        name = list(tmp_path.iterdir())[0].name
        assert re.fullmatch(r"mygraph_\d{8}\.jsonl", name), name

    async def test_hour_file_name_format(self, tmp_path):
        h = get_local_file_handler("mygraph", str(tmp_path), time_split="hour")
        await h.on_chain_end({}, run_id=uuid.uuid4())
        name = list(tmp_path.iterdir())[0].name
        assert re.fullmatch(r"mygraph_\d{10}\.jsonl", name), name

    async def test_written_line_is_utf8_json_with_non_ascii(self, tmp_path):
        h = get_local_file_handler("g", str(tmp_path))
        await h.on_chain_end({"text": "中文内容"}, run_id=uuid.uuid4())
        raw = list(tmp_path.iterdir())[0].read_text(encoding="utf-8")
        assert "中文内容" in raw
        assert json.loads(raw.strip())["content"]["text"] == "中文内容"

    async def test_whitelist_is_honoured(self, tmp_path):
        h = get_local_file_handler("g", str(tmp_path), event_whitelist={"chain_start"})
        rid = uuid.uuid4()
        await h.on_chain_start({}, {}, run_id=rid)
        await h.on_chain_end({}, run_id=rid)
        lines = list(tmp_path.iterdir())[0].read_text(encoding="utf-8").strip().split("\n")
        assert [json.loads(line)["stage"] for line in lines] == ["chain_start"]

    async def test_no_file_created_when_all_events_filtered(self, tmp_path):
        h = get_local_file_handler("g", str(tmp_path), event_whitelist={"chain_start"})
        await h.on_chain_end({}, run_id=uuid.uuid4())
        assert list(tmp_path.iterdir()) == []

    async def test_concurrent_writes_do_not_interleave(self, tmp_path):
        import asyncio

        h = get_local_file_handler("g", str(tmp_path))

        async def one(i):
            await h.on_chain_end({"i": i}, run_id=uuid.uuid4())

        await asyncio.gather(*[one(i) for i in range(50)])
        lines = list(tmp_path.iterdir())[0].read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 50
        assert sorted(json.loads(line)["content"]["i"] for line in lines) == list(range(50))

    async def test_different_graphs_write_different_files(self, tmp_path):
        a = get_local_file_handler("graphA", str(tmp_path))
        b = get_local_file_handler("graphB", str(tmp_path))
        await a.on_chain_end({}, run_id=uuid.uuid4())
        await b.on_chain_end({}, run_id=uuid.uuid4())
        names = sorted(p.name for p in tmp_path.iterdir())
        assert len(names) == 2
        assert names[0].startswith("graphA_") and names[1].startswith("graphB_")

    def test_time_split_enum_values(self):
        from langgraph_aux.callbacks.local_file_callback_handler import TimeSplitType

        assert TimeSplitType("day") is TimeSplitType.DAY
        assert TimeSplitType("hour") is TimeSplitType.HOUR
        with pytest.raises(ValueError):
            TimeSplitType("weekly")
