# Trace callbacks (`langgraph_aux.callbacks`)

The package ships a LangChain async callback handler that turns LangGraph/LangChain lifecycle events into **JSON trace records**, plus a sink that appends them to **local JSONL files**. You can plug in your own sink with one method.

## What is captured

`JsonCallbackHandler` extends `langchain_core.callbacks.AsyncCallbackHandler` and emits a record for every one of these events (the value of the `stage` field):

| `stage`            | LangChain callback     |
|--------------------|------------------------|
| `chat_model_start` | `on_chat_model_start`  |
| `llm_end`          | `on_llm_end`           |
| `llm_error`        | `on_llm_error`         |
| `chain_start`      | `on_chain_start`       |
| `chain_end`        | `on_chain_end`         |
| `chain_error`      | `on_chain_error`       |
| `tool_start`       | `on_tool_start`        |
| `tool_end`         | `on_tool_end`          |
| `tool_error`       | `on_tool_error`        |

Every record has the same envelope:

```json
{
  "graph_id": "math_agent",
  "stage": "chain_start",
  "run_id": "…",
  "parent_run_id": "…",
  "tags": [],
  "metadata": { "thread_id": "user-42", "task_id": "…" },
  "content": { … },
  "error": null,
  "device": { … },
  "context_id": "user-42",
  "task_id": "…",
  "trace_time": 1764000000000
}
```

`content`, `metadata` and other embedded values are sanitized with `sanitize_to_jsonable_python` (Pydantic models, dataclasses, Commands, protobuf messages and unknown objects become JSON-safe values; bytes become base64), so records are always serializable. `context_id` and `task_id` are taken from the run metadata that the servers set.

## Writing traces to local JSONL files

```python
from langgraph_aux.callbacks import get_local_file_handler

handler = get_local_file_handler(
    graph_id=graph.get_name(),
    output_dir="/var/log/agent-traces",
    time_split="day",                       # "day" (default) or "hour"
    event_whitelist={"chain_start", "chain_end", "chain_error"},  # optional; None = all events
)

graph = graph.with_config({**graph.config, "callbacks": [*(graph.config.get("callbacks") or []), handler]})
```

- Files are named `<graph_id>_<YYYYMMDD>.jsonl` (`time_split="day"`) or `<graph_id>_<YYYYMMDDHH>.jsonl` (`"hour"`); the output directory is created if needed.
- Each line is one JSON record. Writes are serialized with an `asyncio.Lock`.
- `event_whitelist` limits which stages are emitted – useful to keep traces small (`None` records everything).

> A handler instance keeps an `asyncio.Lock`, so create it inside the event loop (at import time in an async server is fine) and share one instance per graph.

## Custom sinks

Subclass `JsonCallbackHandler` and implement `_send_payload`:

```python
import json
import httpx
from langgraph_aux.callbacks.json_callback_handler import JsonCallbackHandler


class HttpTraceHandler(JsonCallbackHandler):
    def __init__(self, graph_id: str, endpoint: str, event_whitelist=None):
        super().__init__(graph_id, event_whitelist=event_whitelist)
        self._endpoint = endpoint
        self._client = httpx.AsyncClient()

    async def _send_payload(self, payload: dict) -> None:
        await self._client.post(self._endpoint, content=json.dumps(payload))
```

Notes:

- `_send_payload` is called from the event loop – keep it non-blocking (use an async client, or `run_in_executor` for blocking SDKs).
- Exceptions in `_send_payload` propagate into the run; catch and log them if the sink is best-effort.
- Handlers are attached through LangGraph's normal `callbacks` config, so they also work when you call the graph directly (`graph.ainvoke(..., config={"callbacks": [handler]})`).
- Exporting to standard tracing backends (LangSmith, OpenTelemetry) also works – they are LangChain callbacks/tracers and can be added to the same `callbacks` list.

## Related helpers

| Helper | Purpose |
|--------|---------|
| `langgraph_aux.preprocessing.sanitize_to_jsonable_python(value)` | Convert arbitrary Python values to JSON-safe values (bytes → base64, protobuf → dict, object reprs → `<unserializable:…>`, circular refs → placeholder). |
| `langgraph_aux.preprocessing.sanitize_messages_for_llm(messages)` | Keep only LLM-safe content parts in messages; non-standard parts are serialized to JSON text. Used by the A2A executor before every model call. |
