# OpenAI-compatible server (`langgraph_openai_api`)

The OpenAI-compatible server exposes a LangGraph graph through the Chat Completions API, so existing OpenAI SDK clients (Python, JavaScript, curl, LangChain `ChatOpenAI`, many chat front ends) can talk to your agent without any A2A-specific code.

## Starting the server

```python
# my_agent.py
from langgraph_openai_api.server import run

graph = ...  # any compiled, named LangGraph graph whose state has "messages"

if __name__ == "__main__":
    run()  # click command: --host (default localhost), --port (default 9000), --root-path
```

```bash
export GRAPH_PATH_AND_VAR=$PWD/my_agent.py:graph
uv run python my_agent.py --host 0.0.0.0 --port 9000 [--root-path /prefix]
```

## Endpoints

| Method & path               | Purpose |
|-----------------------------|---------|
| `POST /v1/chat/completions` | Chat Completions – streaming (`stream: true`, SSE) and non-streaming. |
| `GET /v1/models`            | Lists the single "model" – your graph. |
| `GET /v1/models/{model_id}` | Returns the model if `model_id` equals the graph name, otherwise `404`. |
| `GET /health`               | `{"status": "ok"}` |
| `GET /docs`, `/redoc`, `/openapi.json` | API documentation. |

The "model id" of the served agent is the graph name in `snake_case` (identical to the A2A agent name).

## Request

The server accepts a subset of the Chat Completions request body:

```json
{
  "model": "math_agent",
  "messages": [{"role": "user", "content": "What is 21 + 21?"}],
  "stream": false,
  "temperature": 0,
  "max_tokens": 512,
  "metadata": {"userid": "u-1"}
}
```

- Only the **last `user` message** is used as graph input; earlier turns are expected to live in the checkpointer under the same context id. Without a user message the server answers `400 invalid_request_error`.
- Message content may be a string or a list of parts (`text`, `image_url`, `input_audio`, `file`). They are converted to LangGraph content blocks.
- `model` is accepted but not routed – the server always runs its graph.
- `metadata` is forwarded to LangGraph as run `context=` (readable via `runtime.context`).
- `temperature` and `max_tokens` are accepted for compatibility and not forwarded.

## Headers

| Header              | Default            | Meaning |
|---------------------|--------------------|---------|
| `x-context-id`      | new UUID per request | Conversation identifier → LangGraph `thread_id` (and A2A `contextId`). **Send a stable value for multi-turn conversations.** |
| `x-stream-mode`     | `updates`          | `updates` streams message deltas per graph step; `custom` streams values written with LangGraph's `get_stream_writer()`. |
| `x-recursion-limit` | `300`              | LangGraph recursion limit. |
| `x-subgraphs`       | `true`             | `true`/`false` – stream and inspect subgraphs (needed for subagent interrupts). |

Only these four control headers are read — any other header (including `Authorization`) is ignored and is **not** forwarded to the graph. The only keys that reach `config["configurable"]` from the HTTP layer are `recursion_limit` and `subgraphs`, alongside `thread_id`, `graph_id` and `assistant_id`. Arbitrary per-request data must go into the request body's `metadata` field, which is passed to the run as LangGraph `context=`.

## Streaming

With `"stream": true` the response is `text/event-stream` (OpenAI `chat.completion.chunk` objects followed by `data: [DONE]`):

- The first chunk carries `delta.role = "assistant"`.
- In `updates` mode each new message produced by a graph node becomes one chunk: AI text as `delta.content`, tool calls as `delta.tool_calls` (function name + JSON arguments), tool results as JSON text. Audio produced by the graph is emitted as `delta.audio`.
- The last chunk has `finish_reason: "stop"`.

```python
stream = client.chat.completions.create(
    model="math_agent",
    messages=[{"role": "user", "content": "Tell me a short story"}],
    stream=True,
    extra_headers={"x-context-id": "story-1"},
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Interrupts (human-in-the-loop)

If the graph is interrupted, the assistant message content is a **JSON array of the pending interrupts** and `finish_reason` is `"stop"`:

```json
[{"hitl_id": "<interrupt id>", "content": {"action_requests": [ ... ]}}]
```

To resume, send the next user message in the **same `x-context-id`** whose text content is a JSON array with the same shape used by the A2A server:

```json
[
  {"hitl_id": "<interrupt id>", "decisions": [{"type": "approve"}]},
  {"hitl_id": "<interrupt id 2>", "decisions": [{"type": "reject", "message": "no"}]}
]
```

Decision types are `approve`, `edit`, `reject`, `respond` (see [a2a-server.md](a2a-server.md#human-in-the-loop-hitl)). Every pending interrupt must be addressed, otherwise the request fails with `invalid_request_error`.

## Errors

| Situation | Non-streaming | Streaming |
|-----------|---------------|-----------|
| No user message / unsupported content part / invalid resume payload | `400` with OpenAI-style `{"error": {"message", "type": "invalid_request_error"}}` | a final chunk `Error: <message>` with `finish_reason: "stop"` |
| Graph execution failure | `500` with `type: "server_error"` | a final chunk `Internal error: <message>` |
| `GraphRecursionError` | assistant message containing the error text | final chunk containing the error text |
