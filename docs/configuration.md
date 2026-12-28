# Configuration

`langgraph-agent-common` is configured exclusively through **environment variables** plus the few **CLI options** of the two server entry points. Nothing is read from config files.

A ready-to-edit template is provided in [`.env.example`](../.env.example). `uv run --env-file .env …` loads it into the process environment automatically.

> **Note on scope.** This package is a serving framework: the servers never call a model directly, they run *your* graph. Model credentials and endpoints are therefore configured exactly the way your model client expects. The `OPENAI_*` / `MODEL_*` variables above are read by the bundled example agent (`test/test_deepagents_a2a_server.py` + `test/model_config.py`), which is what the end-to-end suite drives — use them as a template for your own graph.

## Required variables

| Variable             | Description                                                                                              | Used by |
|----------------------|----------------------------------------------------------------------------------------------------------|---------|
| `GRAPH_PATH_AND_VAR` | `<path/to/graph_file.py>:<variable_name>`. The file is imported at startup and must expose a **compiled LangGraph graph** under that variable. The graph must have a name (`create_agent(..., name="...")`, `create_react_agent(..., name="...")`, `StateGraph(...).compile()` on a named graph, or deepagents `create_deep_agent(..., name="...")`), and its input state must contain a `messages` key (a subclass of `MessagesState`). Optional `metadata` (`description`, `version`, `skills`) may be attached through `with_config()`; graphs that were never configured this way simply get the defaults (empty description, version `1.0.0`, no skills). | A2A, OpenAI-compatible |

## Storage

| Variable          | Default     | Description |
|-------------------|-------------|-------------|
| `POSTGRES_URI`    | *(unset)*   | Postgres DSN, e.g. `postgresql://<user>:<password>@<host>:5432/<database>?sslmode=require`. When set, the task store (A2A), push-notification configs, LangGraph checkpointer, long-term store and distributed resource locks are all backed by Postgres. **When unset, everything is kept in process memory** and lost on restart. Tables are created automatically. The SQLAlchemy URL variant `postgresql+psycopg://…` is also accepted by the task store. |
| `TASK_TTL_MINUTES` | keep forever | If set (integer, minutes), every 5 minutes an APScheduler job deletes A2A tasks that were not updated for this long, the matching push-notification configs, and LangGraph checkpoint threads whose newest checkpoint is older than this. |
| `STORE_TTL_MINUTES`| keep forever | If set (integer, minutes), every 5 minutes long-term store items not updated for this long are deleted. |

The LangGraph `thread_id` is the A2A `contextId` (or the `x-context-id` in the OpenAI-compatible server), so checkpointed conversations are per context.

## A2A server

| Variable                | Default               | Description |
|-------------------------|-----------------------|-------------|
| `AGENT_URL`             | `http://{host}:{port}/` | Base URL advertised in the Agent Card (`supported_interfaces[0].url`). **Set this when the agent runs behind a reverse proxy or in a container**, so remote A2A clients call the public address. |
| `A2A_UVICORN_LOG_CONFIG`| *(uvicorn default)*   | Set to `none` to prevent uvicorn from installing its own logging configuration, keeping the application's logging setup. |

## Callbacks

| Variable        | Default | Description |
|-----------------|---------|-------------|
| `TRACE_LOG_DIR` | *(used by the example server)* | Directory where the example server writes its JSONL trace logs. Library users pass the directory directly to `get_local_file_handler`. |

## Example server / end-to-end tests

These variables are only read by `test/test_deepagents_a2a_server.py`, which is the example agent used in the README and by the e2e suite. Your own graph reads whatever your model client needs.

| Variable         | Required | Default             | Description |
|------------------|----------|---------------------|-------------|
| `OPENAI_API_KEY` | yes      | –                   | API key of an OpenAI-compatible model endpoint. The e2e suite is skipped when this is not set. |
| `OPENAI_BASE_URL`| no       | OpenAI official API | Base URL of an OpenAI-compatible endpoint, e.g. `https://<your-model-endpoint>/v1`. |
| `MODEL_NAME`     | no       | `gpt-4o-mini`       | Model served by the endpoint. |
| `MODEL_EXTRA_HEADERS` | no  | -                   | Extra HTTP headers sent with every model request: `Name:value` pairs separated by commas or newlines. Only the **first** colon of each pair is the separator, so values may contain colons (e.g. URLs). Whitespace is trimmed and empty entries are ignored. A malformed entry (no colon, or an empty header name) raises `ValueError` rather than silently sending nothing. |
| `AGENT_API_TYPE` | no       | `a2a`               | `a2a` or `openai`; selects which server the example starts. |
| `TRACE_LOG_DIR`  | no       | repository root     | Where to write JSONL trace logs. |

## Model credentials for your own graph

The servers never call a model directly – they run *your* graph. So model credentials and endpoints are configured exactly the way your model library expects them, for example `OPENAI_API_KEY` / `OPENAI_BASE_URL`, `ANTHROPIC_API_KEY`, Azure variables, etc. The example server uses `langchain-openai`.

## CLI options

Both servers expose a `click` command named `run()`.

```bash
python my_agent.py --host 0.0.0.0 --port 8000 --root-path /agents/math
```

| Option       | A2A default            | OpenAI-compatible default | Description |
|--------------|------------------------|---------------------------|-------------|
| `--host`     | `localhost`            | `localhost`               | Bind address. Use `0.0.0.0` in containers. |
| `--port`     | `8000`                 | `9000`                    | TCP port. |
| `--root-path`| `""`                   | `""`                      | ASGI `root_path` for mounting behind a reverse proxy under a sub-path. |

Programmatic use:

```python
from langgraph_a2a_api.server import run as run_a2a
from langgraph_openai_api.server import run as run_openai

run_a2a.main(standalone_mode=False, args=["--host", "0.0.0.0", "--port", "8000"])  # click
```

## Logging

- The A2A server configures the root logger at `WARNING` with the format
  `%(asctime)s %(levelname)s [task_id=%(task_id)s context_id=%(context_id)s] %(name)s: %(message)s`, so every log record emitted while handling a request carries the current task and context id. Pass `A2A_UVICORN_LOG_CONFIG=none` to keep your own logging configuration.
- The OpenAI-compatible server configures the root logger at `WARNING`.
