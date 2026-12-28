# langgraph-agent-common

[![PyPI](https://img.shields.io/pypi/v/langgraph-agent-common.svg)](https://pypi.org/project/langgraph-agent-common/)
[![Python](https://img.shields.io/pypi/pyversions/langgraph-agent-common.svg)](https://pypi.org/project/langgraph-agent-common/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Turn **any LangGraph graph** into a production-ready agent service:

- **A2A agent server** – serves your graph over the [Agent2Agent (A2A) protocol](https://a2a-protocol.org/) with JSON-RPC and REST bindings, SSE streaming, push notifications, a built-in chat UI and Swagger/ReDoc documentation.
- **OpenAI-compatible server** – serves your graph behind `/v1/chat/completions` and `/v1/models`, so any OpenAI SDK client can call it (streaming included).
- **Human-in-the-loop (HITL)** – LangGraph `interrupt()`s are surfaced as A2A `INPUT_REQUIRED` tasks (and as structured content in the OpenAI-compatible API) and can be resumed with approve / edit / reject / respond decisions.
- **Postgres persistence** – optional durable task store, LangGraph checkpointer, long-term store and distributed resource locks. Without Postgres everything runs in memory, which is convenient for development.
- **Operational extras** – task/store TTL sweeping, heartbeat-based stale-task recovery, steering (merging messages sent while a task is running), pluggable trace callbacks.

> langgraph-agent-common is a library. Your agent code (the graph) lives in your own project; this package gives you the servers and plumbing around it.

## Table of contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Configuration](#configuration)
- [Documentation](#documentation)
- [Project layout](#project-layout)
- [Development](#development)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Installation

Requires Python 3.11+.

```bash
# with uv (recommended)
uv add langgraph-agent-common

# or with pip
pip install langgraph-agent-common
```

If your graph is built with [deepagents](https://github.com/langchain-ai/deepagents), install the optional extra:

```bash
uv add "langgraph-agent-common[deepagents]"
# pip install "langgraph-agent-common[deepagents]"
```

## Quick start

### 1. Write your graph

Any compiled LangGraph graph whose state contains `messages` works. The graph must have a name, because the name becomes the agent/model identifier served over HTTP.

`my_agent.py`:

```python
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


model = ChatOpenAI(model="gpt-4o-mini")  # reads OPENAI_API_KEY
graph = create_agent(model, [add], name="math_agent")
```

Optional metadata shown in the A2A Agent Card / OpenAPI docs can be attached with `with_config`:

```python
from a2a.types import AgentSkill

graph = graph.with_config(
    {
        **graph.config,
        "metadata": {
            "description": "An agent that can add numbers.",
            "version": "1.0.0",
            "skills": [AgentSkill(id="math", name="math", description="Adds two integers.", tags=["math"])],
        },
    }
)
```

### 2. Serve it over A2A

```bash
export OPENAI_API_KEY=<your-openai-api-key>
export GRAPH_PATH_AND_VAR=/abs/path/to/my_agent.py:graph   # "<file path>:<variable name>"

uv run --with langgraph-agent-common python -c "from langgraph_a2a_api.server import run; run()" --host 0.0.0.0 --port 8000
```

```python
# or from your own script, e.g. my_agent.py:
from langgraph_a2a_api.server import run

if __name__ == "__main__":
    run()  # click command: --host (default localhost), --port (default 8000), --root-path
```

Then open:

| URL                                   | What                                   |
|---------------------------------------|----------------------------------------|
| `http://localhost:8000/chat`          | Built-in chat UI (streaming + HITL)    |
| `http://localhost:8000/docs`          | Swagger UI (JSON-RPC + REST A2A)       |
| `http://localhost:8000/redoc`         | ReDoc                                  |
| `http://localhost:8000/.well-known/agent-card.json` | A2A Agent Card       |

### 3. Or serve it with an OpenAI-compatible API

```bash
export GRAPH_PATH_AND_VAR=/abs/path/to/my_agent.py:graph
# run() is a click command: --host (default localhost), --port (default 9000), --root-path
python -c "from langgraph_openai_api.server import run; run()"
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:9000/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="math_agent",
    messages=[{"role": "user", "content": "What is 21 + 21?"}],
    extra_headers={"x-context-id": "user-42"},  # maps to the LangGraph thread_id
)
print(resp.choices[0].message.content)
```

### 4. Enable persistence (optional)

```bash
export POSTGRES_URI="postgresql://<user>:<password>@<host>:5432/<database>?sslmode=require"
export TASK_TTL_MINUTES=60      # delete finished/idle tasks and checkpoints older than 60 min
export STORE_TTL_MINUTES=1440   # delete long-term store items older than 1 day
```

Tables are created automatically. See [docs/deployment.md](docs/deployment.md).

## How it works

```
              ┌──────────────────────── langgraph-agent-common ────────────────────────┐
              │                                                                       │
 A2A client ──┼─► langgraph_a2a_api     langgraph_openai_api ◄── OpenAI SDK client     │
 (JSON-RPC /  │    server.py              server.py  /v1/chat/completions             │
  REST / SSE) │      │                       │                                        │
              │      ▼                       ▼                                        │
              │  GraphAgentExecutor       GraphExecutor   (LangGraph ⇄ protocol)      │
              │      │                       │                                        │
              │      └──────────┬────────────┘                                        │
              │                 ▼                                                     │
              │          langgraph_aux                                                 │
              │    graph loader · checkpointer · store · locks · callbacks · sanitizing│
              └─────────────────┬─────────────────────────────────────────────────────┘
                                ▼
                 your LangGraph graph (loaded from GRAPH_PATH_AND_VAR)
```

- `GRAPH_PATH_AND_VAR` points the server to a Python file and the variable that holds your compiled graph (`path/to/file.py:graph`). The file is imported at startup; both servers share this mechanism.
- Conversation history is keyed by **context id** (A2A `contextId`, or the `x-context-id` header / body field in the OpenAI-compatible API). It is passed to LangGraph as `thread_id`, so the checkpointer keeps multi-turn state per context.
- If `POSTGRES_URI` is set, tasks, checkpoints, store items and push-notification configs live in Postgres; otherwise everything is in memory and lost on restart.

## Configuration

All configuration is done through environment variables. See [docs/configuration.md](docs/configuration.md) for the full reference. The most important ones:

| Variable            | Required | Default       | Description                                                      |
|---------------------|----------|---------------|------------------------------------------------------------------|
| `GRAPH_PATH_AND_VAR`| yes      | –             | `<path/to/file.py>:<variable>` pointing to the compiled graph     |
| `POSTGRES_URI`      | no       | in-memory     | Postgres DSN (`postgresql://user:password@host:5432/db`)         |
| `AGENT_URL`         | no       | `http://{host}:{port}/` | Public URL advertised in the A2A Agent Card (set behind proxies) |
| `TASK_TTL_MINUTES`  | no       | keep forever  | Sweep interval target for tasks and checkpoints                  |
| `STORE_TTL_MINUTES` | no       | keep forever  | Sweep interval target for long-term store items                  |
| `A2A_UVICORN_LOG_CONFIG` | no   | uvicorn default | Set to `none` to keep your own logging config                 |

## Documentation

| Document                                      | Content                                                                 |
|-----------------------------------------------|-------------------------------------------------------------------------|
| [docs/a2a-server.md](docs/a2a-server.md)      | A2A server: endpoints, streaming, tasks, steering, cancellation, HITL, push notifications, chat UI |
| [docs/openai-compatible-server.md](docs/openai-compatible-server.md) | OpenAI-compatible server: endpoints, headers, streaming, interrupt resume |
| [docs/configuration.md](docs/configuration.md) | All environment variables and CLI options                              |
| [docs/callbacks.md](docs/callbacks.md)        | Trace callbacks (local JSONL files, custom sinks)                       |
| [docs/deployment.md](docs/deployment.md)      | Postgres schema, multi-instance deployment, Docker                      |
| [docs/development.md](docs/development.md)    | Setting up a dev environment, running the e2e suite, releasing          |
| [CHANGELOG.md](CHANGELOG.md)                  | Release notes                                                           |
| [CONTRIBUTING.md](CONTRIBUTING.md)            | How to contribute                                                       |

## Project layout

```
src/
├── langgraph_a2a_api/        # A2A protocol server
│   ├── server.py             #   run() CLI entry point, Agent Card, lifespan
│   ├── fastapi_application.py#   FastAPI app, A2A routes, OpenAPI, /chat UI
│   ├── adaptor/              #   GraphAgentExecutor, A2A ⇄ LangGraph conversion
│   ├── tasks/                #   task store (in-memory / Postgres), push configs
│   ├── patches/              #   small compatibility patches for a2a-sdk
│   └── resources/            #   OpenAPI schema and static chat UI
├── langgraph_openai_api/     # OpenAI-compatible Chat Completions server
│   ├── server.py             #   run() CLI entry point
│   ├── app.py, routes/, adaptor/, models/
└── langgraph_aux/            # shared helpers
    ├── runtime/              #   graph loader, checkpointer, store, interrupts
    ├── callbacks/            #   JSONL trace callback handler
    ├── preprocessing/        #   message/content sanitizing, HITL validation
    └── utils/                #   distributed async resource lock, small types
test/                         # example Deep Agents server + A2A e2e suite
docs/                         # documentation
```

## Development

```bash
git clone https://github.com/liuxiahuiyi/langgraph-agent-common.git
cd langgraph-agent-common
uv sync --group dev                # creates .venv from uv.lock (Python 3.11+)
cp .env.example .env               # then edit it

# run the example Deep Agents server (A2A) and the end-to-end suite
uv run --env-file .env python test/test_deepagents_a2a_server.py --port 8000
uv run --env-file .env python test/test_a2a_api_e2e.py

# unit tests (no model, database or network needed)
uv run pytest
uv run pytest --cov        # with coverage report

# lint / build
uv run ruff check src test
uv build
```

The unit tests (`test/test_*.py`, 880+ cases, ~93% statement coverage) are pure and always run; Postgres-backed store tests run when `POSTGRES_TEST_URI` is set (~97% coverage with a database). See [docs/development.md](docs/development.md). The e2e suite needs a real model endpoint (`OPENAI_API_KEY`); it is skipped when the variable is not set. See [docs/development.md](docs/development.md).

## Roadmap

Ideas that would be welcome contributions (see the issue tracker):

- Unit tests for the conversion and preprocessing modules
- SSE streaming for the OpenAI-compatible server over HITL interrupts
- Additional A2A protocol bindings and examples of A2A clients
- More callback sinks (OpenTelemetry, Kafka, …)

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). Bugs and feature requests are tracked in [GitHub issues](https://github.com/liuxiahuiyi/langgraph-agent-common/issues).

## License

Licensed under the [Apache License 2.0](LICENSE).
