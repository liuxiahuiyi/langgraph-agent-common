# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Release notes start with the first open-source release. Published versions are listed in the [GitHub releases](https://github.com/liuxiahuiyi/langgraph-agent-common/releases).

## [Unreleased]

## [1.0.0] – first open-source release

Serve a LangGraph graph as an A2A agent or as an OpenAI-compatible Chat Completions API.

### Added

- **A2A server** (`langgraph_a2a_api`): JSON-RPC and REST bindings of the Agent2Agent protocol, SSE streaming, built-in chat UI at `/chat`, OpenAPI documentation, push notifications, per-context task execution with steering, cancellation and heartbeat-based stale-task recovery, and human-in-the-loop (`INPUT_REQUIRED`) resume with approve / edit / reject / respond decisions.
- **OpenAI-compatible server** (`langgraph_openai_api`): `/v1/chat/completions` (streaming and non-streaming) and `/v1/models` for a LangGraph graph, with conversation scoping via the `x-context-id` header.
- **Shared runtime helpers** (`langgraph_aux`): graph loading from `GRAPH_PATH_AND_VAR`, Postgres or in-memory checkpointer and store, distributed async resource lock, HITL payload validation, LLM-safe message sanitizing and JSONL trace callbacks with an event whitelist.
- **Optional Postgres persistence** through `POSTGRES_URI`, with automatic table creation and optional retention through `TASK_TTL_MINUTES` / `STORE_TTL_MINUTES`.
- Project documentation: `README.md` and a `docs/` folder (A2A server, OpenAI-compatible server, configuration, callbacks, deployment, development).
- `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `.env.example` and this changelog.
- Packaging with [uv](https://docs.astral.sh/uv/) and `hatchling`, a committed `uv.lock`, and `[dependency-groups]` for development tools.
- Optional `deepagents` extra: `pip install "langgraph-agent-common[deepagents]"`.
- `OPENAI_BASE_URL`, `MODEL_NAME`, `MODEL_EXTRA_HEADERS` and `TRACE_LOG_DIR` environment variables for the example agent server. `MODEL_EXTRA_HEADERS` (`Name:value` pairs, comma or newline separated) lets gateways that require a routing or auth header be used without editing code; only the first colon of each pair is the separator, and a malformed entry raises `ValueError`. Model construction lives in `test/model_config.py`, because this package serves graphs rather than calling models itself.
- Unit tests (`uv run pytest`) and an HTTP end-to-end suite for the A2A server (`test/test_a2a_api_e2e.py`), which is skipped with a `SKIP` notice when `OPENAI_API_KEY` is not set.
- GitHub Actions: CI workflow (lint, unit tests, build on Python 3.11–3.14) and PyPI publishing with uv and Trusted Publishing.

### Requirements

- Python 3.11 or newer.
- Runtime dependencies are declared explicitly in `pyproject.toml`, with lower bounds matching the versions the test suite is verified against:

  | Dependency | Minimum | | Dependency | Minimum |
  |---|---|---|---|---|
  | `a2a-sdk[http-server,postgresql]` | 1.4.1 | | `openai` | 3.76.1 |
  | `apscheduler` | 3.11.4 | | `psycopg[binary]` | 3.3.11 |
  | `click` | 8.5.1 | | `sqlalchemy` | 2.1.10 |
  | `fastapi` | 0.169.1 | | `sse-starlette` | 5.0.0 |
  | `httpx` | 0.29.0 | | `uvicorn` | 0.58.0 |
  | `inflection` | 0.6.1 | | `deepagents` (extra) | 0.7.58 |
  | `langchain` | 1.7.1 | | `langchain-openai` | 1.8.11 |
  | `langgraph` | 1.3.6 | | `langgraph-checkpoint-postgres` | 3.3.0 |

  These bounds were tightened to the currently released versions. Earlier releases of these libraries are no longer supported.
- `sse-starlette` 5.0.0 is required (its public `EventSourceResponse` API is unchanged; the 5.0 changes are internal shutdown coordination).

[Unreleased]: https://github.com/liuxiahuiyi/langgraph-agent-common/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/liuxiahuiyi/langgraph-agent-common/releases/tag/v1.0.0
