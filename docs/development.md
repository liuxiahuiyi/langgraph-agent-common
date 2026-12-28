# Development guide

## Prerequisites

- Python 3.11+ (`uv` installs a suitable interpreter automatically if needed)
- [uv](https://docs.astral.sh/uv/) ≥ 0.5 – the project is managed exclusively with uv
- Optional: a Postgres 14+ instance (to exercise the persistent stores)
- Optional: an OpenAI-compatible model endpoint (to run the end-to-end suite)

## Set up

```bash
git clone https://github.com/liuxiahuiyi/langgraph-agent-common.git
cd langgraph-agent-common
uv sync --group dev          # creates .venv from uv.lock, installs the project in editable mode + dev tools
cp .env.example .env         # fill in model credentials / Postgres DSN if you have them
```

Common uv commands:

```bash
uv sync --group dev          # install / update the environment according to uv.lock
uv lock                      # re-resolve dependencies after editing pyproject.toml
uv lock --upgrade-package X  # upgrade a single locked dependency
uv add <pkg>                 # add a runtime dependency (updates pyproject.toml and uv.lock)
uv add --group dev <pkg>     # add a dev dependency
uv run --env-file .env <cmd> # run a command inside the venv with variables from .env
uv build                     # build sdist + wheel into dist/
uv run ruff check src test   # lint
```

`uv.lock` is committed: CI and contributors get exactly the same versions. The published package declares lower bounds only, so downstream users are not pinned to the lock file.

## Running the example agent

`test/test_deepagents_a2a_server.py` is a small [deepagents](https://github.com/langchain-ai/deepagents) leader/subagent graph that is used as the fixture for the end-to-end suite and as a runnable example.

```bash
# A2A server on :8000 (chat UI at http://localhost:8000/chat)
uv run --env-file .env python test/test_deepagents_a2a_server.py --host localhost --port 8000

# the same graph behind the OpenAI-compatible API on :9000
AGENT_API_TYPE=openai uv run --env-file .env python test/test_deepagents_a2a_server.py --port 9000
```

The example writes JSONL trace logs (`deepagents_leader_<date>.jsonl`) into `TRACE_LOG_DIR` (repository root by default); these files are git-ignored.

## Unit tests

```bash
uv run pytest                      # all unit tests, no model / database / network needed
uv run pytest --cov               # with a coverage report (source configured in pyproject.toml)
uv run pytest --cov --cov-report=term-missing   # show uncovered line numbers
```

Unit tests live in `test/test_*.py`. `test_deepagents_a2a_server.py` and `test_a2a_api_e2e.py` are standalone scripts and are excluded from pytest in `pyproject.toml`.

| File | Covers |
|------|--------|
| `test_hitl_validator.py` | HITL resume payload validation |
| `test_sanitize_to_jsonable_python.py`, `test_sanitize_messages.py` | value/message sanitising edge cases |
| `test_lock.py` | async resource lock, advisory-key derivation, pool cleanup |
| `test_interrupts.py`, `test_graph_loader.py`, `test_runtime_stores.py` | runtime helpers, `GRAPH_PATH_AND_VAR` loading, table-prefix rewriting |
| `test_callbacks.py` | trace callback handler, event whitelist, JSONL file handler |
| `test_a2a_conversion.py`, `test_openai_conversion.py` | every content-part branch in both directions |
| `test_task_store_memory.py` | in-memory task store: staleness, heartbeat, claiming, queue events |
| `test_task_store_database.py` | **Postgres-backed stores** (skipped unless `POSTGRES_TEST_URI` is set) |
| `test_agent_executor.py` | `GraphAgentExecutor` driven with a real tiny graph + real `TaskManager` |
| `test_a2a_application.py` | FastAPI app, OpenAPI, route tagging, event-queue patch |
| `test_openai_executor.py`, `test_openai_routes.py` | OpenAI-compatible executor, HTTP routes, streaming, error mapping |
| `test_servers_cli.py`, `test_servers_run.py` | CLI options, startup-failure handling, Agent Card construction, Postgres/in-memory store wiring, lifespan + TTL scheduler |
| `test_agent_executor_internals.py` | queue-event recorder, artifact building, message de-duplication, steering merge loop, drain updates, heartbeat loop, merge/claim recovery |
| `test_coverage_gaps.py` | remaining defensive branches (lock pool creation, event-queue timeout fallback, whitelist early returns, Postgres wrapper internals) |

### Heartbeat behaviour

While a task executes, a background loop refreshes its `last_updated` every
`heartbeat_interval` seconds. A failed write is logged **once** per outage as
`event=heartbeat_failed`, retried on the next tick, and a single
`event=heartbeat_recovered` record (including the number of failed attempts) is
logged once writes succeed again. If heartbeating never recovers, the task goes
stale after `stale_seconds` and the next request in the same context flips it to
`FAILED` with `Task terminated because its owning instance became unreachable.`

### Postgres-backed store tests

The database tests are skipped by default. Point them at a throwaway database to run them:

```bash
POSTGRES_TEST_URI=postgresql://postgres@127.0.0.1:5432/lgc_test uv run pytest test/test_task_store_database.py
```

Each test creates its own uniquely named tables and drops them afterwards, so the same database can be reused. With them enabled, overall coverage rises from ~92% to ~97%.

Please add unit tests for new pure logic (conversion, validation, sanitizing) and for every edge case you fix — several tests here exist specifically to pin down surprising behaviour.

## End-to-end suite

`test/test_a2a_api_e2e.py` starts the example server as a subprocess and drives it purely over HTTP. It covers:

- agent card, `message:send`, `message:stream` (SSE) and `stream_mode=custom`
- concurrency across and within sessions (steering / merge)
- cancellation (in-flight, terminal, nonexistent, mid-stream, double cancel, races)
- HITL approve / reject / mismatched-resume flows over both transports
- concurrent subscribers and re-subscription rules

```bash
uv run --env-file .env python test/test_a2a_api_e2e.py

# against a gateway that needs a routing header:
OPENAI_API_KEY=<key> \
OPENAI_BASE_URL=https://<your-model-endpoint>/v1 \
MODEL_NAME=<your-model-name> \
MODEL_EXTRA_HEADERS="X-Model-Provider-Id:<your-provider>" \
  uv run python test/test_a2a_api_e2e.py
```

A full green run reports `Total: 27  Passed: 27  Failed: 0  Skipped: 0`. If every scenario that
sends a message fails with a `401`, the model endpoint is rejecting the credentials or the
request is missing a header the gateway requires - the five scenarios that do not invoke the
model (agent card, plain cancellation) will still pass in that case.

- Requires `OPENAI_API_KEY` in the environment; when it is missing the suite prints `SKIP` and exits 0, so it is safe in CI without secrets.
- `OPENAI_BASE_URL` and `MODEL_NAME` let you point it at any OpenAI-compatible endpoint. `MODEL_EXTRA_HEADERS` adds custom HTTP headers for gateways that require a routing or auth header (see [configuration.md](configuration.md)).
- The scenarios prompt a real LLM, so a capable model is recommended; individual scenarios may report `SKIP` when the model does not call the expected tool.
- With `POSTGRES_URI` set, the same suite exercises the Postgres-backed stores, checkpointer and locks. Run it once without and once with Postgres before a release.

Exit code is non-zero when any scenario fails. The server log is written to a temporary file and dumped on failure.

## Linting and static checks

```bash
uv run ruff check src test
uv build && uv run --with twine twine check dist/*
```

Ruff is configured in `pyproject.toml` (`[tool.ruff]`): line length 140, rule set `E4,E7,E9,F` (syntax errors, undefined names, unused imports).

## Project conventions

- Source layout: `src/langgraph_a2a_api`, `src/langgraph_openai_api`, `src/langgraph_aux`; tests live in `test/`.
- Runtime dependencies must be declared in `[project.dependencies]` (everything imported by `src/`); optional integrations go into `[project.optional-dependencies]`; tooling and test-only packages go into `[dependency-groups].dev`.
- Public behaviour must stay documented in `docs/`. Update the relevant page in the same pull request.
- Do not hard-code endpoints, credentials, company-specific names or model names in code or tests. Use environment variables and neutral placeholders.

## Releasing

Releases are published to PyPI through GitHub Actions using [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OIDC, no API tokens stored in the repository).

1. Update `version` in `pyproject.toml` and add the changes to `CHANGELOG.md`.
2. Make sure CI (`.github/workflows/ci.yml`) is green.
3. Create and push an annotated tag whose name is the version prefixed with `v`:

   ```bash
   git tag -a v2.1.0 -m "v2.1.0"
   git push origin v2.1.0
   ```

4. `.github/workflows/publish.yml` builds the sdist and wheel with `uv build` and uploads them with `pypa/gh-action-pypi-publish`. The workflow can also be started manually from the Actions tab (`workflow_dispatch`).
5. One-time repository setup: add a *trusted publisher* for the project on PyPI (owner, repository, workflow `publish.yml`, environment `pypi`) and create a GitHub environment named `pypi`.

To verify a build locally before tagging:

```bash
uv build
uv run --with twine twine check dist/*
uv run --isolated --with dist/langgraph_agent_common-*.whl python -c "import langgraph_a2a_api, langgraph_openai_api, langgraph_aux; print('ok')"
```

## Publishing to a private index

To use an internal package index instead of (or in addition to) PyPI, configure uv:

```bash
uv build
uv publish --publish-url https://<your-private-index>/simple \
  --username <user> --password <token> \
  dist/*
```

For installing from a private index, set `UV_INDEX_URL` / `[[tool.uv.index]]` in your own project.
