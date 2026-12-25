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
uv run pytest
```

Unit tests are plain pytest modules (`test/test_*.py`) that need no model, database or network. `test_deepagents_a2a_server.py` and `test_a2a_api_e2e.py` are standalone scripts and are excluded from pytest in `pyproject.toml`. Please add unit tests for new pure logic (conversion, validation, sanitizing).

## End-to-end suite

`test/test_a2a_api_e2e.py` starts the example server as a subprocess and drives it purely over HTTP. It covers:

- agent card, `message:send`, `message:stream` (SSE) and `stream_mode=custom`
- concurrency across and within sessions (steering / merge)
- cancellation (in-flight, terminal, nonexistent, mid-stream, double cancel, races)
- HITL approve / reject / mismatched-resume flows over both transports
- concurrent subscribers and re-subscription rules

```bash
uv run --env-file .env python test/test_a2a_api_e2e.py
```

- Requires `OPENAI_API_KEY` in the environment; when it is missing the suite prints `SKIP` and exits 0, so it is safe in CI without secrets.
- `OPENAI_BASE_URL` and `MODEL_NAME` let you point it at any OpenAI-compatible endpoint. The scenarios prompt a real LLM, so a capable model is recommended; individual scenarios may report `SKIP` when the model does not call the expected tool.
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
