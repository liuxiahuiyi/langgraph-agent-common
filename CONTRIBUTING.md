# Contributing to langgraph-agent-common

Thank you for your interest in contributing! All kinds of contributions are welcome: bug reports, fixes, documentation improvements, examples and new features.

Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and requesting features

Use [GitHub issues](https://github.com/liuxiahuiyi/langgraph-agent-common/issues). For bugs include:

- what you did, what you expected and what happened instead;
- the package version (`uv pip show langgraph-agent-common`), Python version, and versions of `langgraph`, `langchain`, `a2a-sdk`;
- whether `POSTGRES_URI` was set;
- a minimal graph / request that reproduces the problem, and the server log (remove credentials and internal host names).

For security issues, please do **not** open a public issue – see [SECURITY.md](SECURITY.md).

## Development workflow

The project uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/liuxiahuiyi/langgraph-agent-common.git
cd langgraph-agent-common
uv sync --group dev
```

See [docs/development.md](docs/development.md) for details.

## Making a change

1. Open an issue first for larger changes, so we can agree on the approach.
2. Create a branch from `main`.
3. Keep pull requests focused: one logical change per PR.
4. Follow the existing code style of the file you edit. Ruff is the linter: `uv run ruff check src test` must pass.
5. Add or update tests when behaviour changes:
   - unit tests in `test/test_*.py` – run them with `uv run pytest`;
   - A2A behaviour is covered by `test/test_a2a_api_e2e.py`; run it with a real model endpoint (see the development guide) before opening the PR when you touch the executor, conversion or task store code.
6. Update the documentation (`README.md`, `docs/`) and add an entry under *Unreleased* in `CHANGELOG.md`.
7. Add new runtime dependencies to `[project.dependencies]`, and run `uv lock` so `uv.lock` is updated in the same commit. Development-only tools go to `[dependency-groups].dev`.
8. Make sure there are no credentials, internal host names, company names or other private information in code, tests, docs or commit messages. Use placeholders such as `<your-model-endpoint>`.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/) style, as in the existing history:

```
feat(executor): support …
fix(server): do not …
docs: describe …
chore: bump …
```

## Licensing

By contributing you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
