# Security Policy

## Reporting a vulnerability

Please **do not report security vulnerabilities through public GitHub issues.**

Instead, report them privately through GitHub's private vulnerability reporting: open the repository's **Security** tab and choose **Report a vulnerability**. If that is not available, contact the maintainer listed in `pyproject.toml` (`[project].authors`) by e-mail.

Please include:

- a description of the issue and its impact;
- steps to reproduce or a proof of concept;
- affected version(s) and configuration (A2A / OpenAI-compatible server, in-memory / Postgres);
- any suggested fix.

You should receive an acknowledgement within a few days. We will keep you informed about the progress of the fix and will credit you in the release notes unless you prefer to stay anonymous.

## Supported versions

Security fixes are applied to the latest released version on PyPI. Please upgrade to the newest release before reporting.

## Security model – what you should know

`langgraph-agent-common` is a library that starts HTTP servers around **your** agent graph. Keep the following in mind when deploying it (also described in [docs/deployment.md](docs/deployment.md#security-considerations)):

- **No built-in authentication or authorization.** Put the servers behind an authenticating gateway, reverse proxy or service mesh. Anyone who can reach them can execute your graph and all of its tools.
- **Tool execution is code execution.** Tools defined in your graph run inside the server process with its privileges.
- **Client-controlled input.** Message metadata and context ids sent by clients are passed into the LangGraph run (`config["configurable"]`, run `context`). Do not let them select credentials or privileged behaviour.
- **No transport security.** TLS termination is expected to happen in front of the server. Use `sslmode=require` (or stricter) in `POSTGRES_URI`.
- **Prompt injection / data exfiltration** through tools are the responsibility of your graph design (e.g. HITL approval before dangerous tools).
- **Keep secrets out of the repository.** Credentials are read from environment variables only. Never commit API keys, DSNs or `.env` files (see `.env.example` and `.gitignore`).
