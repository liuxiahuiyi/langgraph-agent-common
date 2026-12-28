# Deployment

This page describes what changes when you move from the in-memory default to a persistent, multi-instance deployment.

## Storage modes

| Capability                              | `POSTGRES_URI` unset    | `POSTGRES_URI` set |
|-----------------------------------------|-------------------------|--------------------|
| A2A task store + queue events           | in process memory       | Postgres           |
| Push-notification configs                | in process memory       | Postgres           |
| LangGraph checkpointer (thread history) | `InMemorySaver`         | Postgres           |
| LangGraph long-term store               | `InMemoryStore`         | Postgres           |
| Per-context task start lock             | `asyncio.Lock`          | `asyncio.Lock` + `pg_advisory_xact_lock` |

## Postgres

```bash
export POSTGRES_URI="postgresql://<user>:<password>@<host>:5432/<database>?sslmode=require"
```

- Use the plain `postgresql://…` form; SQLAlchemy engine creation in the A2A server rewrites it to `postgresql+psycopg://`. The psycopg connection pools use the DSN as-is (psycopg 3 understands both).
- The database user needs `CREATE TABLE` / `CREATE INDEX` rights in the target schema. All tables and indexes are created at startup (idempotently).
- Each process opens several small pools (task store engine: 5 + 5 overflow, checkpointer: 1–5, store: 1–5, lock pool: 1–3). Keep this in mind when choosing `max_connections` and the replica count.

### Tables created

`<graph_name>` is your graph's name in `snake_case`.

| Table | Owner | Content |
|-------|-------|---------|
| `<graph_name>__tasks` | A2A server | A2A tasks (status, history, artifacts, `last_updated`) |
| `<graph_name>__task_queue_events` | A2A server | buffered events for tasks that were merged into a running task |
| `<graph_name>__push_notification_configs` | A2A server | push notification configs per task |
| `<graph_name>__checkpoints`, `__checkpoint_blobs`, `__checkpoint_writes`, `__checkpoint_migrations` | checkpointer | LangGraph thread state, prefixed per graph name |
| `store` | store | LangGraph long-term store |

### Multiple agents in one database

Because the A2A and checkpoint tables are prefixed with the graph name, several different agents can share one database – **as long as their graph names differ**. The long-term `store` table is shared by all graphs of the database; namespace your store keys accordingly.

## TTL / retention

```bash
export TASK_TTL_MINUTES=60     # tasks + checkpoints + push configs
export STORE_TTL_MINUTES=1440  # long-term store items
```

Every 5 minutes (APScheduler, inside each server process):

- tasks with `last_updated` older than `TASK_TTL_MINUTES` and the matching push configs are deleted;
- checkpoint threads whose newest checkpoint timestamp is older than `TASK_TTL_MINUTES` are deleted;
- store items with `updated_at` older than `STORE_TTL_MINUTES` are deleted.

**Warning:** checkpoint threads are identified by `thread_id == contextId`. Deleting a checkpoint thread drops the conversation history of that context. Only set `TASK_TTL_MINUTES` if that is the desired retention.

Without Postgres, the sweep jobs run but the in-memory implementations are no-ops.

## Running more than one replica

The design supports several replicas behind a load balancer when `POSTGRES_URI` is set:

- **Conversation state** is in the shared checkpointer, so any replica can serve a context.
- **Task state** is in the shared task store; the per-context start lock uses `pg_advisory_xact_lock`, so two replicas cannot start two tasks of the same context simultaneously.
- **Stale task recovery:** a running task refreshes `last_updated` every 15 s. If its replica dies, after 120 s the task counts as stale. The next request in the same context terminates it with a readable failure message, and queued tasks owned by a dead execution are failed rather than left hanging. A transient database error does **not** kill the heartbeat: it is logged once as `event=heartbeat_failed` and retried every 15 s, with a single `event=heartbeat_recovered` record once writes succeed again. Only a heartbeat that never recovers leads to the stale flip.
- **Limitations:** SSE subscriptions (`/message:stream`, `/tasks/{id}:subscribe`) and cancellation are handled by the replica that received the request. A `subscribe` for a task that is running on another replica may not see live events. For strict streaming behaviour, route requests of one `contextId` to the same replica (sticky sessions on `contextId` / `x-context-id`), or run a single replica.

## Behind a reverse proxy

```bash
export AGENT_URL="https://agents.example.com/math/"   # public URL advertised in the Agent Card
python my_agent.py --host 0.0.0.0 --port 8000 --root-path /math
```

- `--root-path` sets FastAPI's `root_path` so `/docs` and OpenAPI links work under a prefix.
- `AGENT_URL` is the address A2A clients will call – set it to the external URL, including the prefix and trailing slash.
- Disable response buffering for SSE endpoints (`X-Accel-Buffering: no` / proxy `buffering off`) and use generous read timeouts, since agent runs can be long-lived. The A2A server sends no access logs (`access_log=False`).

## Graceful shutdown

On SIGTERM/SIGINT the server:

1. stops accepting new work and asks all running graph runs to drain (`RunControl.request_drain()`);
2. waits up to 15 s for the runs to finish;
3. closes the request handler and the scheduler (uvicorn's own graceful-shutdown timeout is 10 s for the A2A server, 3600 s for the OpenAI-compatible server).

Give your orchestrator a termination grace period of at least 20 s (A2A).

## Docker

Example `Dockerfile` for an agent project that depends on the library:

```dockerfile
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN uv sync --frozen --no-dev

ENV GRAPH_PATH_AND_VAR=/app/my_agent.py:graph
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "my_agent.py", "--host", "0.0.0.0", "--port", "8000"]
```

Notes:

- `--host 0.0.0.0` is required in containers.
- Pass `POSTGRES_URI`, model credentials and `AGENT_URL` as container secrets/environment – never bake them into the image.
- If your dependencies need Postgres client libraries or native builds, add the required packages to the base image. The default install pulls in `psycopg[binary]`, which ships prebuilt wheels.
- Health probes: the OpenAI-compatible server exposes `GET /health`. For the A2A server use `GET /.well-known/agent-card.json`.

## Security considerations

- Neither server implements authentication. Put it behind a gateway, service mesh or reverse proxy that authenticates callers (or add ASGI middleware around the app you build yourself).
- Anyone who can reach the server can run your graph, including its tools – treat it as privileged code execution.
- The built-in chat UI and `/docs` are meant for debugging; disable or block them in production if that is a concern.
- Message metadata from clients is merged into `config["configurable"]`, and message metadata is passed to the graph as `context`. Do not store secrets there that must not be client-controlled.
