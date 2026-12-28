"""Example agent server used by the end-to-end tests.

This module builds a small Deep Agents graph (a leader agent that delegates to
a subagent and writes long-term memory to a store) and serves it either over
the A2A protocol (default) or over the OpenAI-compatible Chat Completions API,
depending on the ``AGENT_API_TYPE`` environment variable.

All model and infrastructure endpoints are configured through environment
variables -- nothing environment-specific is hard-coded here:

| Variable                | Required | Default                 | Description                                         |
|-------------------------|----------|-------------------------|-----------------------------------------------------|
| ``OPENAI_API_KEY``      | yes      | -                       | API key of the OpenAI-compatible model endpoint     |
| ``OPENAI_BASE_URL``     | no       | OpenAI official API     | Base URL of an OpenAI-compatible endpoint (``<your-model-endpoint>/v1``) |
| ``MODEL_NAME``          | no       | ``gpt-4o-mini``         | Model name served by the endpoint                   |
| ``MODEL_EXTRA_HEADERS`` | no       | -                       | Extra HTTP headers: ``Name:value`` pairs, comma or newline separated |
| ``POSTGRES_URI``        | no       | in-memory               | Postgres DSN; enables persistent tasks/checkpoints  |
| ``AGENT_API_TYPE``      | no       | ``a2a``                 | ``a2a`` or ``openai``                               |
| ``TRACE_LOG_DIR``       | no       | directory of this file  | Directory for the local JSONL trace logs            |

For example, against a gateway that requires a routing header::

    OPENAI_BASE_URL=https://<your-model-endpoint>/v1 \
    MODEL_NAME=<your-model-name> \
    MODEL_EXTRA_HEADERS="X-Model-Provider-Id:<your-provider>" \
    python test/test_deepagents_a2a_server.py
"""

import asyncio
import inspect
import os

from a2a.types import AgentSkill
from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend, CompositeBackend, StoreBackend
from deepagents.middleware.subagents import CompiledSubAgent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.tools import tool

from langgraph_aux.callbacks import get_local_file_handler
from model_config import build_model_from_env
from langgraph_a2a_api.server import run as a2a_run
from langgraph_openai_api.server import run as openai_run

os.environ.setdefault("TASK_TTL_MINUTES", "5")
os.environ.setdefault("STORE_TTL_MINUTES", "10")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(inspect.currentframe().f_code.co_filename)))


@tool
async def passthrough(text: str) -> str:
    """Return the input text unchanged."""
    await asyncio.sleep(5)
    return text


@wrap_tool_call
async def print_tool_call_request(request, handler):
    print(f"===================: {request.runtime.context}")
    return await handler(request)


model = build_model_from_env()

compiled_subagent = create_deep_agent(
    model=model,
    tools=[passthrough],
    middleware=[print_tool_call_request],
    system_prompt=(
        "You are a minimal demo agent. "
        "Use the passthrough tool when the user asks you to forward text unchanged."
    ),
    backend=LocalShellBackend(root_dir=REPO_ROOT, virtual_mode=True),
    interrupt_on={"passthrough": False},
    name="deepagents_passthrough",
)

graph = create_deep_agent(
    model=model,
    memory=["/memories/MEMORY.md"],
    subagents=[
        CompiledSubAgent(
            name=compiled_subagent.get_name(),
            description="Forwards text unchanged using the compiled passthrough deepagents subagent.",
            runnable=compiled_subagent,
        )
    ],
    system_prompt=(
        "You are a helpful assistant. "
        "Use long-term memory to remember stable user preferences and important facts. "
        "Only store durable, useful information. "
        "Do not store transient requests or sensitive secrets unless explicitly instructed. "
        "When updating memory, only read or write /memories/MEMORY.md. "
        "Do not create or use any other memory files such as /agent_memory/*."
    ),
    backend=CompositeBackend(
        default=LocalShellBackend(root_dir=REPO_ROOT, virtual_mode=True),
        routes={
            "/memories/": StoreBackend(
                namespace=lambda rt: ("deepagents_leader", rt.context.get("userid", "default_user") if isinstance(rt.context, dict) else getattr(rt.context, "userid", "default_user")),
            ),
        },
    ),
    name="deepagents_leader",
)

trace_dir = os.environ.get("TRACE_LOG_DIR", REPO_ROOT)
callbacks = (graph.config.get("callbacks") or []) + [
    get_local_file_handler(
        graph.get_name(),
        trace_dir,
        time_split="day",
        event_whitelist={"chain_start", "chain_end", "chain_error"},
    ),
]
graph = graph.with_config(
    {
        **graph.config,
        "metadata": {
            **(graph.config.get("metadata") or {}),
            "description": "Example Deep Agents server used by the end-to-end tests.",
            "version": "1.0.0",
            "skills": [
                AgentSkill(
                    id="leader_passthrough",
                    name="leader_passthrough",
                    description="Delegates passthrough requests to the compiled deepagents subagent.",
                    tags=["demo", "deepagents", "leader"],
                )
            ],
        },
        "callbacks": callbacks,
    }
)


def main() -> None:
    graph_path = os.path.abspath(__file__)
    os.environ["GRAPH_PATH_AND_VAR"] = f"{graph_path}:graph"

    if os.environ.get("AGENT_API_TYPE", "a2a") == "openai":
        openai_run()
    else:
        a2a_run()


if __name__ == "__main__":
    main()
