import logging
import os
import click
import sys
import httpx
import uvicorn
import asyncio
import time
from sqlalchemy.ext.asyncio import create_async_engine
from contextlib import asynccontextmanager
from typing import Any
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from a2a.server.tasks import BasePushNotificationSender
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils import constants
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2

from .fastapi_application import build_fastapi_application
from .patches import event_queue as event_queue_patch
from langgraph_aux.runtime.graph import get_graph
from langgraph_aux.runtime.checkpointer import get_checkpointer
from langgraph_aux.runtime.store import get_store
from .adaptor.agent_executor import GraphAgentExecutor, TaskContextFilter
from .tasks.task_store import DatabaseTaskStoreWrapper, InMemoryTaskStoreWrapper
from .tasks.push_notification_config_store import DatabasePushNotificationConfigStoreWrapper, InMemoryPushNotificationConfigStoreWrapper

_log_handler = logging.StreamHandler()
_log_handler.addFilter(TaskContextFilter())
logging.basicConfig(level=logging.WARN, format="%(asctime)s %(levelname)s [task_id=%(task_id)s context_id=%(context_id)s] %(name)s: %(message)s", handlers=[_log_handler])
logger = logging.getLogger(__name__)

event_queue_patch.install()

@click.command()
@click.option("--host", "host", default = "localhost")
@click.option("--port", "port", default = 8000)
@click.option("--root_path", "root_path", default = "")
def run(host, port, root_path):
    try:
        (graph, graph_spec) = get_graph()
        capabilities = AgentCapabilities(streaming = True, push_notifications = True)
        if os.getenv("AGENT_URL"):
            agent_url = os.getenv("AGENT_URL")
        else:
            agent_url = f"http://{host}:{port}/"
        agent_card = AgentCard(
            name = graph_spec.name,
            description = graph_spec.description,
            supported_interfaces = [
                AgentInterface(
                    url = agent_url,
                    protocol_binding = "JSONRPC",
                    protocol_version = constants.PROTOCOL_VERSION_1_0,
                ),
            ],
            version = graph_spec.version,
            default_input_modes = ["application/json"],
            default_output_modes = ["application/json"],
            capabilities = capabilities,
            skills = [
                AgentSkill(
                    id=s.id,
                    name=s.name,
                    description=s.description,
                    tags=s.tags if s.tags else ["agent"],
                )
                for s in graph_spec.skills
            ],
        )


        httpx_client = httpx.AsyncClient()
        if os.getenv("POSTGRES_URI"):
            postgres_uri = os.environ["POSTGRES_URI"]
            postgres_uri_with_driver = postgres_uri.replace("postgresql:", "postgresql+psycopg:")
            postgres_engine = create_async_engine(
                postgres_uri_with_driver,
                pool_size = 5,
                max_overflow = 5,
                pool_timeout = 30,
                pool_pre_ping = True,
            )
            push_config_store = DatabasePushNotificationConfigStoreWrapper(
                engine = postgres_engine,
                table_name = graph_spec.name + "__push_notification_configs",
            )
            push_sender = BasePushNotificationSender(
                httpx_client = httpx_client,
                config_store = push_config_store,
            )
            task_store = DatabaseTaskStoreWrapper(
                engine = postgres_engine,
                table_name = graph_spec.name + "__tasks",
                queue_table_name = graph_spec.name + "__task_queue_events",
            )
        else:
            push_config_store = InMemoryPushNotificationConfigStoreWrapper()
            push_sender = BasePushNotificationSender(
                httpx_client = httpx_client,
                config_store = push_config_store,
            )
            task_store = InMemoryTaskStoreWrapper()

        agent_executor = GraphAgentExecutor(graph, task_store)
        request_handler = DefaultRequestHandlerV2(
            agent_executor = agent_executor,
            task_store = task_store,
            agent_card = agent_card,
            push_config_store = push_config_store,
            push_sender = push_sender,
        )

        scheduler = AsyncIOScheduler()
        scheduler_started = False

        async def sweep_tasks(ttl: int):
            task_ids = await task_store.sweep_tasks(ttl)
            if task_ids:
                await push_config_store.sweep_tasks(task_ids)
        @asynccontextmanager
        async def lifespan(app: Any):
            nonlocal scheduler_started
            async with get_checkpointer(graph_spec.name) as checkpointer:
                async with get_store() as store:
                    agent_executor.bind_runtime_to_graph(checkpointer, store)
                    if os.getenv("TASK_TTL_MINUTES"):
                        scheduler.add_job(checkpointer.sweep_threads, 'interval', minutes=5, args=(os.getenv("TASK_TTL_MINUTES"),))
                        scheduler.add_job(sweep_tasks, 'interval', minutes=5, args=(os.getenv("TASK_TTL_MINUTES"),))
                    if os.getenv("STORE_TTL_MINUTES"):
                        scheduler.add_job(store.sweep, 'interval', minutes=5, args=(os.getenv("STORE_TTL_MINUTES"),))
                    if os.getenv("TASK_TTL_MINUTES") or os.getenv("STORE_TTL_MINUTES"):
                        scheduler.start()
                        scheduler_started = True
                    yield
                    for control in agent_executor.run_controls.values():
                        control.request_drain()
                    drain_wait_seconds = 15
                    deadline = time.monotonic() + drain_wait_seconds
                    while agent_executor.run_controls and time.monotonic() < deadline:
                        await asyncio.sleep(1)
                    aclose = getattr(request_handler, "aclose", None)
                    if aclose is not None:
                        await aclose()
                    if scheduler_started:
                        scheduler.shutdown()
        app = build_fastapi_application(agent_card, request_handler, lifespan, root_path)

        uvicorn.run(
            app,
            host = host,
            port = port,
            access_log = False,
            timeout_graceful_shutdown = 10,
            log_config = None if os.getenv("A2A_UVICORN_LOG_CONFIG", "").lower() == "none" else uvicorn.config.LOGGING_CONFIG,
        )

    except Exception as e:
        logger.error(f"An error occurred during server startup: {e}", exc_info=True)
        sys.exit(1)
