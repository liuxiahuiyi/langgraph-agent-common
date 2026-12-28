import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

import click
import uvicorn
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from langgraph_aux.runtime.graph import get_graph
from langgraph_aux.runtime.checkpointer import get_checkpointer
from langgraph_aux.runtime.store import get_store

from .adaptor.executor import GraphExecutor
from .app import build_app

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


@click.command()
@click.option("--host", "host", default="localhost")
@click.option("--port", "port", default=9000)
@click.option("--root_path", "root_path", default="")
def run(host, port, root_path):
    try:
        (graph, graph_spec) = get_graph()

        executor = GraphExecutor(graph)
        scheduler = AsyncIOScheduler()
        scheduler_started = False

        @asynccontextmanager
        async def lifespan(app: Any):
            nonlocal scheduler_started
            async with get_checkpointer(graph_spec.name) as checkpointer:
                async with get_store() as store:
                    executor.bind_runtime(checkpointer, store)
                    if os.getenv("TASK_TTL_MINUTES"):
                        scheduler.add_job(checkpointer.sweep_threads, 'interval', minutes=5, args=(os.getenv("TASK_TTL_MINUTES"),))
                    if os.getenv("STORE_TTL_MINUTES"):
                        scheduler.add_job(store.sweep, 'interval', minutes=5, args=(os.getenv("STORE_TTL_MINUTES"),))
                    if os.getenv("TASK_TTL_MINUTES") or os.getenv("STORE_TTL_MINUTES"):
                        scheduler.start()
                        scheduler_started = True
                    yield
                    if scheduler_started:
                        scheduler.shutdown()

        app = build_app(
            executor=executor,
            model_name=graph_spec.name,
            model_description=graph_spec.description,
            model_version=graph_spec.version,
            lifespan=lifespan,
            root_path=root_path,
        )

        uvicorn.run(
            app,
            host=host,
            port=port,
            access_log=False,
            timeout_graceful_shutdown=3600,
        )

    except Exception as e:
        logger.error(f"An error occurred during server startup: {e}", exc_info=True)
        sys.exit(1)
