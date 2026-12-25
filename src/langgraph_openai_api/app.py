from typing import Any
import time

from fastapi import FastAPI

from openai.types.model import Model

from .adaptor.executor import GraphExecutor
from .routes.completions import create_completions_router
from .routes.models import create_models_router


def build_app(
    executor: GraphExecutor,
    model_name: str,
    model_description: str = "",
    model_version: str = "1.0.0",
    lifespan: Any = None,
    root_path: str = "",
) -> FastAPI:
    app = FastAPI(
        title=f"{model_name} - OpenAI Compatible API",
        description=model_description or "LangGraph agent with OpenAI-compatible interface",
        version=model_version,
        lifespan=lifespan,
        root_path=root_path,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    model_info = Model(
        id=model_name,
        created=int(time.time()),
        object="model",
        owned_by="langgraph",
    )

    app.include_router(create_completions_router(executor, model_name))
    app.include_router(create_models_router(model_info))

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app
