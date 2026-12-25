import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import BaseRoute, Mount

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.routes.rest_routes import create_rest_routes
from a2a.types import AgentCard
from a2a.utils import constants

_OPENAPI_SCHEMA_PATH = Path(__file__).parent / "resources" / "openapi_schema.json"
_STATIC_PATH = Path(__file__).parent / "resources" / "static"


def _load_openapi_schema() -> dict:
    with open(_OPENAPI_SCHEMA_PATH) as f:
        return json.load(f)


def _create_a2a_routes(agent_card: AgentCard, request_handler: DefaultRequestHandler) -> list[BaseRoute]:
    return [
        *create_agent_card_routes(agent_card),
        *create_jsonrpc_routes(request_handler, rpc_url='/'),
        *create_rest_routes(request_handler),
    ]


async def _schema_placeholder() -> Response:
    return Response(status_code=501)


def _derive_route_tag(path: str) -> str:
    if path == '/':
        return 'jsonrpc'
    if path == '/.well-known/agent-card.json':
        return 'agent-card'
    return 'rest'


def _derive_route_summary(route: BaseRoute) -> str:
    endpoint = getattr(route, 'endpoint', None)
    path = getattr(route, 'path', 'A2A route')
    if endpoint is None:
        return f'Handle {path}'
    doc = getattr(endpoint, '__doc__', None)
    if doc:
        return doc.strip().splitlines()[0]
    name = getattr(route, 'name', None) or getattr(endpoint, '__name__', None)
    if name:
        return name.replace('_', ' ').strip().capitalize()
    return f'Handle {path}'


def _register_routes(app: FastAPI, routes: list[BaseRoute]):
    for route in routes:
        app.router.routes.append(route)
        if isinstance(route, Mount):
            continue
        methods = sorted(method for method in (getattr(route, 'methods', None) or []) if method != 'HEAD')
        if not methods:
            continue
        app.add_api_route(
            path=route.path,
            endpoint=_schema_placeholder,
            methods=methods,
            include_in_schema=True,
            tags=[_derive_route_tag(route.path)],
            summary=_derive_route_summary(route),
            name=f"openapi:{','.join(methods)}:{route.path}",
        )


def _add_common_routes(app: FastAPI):
    if not _STATIC_PATH.exists():
        return

    app.mount('/static', StaticFiles(directory=str(_STATIC_PATH)), name='static')

    @app.get('/chat')
    async def chat_ui():
        return FileResponse(str(_STATIC_PATH / 'index.html'))


def build_fastapi_application(agent_card: AgentCard, request_handler: DefaultRequestHandler, lifespan: Any, root_path: str = "") -> FastAPI:
    app = FastAPI(
        lifespan=lifespan,
        title=agent_card.name or 'A2A Agent API',
        description=agent_card.description or 'A2A Protocol API with JSON-RPC and REST endpoints',
        version=agent_card.version or '1.0.0',
        docs_url='/docs',
        redoc_url='/redoc',
        openapi_url='/openapi.json',
        root_path=root_path,
    )

    routes = _create_a2a_routes(agent_card, request_handler)

    @app.middleware('http')
    async def ensure_a2a_version_header(request: Request, call_next):
        if constants.VERSION_HEADER.encode() not in request.headers.raw:
            request.scope['headers'] = [
                *request.scope['headers'],
                (constants.VERSION_HEADER.lower().encode(), constants.PROTOCOL_VERSION_1_0.encode()),
            ]
        return await call_next(request)

    _add_common_routes(app)
    _register_routes(app, routes)
    _customize_openapi(app)
    return app


def _customize_openapi(app: FastAPI):
    external_schema = _load_openapi_schema()

    def openapi_schema():
        if app.openapi_schema:
            return app.openapi_schema

        schema = get_openapi(
            title=app.title,
            version=app.version,
            openapi_version=app.openapi_version,
            description=app.description,
            routes=app.routes,
        )

        external_schemas = external_schema.get('components', {}).get('schemas', {})
        if external_schemas:
            schema.setdefault('components', {}).setdefault('schemas', {}).update(external_schemas)

        external_paths = external_schema.get('paths', {})
        app_paths = schema.get('paths', {})
        for path, methods in external_paths.items():
            if path in app_paths:
                for method, config in methods.items():
                    if method in app_paths[path]:
                        app_paths[path][method].update(config)

        app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi_schema
