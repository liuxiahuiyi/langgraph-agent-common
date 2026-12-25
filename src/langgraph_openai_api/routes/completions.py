import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from ..adaptor.executor import GraphExecutor
from ..adaptor.conversion import openai_content_to_langgraph
from ..models.openai_types import (
    ChatCompletionRequest,
    StreamChunk,
    StreamChunkChoice,
    StreamChoiceDelta,
    ErrorResponse,
    ErrorDetail,
)

from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice

logger = logging.getLogger(__name__)


def create_completions_router(executor: GraphExecutor, model_name: str) -> APIRouter:
    router = APIRouter()

    def _extract_headers(request: Request) -> dict[str, Any]:
        headers = request.headers
        context_id = headers.get("x-context-id") or str(uuid.uuid4())
        stream_mode = headers.get("x-stream-mode") or "updates"
        try:
            recursion_limit = int(float(headers.get("x-recursion-limit") or "300"))
        except (ValueError, TypeError):
            recursion_limit = 300
        subgraphs_raw = headers.get("x-subgraphs")
        subgraphs = subgraphs_raw.lower() not in ("false", "0", "no") if subgraphs_raw else True
        return {
            "context_id": context_id,
            "stream_mode": stream_mode,
            "recursion_limit": recursion_limit,
            "subgraphs": subgraphs,
        }

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: ChatCompletionRequest):
        header_meta = _extract_headers(request)
        context_id = header_meta.pop("context_id")
        stream_mode = header_meta.pop("stream_mode")

        metadata = header_meta
        context = body.metadata or {}

        last_user_content = _get_last_user_content(body)
        if last_user_content is None:
            return JSONResponse(
                status_code=400,
                content=ErrorResponse(
                    error=ErrorDetail(
                        message="No user message found in request",
                        type="invalid_request_error",
                    )
                ).model_dump(),
            )

        if body.stream:
            return EventSourceResponse(
                _stream_response(last_user_content, context_id, stream_mode, metadata, context),
                media_type="text/event-stream",
            )
        else:
            return await _invoke_response(last_user_content, context_id, metadata, context)

    async def _invoke_response(
        user_content: str | list,
        context_id: str,
        metadata: dict,
        context: dict,
    ) -> JSONResponse:
        try:
            message, finish_reason = await executor.invoke(user_content, context_id, metadata, context)
        except ValueError as e:
            return JSONResponse(
                status_code=400,
                content=ErrorResponse(
                    error=ErrorDetail(message=str(e), type="invalid_request_error")
                ).model_dump(),
            )
        except Exception as e:
            logger.error(f"Graph execution error: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content=ErrorResponse(
                    error=ErrorDetail(message=str(e), type="server_error")
                ).model_dump(),
            )

        response = ChatCompletion(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            choices=[
                Choice(
                    index=0,
                    message=message,
                    finish_reason="stop",
                )
            ],
            created=int(time.time()),
            model=model_name,
            object="chat.completion",
        )
        return JSONResponse(content=response.model_dump(exclude_none=True))

    async def _stream_response(
        user_content: str | list,
        context_id: str,
        stream_mode: str,
        metadata: dict,
        context: dict,
    ):
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        first_chunk = StreamChunk(
            id=completion_id,
            model=model_name,
            choices=[
                StreamChunkChoice(
                    index=0,
                    delta=StreamChoiceDelta(role="assistant"),
                )
            ],
        )
        yield {"data": first_chunk.model_dump_json(exclude_none=True)}

        try:
            async for delta, finish_reason in executor.stream(user_content, context_id, stream_mode, metadata, context):
                if delta:
                    data_chunk = StreamChunk(
                        id=completion_id,
                        model=model_name,
                        choices=[
                            StreamChunkChoice(
                                index=0,
                                delta=delta,
                                finish_reason=finish_reason,
                            )
                        ],
                    )
                    yield {"data": data_chunk.model_dump_json(exclude_none=True)}
                elif finish_reason:
                    final_chunk = StreamChunk(
                        id=completion_id,
                        model=model_name,
                        choices=[
                            StreamChunkChoice(
                                index=0,
                                delta=StreamChoiceDelta(),
                                finish_reason=finish_reason,
                            )
                        ],
                    )
                    yield {"data": final_chunk.model_dump_json(exclude_none=True)}
        except ValueError as e:
            error_chunk = StreamChunk(
                id=completion_id,
                model=model_name,
                choices=[
                    StreamChunkChoice(
                        index=0,
                        delta=StreamChoiceDelta(content=f"Error: {e}"),
                        finish_reason="stop",
                    )
                ],
            )
            yield {"data": error_chunk.model_dump_json(exclude_none=True)}
        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            error_chunk = StreamChunk(
                id=completion_id,
                model=model_name,
                choices=[
                    StreamChunkChoice(
                        index=0,
                        delta=StreamChoiceDelta(content=f"Internal error: {e}"),
                        finish_reason="stop",
                    )
                ],
            )
            yield {"data": error_chunk.model_dump_json(exclude_none=True)}

        yield {"data": "[DONE]"}

    return router


def _get_last_user_content(body: ChatCompletionRequest) -> str | list | None:
    for i in range(len(body.messages) - 1, -1, -1):
        msg = body.messages[i]
        if msg.role != "user":
            continue
        content = openai_content_to_langgraph(msg.content)
        if not content:
            return None
        return content
    return None
