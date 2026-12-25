from typing import List, Literal, Optional
import time

from pydantic import BaseModel, Field

from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice, ChoiceDelta
from openai.types.model import Model


class ChatMessageContent(BaseModel):
    type: str
    text: Optional[str] = None
    model_config = {"extra": "allow"}


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[ChatMessageContent]
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    metadata: Optional[dict[str, str]] = None


class DeltaAudio(BaseModel):
    id: Optional[str] = None
    data: Optional[str] = None
    transcript: Optional[str] = None


class StreamChoiceDelta(ChoiceDelta):
    audio: Optional[DeltaAudio] = None


class StreamChunkChoice(ChunkChoice):
    delta: StreamChoiceDelta


class StreamChunk(ChatCompletionChunk):
    choices: List[StreamChunkChoice]
    created: int = Field(default_factory=lambda: int(time.time()))
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[Model]


class ErrorDetail(BaseModel):
    message: str
    type: str = "server_error"
    code: Optional[str] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
