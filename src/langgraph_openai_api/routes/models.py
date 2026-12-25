from fastapi import APIRouter
from fastapi.responses import JSONResponse

from openai.types.model import Model
from ..models.openai_types import ModelListResponse


def create_models_router(model_info: Model) -> APIRouter:
    router = APIRouter()

    @router.get("/v1/models")
    async def list_models():
        response = ModelListResponse(data=[model_info])
        return JSONResponse(content=response.model_dump())

    @router.get("/v1/models/{model_id}")
    async def get_model(model_id: str):
        if model_id != model_info.id:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Model '{model_id}' not found", "type": "not_found_error"}},
            )
        return JSONResponse(content=model_info.model_dump())

    return router
