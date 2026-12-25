from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError


class HitlAction(BaseModel):
    name: str
    args: dict[str, Any]


class ApproveDecision(BaseModel):
    type: Literal["approve"]


class EditDecision(BaseModel):
    type: Literal["edit"]
    edited_action: HitlAction


class RejectDecision(BaseModel):
    type: Literal["reject"]
    message: str | None = None


class RespondDecision(BaseModel):
    type: Literal["respond"]
    message: str


Decision = ApproveDecision | EditDecision | RejectDecision | RespondDecision


class HITLResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hitl_id: str
    decisions: list[Decision]


def validate_HITLResponse(payload: Any) -> bool:
    try:
        HITLResponseModel.model_validate(payload)
    except ValidationError:
        return False
    return True
