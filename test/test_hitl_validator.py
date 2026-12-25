"""Unit tests for the HITL resume payload validator.

These tests are pure and need no model endpoint, database or network.
Run them with ``uv run pytest``.
"""

from langgraph_aux.preprocessing.hitl_validator import HITLResponseModel, validate_HITLResponse


def test_accepts_every_decision_type():
    payload = {
        "hitl_id": "interrupt-1",
        "decisions": [
            {"type": "approve"},
            {"type": "edit", "edited_action": {"name": "passthrough", "args": {"text": "new"}}},
            {"type": "reject", "message": "not allowed"},
            {"type": "reject"},
            {"type": "respond", "message": "here is my answer"},
        ],
    }
    assert validate_HITLResponse(payload) is True
    parsed = HITLResponseModel.model_validate(payload)
    assert parsed.hitl_id == "interrupt-1"
    assert [d.type for d in parsed.decisions] == ["approve", "edit", "reject", "reject", "respond"]


def test_empty_decision_list_is_accepted_by_the_schema():
    assert validate_HITLResponse({"hitl_id": "interrupt-1", "decisions": []}) is True


def test_rejects_missing_required_fields():
    assert validate_HITLResponse({"decisions": [{"type": "approve"}]}) is False
    assert validate_HITLResponse({"hitl_id": "interrupt-1"}) is False
    assert validate_HITLResponse({}) is False


def test_rejects_additional_keys():
    payload = {"hitl_id": "interrupt-1", "decisions": [{"type": "approve"}], "extra": True}
    assert validate_HITLResponse(payload) is False


def test_rejects_unknown_decision_type_and_malformed_decisions():
    assert validate_HITLResponse({"hitl_id": "x", "decisions": [{"type": "cancel"}]}) is False
    assert validate_HITLResponse({"hitl_id": "x", "decisions": [{"type": "edit"}]}) is False
    assert validate_HITLResponse({"hitl_id": "x", "decisions": [{"type": "respond"}]}) is False
    assert validate_HITLResponse({"hitl_id": "x", "decisions": ["approve"]}) is False
    assert validate_HITLResponse({"hitl_id": "x", "decisions": {"type": "approve"}}) is False


def test_rejects_non_dict_payloads():
    assert validate_HITLResponse(None) is False
    assert validate_HITLResponse("approve") is False
    assert validate_HITLResponse([{"hitl_id": "x", "decisions": [{"type": "approve"}]}]) is False
