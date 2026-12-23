"""Schema contracts: LocalizedObject's depth flag, tool call arguments and the schema exports."""

import pytest
from pydantic import ValidationError

from peace import schemas
from peace.schemas import LocalizedObject, ToolCall

_BASE = {"id": 0, "label": "person", "bbox": [10, 10, 50, 50], "confidence": 0.9}
_POSITIONED = {
    "depth_meters": 12.0,
    "position_x": 1.0,
    "position_y": 2.0,
    "position_z": 3.0,
    "depth_valid": True,
}


def test_an_object_with_valid_depth_has_its_depth_and_position():
    obj = LocalizedObject(**_BASE, **_POSITIONED)

    assert (obj.position_x, obj.position_y, obj.position_z) == (1.0, 2.0, 3.0)
    assert obj.depth_meters == 12.0


def test_an_object_without_depth_has_no_depth_and_no_position():
    obj = LocalizedObject(**_BASE)

    assert obj.depth_valid is False
    assert (obj.depth_meters, obj.position_x, obj.position_y, obj.position_z) == (
        None,
        None,
        None,
        None,
    )


@pytest.mark.parametrize("missing", ["depth_meters", "position_x", "position_y", "position_z"])
def test_valid_depth_without_its_depth_or_full_position_is_rejected(missing):
    with pytest.raises(ValidationError, match="depth_valid"):
        LocalizedObject(**_BASE, **{**_POSITIONED, missing: None})


@pytest.mark.parametrize("present", ["depth_meters", "position_x", "position_y", "position_z"])
def test_invalid_depth_with_a_depth_or_position_component_is_rejected(present):
    with pytest.raises(ValidationError, match="depth_valid"):
        LocalizedObject(**_BASE, depth_valid=False, **{present: 1.0})


def test_the_old_mission_schemas_are_gone():
    for name in ("Mission", "ExecutedStep", "ExecutionStatus"):
        assert not hasattr(schemas, name)


def test_tool_call_arguments_keep_any_json_value_as_given():
    args = {"altitude": 5, "speed": None, "label": "car", "scale": 1.5, "points": [1, {"a": True}]}

    call = ToolCall.model_validate_json(ToolCall(tool="t", args=args).model_dump_json())

    assert call.args == args
    assert type(call.args["altitude"]) is int
