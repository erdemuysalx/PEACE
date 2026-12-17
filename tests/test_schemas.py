"""Schema contracts: LocalizedObject's depth flag and the package's schema exports."""

import pytest
from pydantic import ValidationError

from peace import schemas
from peace.schemas import LocalizedObject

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


def test_the_package_exports_the_execution_state_schemas_and_not_the_old_ones():
    import peace

    for name in ("ExecutionState", "ToolRecord", "ToolOutcome"):
        assert name in peace.__all__
        assert getattr(peace, name) is getattr(schemas, name)
    for name in ("Mission", "ExecutedStep", "ExecutionStatus"):
        assert name not in peace.__all__
        assert not hasattr(schemas, name)
