"""Constraint service seam: the landing check, fed objects as the Observation node holds them."""

import pytest

from peace.exceptions import SafetyViolationError
from peace.services.constraint_enforcement_service import ConstraintEnforcementService


def _service() -> ConstraintEnforcementService:
    return ConstraintEnforcementService(min_altitude=0.5, max_altitude=50.0, horizontal_limit=100.0)


def _object(label: str, x: float, y: float) -> dict:
    return {
        "id": 0,
        "label": label,
        "confidence": 0.9,
        "world_x": x,
        "world_y": y,
        "world_z": 0.0,
        "depth_meters": 10.0,
        "depth_valid": True,
    }


def test_a_landing_at_the_requested_spot_away_from_objects_passes():
    _service().validate_landing(
        requested=(10.0, 5.0), position=(10.3, 5.3), objects=[_object("person", 13.0, 7.0)]
    )


def test_a_landing_more_than_half_a_metre_from_the_requested_spot_is_refused():
    with pytest.raises(SafetyViolationError) as error:
        _service().validate_landing(requested=(10.0, 5.0), position=(10.4, 5.4), objects=[])

    assert str(error.value) == (
        "Landing site tolerance violated: the drone is 0.6 m from the requested spot "
        "(10.0, 5.0); at most 0.5 m allowed"
    )


def test_a_landing_without_a_requested_spot_passes_the_site_check():
    _service().validate_landing(requested=None, position=(40.0, -20.0), objects=[])


def test_a_landing_within_three_metres_of_an_object_is_refused():
    with pytest.raises(SafetyViolationError) as error:
        _service().validate_landing(
            requested=None, position=(1.0, 1.0), objects=[_object("person", 3.0, 3.0)]
        )

    assert str(error.value) == (
        "Landing keep-out violated: 'person' at (3.0, 3.0) is 2.8 m from the landing spot "
        "(1.0, 1.0); at least 3 m required"
    )


def test_the_keep_out_names_the_nearest_object():
    objects = [_object("car", 2.5, 0.0), _object("person", 0.0, 1.0), _object("bench", 9.0, 9.0)]

    with pytest.raises(SafetyViolationError, match="'person' at \\(0.0, 1.0\\) is 1.0 m"):
        _service().validate_landing(requested=None, position=(0.0, 0.0), objects=objects)


def test_the_keep_out_is_horizontal_only():
    _service().validate_landing(
        requested=None, position=(0.0, 0.0), objects=[_object("person", 3.1, 0.0)]
    )


def test_the_keep_out_is_measured_from_the_requested_spot_when_there_is_one():
    _service().validate_landing(
        requested=(3.1, 0.0), position=(2.7, 0.0), objects=[_object("person", 0.0, 0.0)]
    )


def test_objects_without_a_position_are_ignored_by_the_keep_out():
    depthless = {
        "id": 0,
        "label": "person",
        "confidence": 0.9,
        "world_x": None,
        "world_y": None,
        "world_z": None,
        "depth_meters": None,
        "depth_valid": False,
    }

    _service().validate_landing(requested=None, position=(0.0, 0.0), objects=[depthless])


def test_the_site_check_comes_before_the_keep_out():
    with pytest.raises(SafetyViolationError, match="^Landing site tolerance violated"):
        _service().validate_landing(
            requested=(5.0, 0.0), position=(0.0, 0.0), objects=[_object("person", 0.0, 0.0)]
        )
