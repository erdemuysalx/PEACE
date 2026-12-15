"""Constraint service seam: the landing check, fed objects as the Observation node holds them."""

import pytest

from peace.exceptions import SafetyViolationError
from peace.services.constraint_enforcement_service import ConstraintEnforcementService


def _service() -> ConstraintEnforcementService:
    return ConstraintEnforcementService(
        min_clearance=0.5, max_altitude=50.0, horizontal_limit=100.0
    )


# ── Altitude pre-check: minimum clearance and ceiling ─────────────────────────
# Over a 4 m roof the drone at altitude 6 m measures 2 m height above ground (ground at 4 m);
# over a 10 m deep quarry the drone at altitude 2 m measures 12 m (ground at -10 m).
# Raised targets end 0.2 m above the 0.5 m minimum clearance.
_RAISED = "minimum clearance of 0.5 m above the ground plus a 0.2 m margin"


@pytest.mark.parametrize(
    ("altitude", "height_above_ground", "z", "expected"),
    [
        (6.0, 2.0, 3.0, (4.7, _RAISED)),
        (6.0, 2.0, 4.6, (4.7, _RAISED)),
        (6.0, 2.0, 4.7, (4.7, "")),
        (6.0, 2.0, 5.0, (5.0, "")),
        (6.0, 2.0, 60.0, (50.0, "ceiling of 50 m above the Origin")),
        (2.0, 12.0, 45.0, (40.0, "ceiling of 50 m above the ground")),
        (2.0, 12.0, -9.8, (-9.3, _RAISED)),
        (5.0, 5.0, 60.0, (50.0, "ceiling of 50 m above the Origin")),
        (49.9, 0.4, 49.0, (50.0, _RAISED)),
    ],
    ids=[
        "roof-floor",
        "roof-within-margin",
        "roof-on-margin",
        "roof-ok",
        "roof-ceiling",
        "quarry-ceiling",
        "quarry-floor",
        "flat-ceiling",
        "margin-capped-by-ceiling",
    ],
)
def test_a_target_is_clamped_by_the_ground_under_the_drone_and_the_stricter_ceiling(
    altitude, height_above_ground, z, expected
):
    assert _service().clamp_altitude(z, altitude, height_above_ground) == expected


def test_a_minimum_clearance_above_the_ceiling_is_refused():
    # Ground at 49.8 m: 0.5 m above it is 50.3 m, above the 50 m ceiling.
    with pytest.raises(SafetyViolationError) as error:
        _service().clamp_altitude(40.0, altitude=50.0, height_above_ground=0.2)

    assert str(error.value) == (
        "Minimum clearance and ceiling conflict: 0.5 m above the ground at 49.8 m is above "
        "the ceiling of 50 m above the Origin"
    )


@pytest.mark.parametrize(
    ("height_above_ground", "breach"), [(None, False), (0.49, True), (0.5, False), (3.0, False)]
)
def test_a_breach_is_a_measured_height_above_ground_below_the_minimum_clearance(
    height_above_ground, breach
):
    assert _service().is_breach(height_above_ground) is breach


def test_the_recovery_altitude_is_the_margin_above_the_minimum_clearance_over_the_ground():
    # Altitude 6 m over a 4.8 m roof: 4.8 + 0.5 + 0.2.
    assert _service().recovery_altitude(altitude=6.0, height_above_ground=1.2) == pytest.approx(5.5)


def test_a_descent_with_unknown_height_above_ground_is_refused():
    with pytest.raises(SafetyViolationError) as error:
        _service().clamp_altitude(3.0, altitude=6.0, height_above_ground=None)

    assert str(error.value) == (
        "Height above ground unknown: descending from 6.0 m to 3.0 m is refused"
    )


@pytest.mark.parametrize(
    ("z", "expected"),
    [
        (6.0, (6.0, "")),
        (5.95, (5.95, "")),
        (8.0, (8.0, "")),
        (60.0, (50.0, "ceiling of 50 m above the Origin")),
    ],
    ids=["level", "level-within-hover-noise", "climb", "climb-above-ceiling"],
)
def test_level_and_climbing_targets_with_unknown_height_above_ground_get_the_altitude_ceiling(
    z, expected
):
    assert _service().clamp_altitude(z, altitude=6.0, height_above_ground=None) == expected


# ── Landing ───────────────────────────────────────────────────────────────────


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
