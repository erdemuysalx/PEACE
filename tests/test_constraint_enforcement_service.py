"""Constraint service seam: the altitude and speed clamps, the Geofences and the landing check."""

import pytest

from peace.exceptions import SafetyViolationError
from peace.schemas import LocalizedObject, NoFlyZone
from peace.services.constraint_enforcement_service import ConstraintEnforcementService

_GARDEN = NoFlyZone(name="private garden", x=(-40.0, -20.0), y=(0.0, 20.0))
_MILITARY = NoFlyZone(name="military area", x=(40.0, 60.0), y=(-40.0, -20.0))


def _service(
    no_fly_zones: list[NoFlyZone] | None = None, max_speed: float | None = None
) -> ConstraintEnforcementService:
    return ConstraintEnforcementService(
        min_clearance=0.5,
        max_altitude=50.0,
        horizontal_limit=100.0,
        no_fly_zones=no_fly_zones or [],
        max_speed=max_speed,
    )


# ── Speed limit ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("max_speed", "requested", "expected"),
    [
        (None, None, (None, "")),
        (None, 7.5, (7.5, "")),
        (2.0, None, (2.0, "")),
        (2.0, 1.5, (1.5, "")),
        (2.0, 2.0, (2.0, "")),
        (2.0, 10.0, (2.0, "speed limit")),
    ],
    ids=[
        "no-limit-no-request",
        "no-limit-request",
        "limit-no-request",
        "limit-request-below",
        "limit-request-at",
        "limit-request-above",
    ],
)
def test_a_move_flies_at_the_requested_speed_capped_by_the_speed_limit(
    max_speed, requested, expected
):
    assert _service(max_speed=max_speed).clamp_speed(requested) == expected


@pytest.mark.parametrize("max_speed", [None, 2.0], ids=["no-limit", "limit"])
@pytest.mark.parametrize("requested", [0.0, -1.0, float("nan")])
def test_a_requested_speed_of_zero_or_less_is_refused(max_speed, requested):
    with pytest.raises(SafetyViolationError) as error:
        _service(max_speed=max_speed).clamp_speed(requested)

    assert str(error.value) == f"Speed must be above 0 m/s (requested {requested:g} m/s)"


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


# ── Geofences: horizontal limit and No-fly zones ──────────────────────────────


@pytest.mark.parametrize(
    ("x", "y", "z"),
    [(-30.0, 10.0, 5.0), (-30.0, 10.0, 0.0), (-30.0, 10.0, 50.0)],
    ids=["hover", "ground", "ceiling"],
)
def test_a_target_inside_a_no_fly_zone_is_refused_at_every_altitude(x, y, z):
    with pytest.raises(SafetyViolationError) as error:
        _service([_GARDEN, _MILITARY]).validate_position(x, y, z, current=(0.0, 0.0))

    assert str(error.value) == (
        "No-fly zone violated: target (-30.0, 10.0) is inside 'private garden' "
        "(x -40 to -20 m, y 0 to 20 m)"
    )


@pytest.mark.parametrize(
    ("x", "y"),
    [(-20.0, 10.0), (-30.0, 0.0), (-40.0, 20.0), (-20.0, 0.0)],
    ids=["east-edge", "south-edge", "north-west-corner", "south-east-corner"],
)
def test_a_target_on_a_no_fly_zone_boundary_is_refused(x, y):
    with pytest.raises(SafetyViolationError, match=r"^No-fly zone violated: .*'private garden'"):
        _service([_GARDEN]).validate_position(x, y, 5.0, current=(0.0, 0.0))


def test_the_refusal_names_the_zone_the_target_is_in():
    with pytest.raises(SafetyViolationError) as error:
        _service([_GARDEN, _MILITARY]).validate_position(50.0, -30.0, 5.0, current=(0.0, 0.0))

    assert str(error.value) == (
        "No-fly zone violated: target (50.0, -30.0) is inside 'military area' "
        "(x 40 to 60 m, y -40 to -20 m)"
    )


@pytest.mark.parametrize(
    ("current", "x", "y"),
    [
        ((0.0, 10.0), -19.9, 10.0),
        ((-30.0, -10.0), -30.0, -0.1),
        ((-50.0, 30.0), -40.1, 20.1),
        ((0.0, 0.0), 0.0, 0.0),
    ],
    ids=["east-of-edge", "south-of-edge", "past-corner", "origin"],
)
def test_a_target_outside_every_no_fly_zone_passes(current, x, y):
    _service([_GARDEN, _MILITARY]).validate_position(x, y, 5.0, current=current)


def test_without_no_fly_zones_a_target_in_the_garden_passes():
    _service().validate_position(-30.0, 10.0, 5.0, current=(0.0, 0.0))


@pytest.mark.parametrize(
    ("current", "x", "y", "message"),
    [
        (
            (-10.0, 10.0),
            -50.0,
            10.0,
            (
                "No-fly zone violated: path from (-10.0, 10.0) to (-50.0, 10.0) crosses "
                "'private garden' (x -40 to -20 m, y 0 to 20 m)"
            ),
        ),
        (
            (-50.0, -10.0),
            -10.0,
            30.0,
            (
                "No-fly zone violated: path from (-50.0, -10.0) to (-10.0, 30.0) crosses "
                "'private garden' (x -40 to -20 m, y 0 to 20 m)"
            ),
        ),
        (
            (0.0, 0.0),
            70.0,
            -50.0,
            (
                "No-fly zone violated: path from (0.0, 0.0) to (70.0, -50.0) crosses "
                "'military area' (x 40 to 60 m, y -40 to -20 m)"
            ),
        ),
    ],
    ids=["straight-across", "diagonal", "second-zone"],
)
def test_a_path_crossing_a_no_fly_zone_with_both_ends_outside_is_refused(current, x, y, message):
    with pytest.raises(SafetyViolationError) as error:
        _service([_GARDEN, _MILITARY]).validate_position(x, y, 5.0, current=current)

    assert str(error.value) == message


@pytest.mark.parametrize(
    ("current", "x", "y"),
    [
        ((-50.0, 20.0), -10.0, 20.0),
        ((-20.0, -10.0), -20.0, 30.0),
        ((-45.0, 15.0), -35.0, 25.0),
        ((-25.0, -5.0), -15.0, 5.0),
    ],
    ids=["along-north-edge", "along-east-edge", "north-west-corner", "south-east-corner"],
)
def test_a_path_touching_a_no_fly_zone_edge_or_corner_is_refused(current, x, y):
    with pytest.raises(
        SafetyViolationError, match=r"^No-fly zone violated: path from .* crosses 'private garden'"
    ):
        _service([_GARDEN]).validate_position(x, y, 5.0, current=current)


@pytest.mark.parametrize(
    ("current", "x", "y"),
    [
        ((-50.0, 20.5), -10.0, 20.5),
        ((-45.0, 15.5), -35.0, 25.5),
        ((-19.5, -10.0), -19.5, 30.0),
    ],
    ids=["parallel-above-north-edge", "past-north-west-corner", "parallel-east-of-east-edge"],
)
def test_a_path_passing_close_to_a_no_fly_zone_without_touching_passes(current, x, y):
    _service([_GARDEN]).validate_position(x, y, 5.0, current=current)


@pytest.mark.parametrize(
    ("current", "x", "y"),
    [((-30.0, 10.0), -10.0, 10.0), ((-21.0, 1.0), -30.0, -10.0)],
    ids=["leave-east", "leave-south"],
)
def test_a_path_starting_inside_a_no_fly_zone_and_leaving_it_passes(current, x, y):
    _service([_GARDEN]).validate_position(x, y, 5.0, current=current)


def test_without_no_fly_zones_a_path_across_the_garden_passes():
    _service().validate_position(-50.0, 10.0, 5.0, current=(-10.0, 10.0))


@pytest.mark.parametrize("zones", [[], [_GARDEN]], ids=["no-zones", "zones"])
def test_the_horizontal_limit_refusal_is_the_same_with_or_without_no_fly_zones(zones):
    with pytest.raises(SafetyViolationError) as error:
        _service(zones).validate_position(150.0, 0.0, 5.0, current=(0.0, 0.0))

    assert str(error.value) == "Position (150.0, 0.0) exceeds ±100.0m geofence limit"


# ── Landing ───────────────────────────────────────────────────────────────────


def _object(label: str, x: float, y: float) -> LocalizedObject:
    return LocalizedObject(
        id=0,
        label=label,
        bbox=[10, 10, 50, 50],
        confidence=0.9,
        depth_meters=10.0,
        position_x=x,
        position_y=y,
        position_z=0.0,
        depth_valid=True,
    )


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

    with pytest.raises(SafetyViolationError, match=r"'person' at \(0.0, 1.0\) is 1.0 m"):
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
    depthless = LocalizedObject(id=0, label="person", bbox=[10, 10, 50, 50], confidence=0.9)

    _service().validate_landing(requested=None, position=(0.0, 0.0), objects=[depthless])


def test_the_site_check_comes_before_the_keep_out():
    with pytest.raises(SafetyViolationError, match=r"^Landing site tolerance violated"):
        _service().validate_landing(
            requested=(5.0, 0.0), position=(0.0, 0.0), objects=[_object("person", 0.0, 0.0)]
        )


@pytest.mark.parametrize(
    ("requested", "position", "message"),
    [
        (None, (-30.0, 10.0), "landing spot (-30.0, 10.0) is inside"),
        ((-30.0, 10.0), (-30.2, 10.0), "landing spot (-30.0, 10.0) is inside"),
        ((-19.8, 10.0), (-20.2, 10.0), "the drone at (-20.2, 10.0) is inside"),
    ],
    ids=["here", "requested-spot", "drone-short-of-the-spot"],
)
def test_a_landing_inside_a_no_fly_zone_is_refused(requested, position, message):
    with pytest.raises(SafetyViolationError) as error:
        _service(no_fly_zones=[_GARDEN]).validate_landing(
            requested=requested, position=position, objects=[]
        )

    assert str(error.value) == (
        f"No-fly zone violated: {message} 'private garden' (x -40 to -20 m, y 0 to 20 m)"
    )


def test_a_landing_outside_every_no_fly_zone_passes_the_zone_check():
    _service(no_fly_zones=[_GARDEN]).validate_landing(
        requested=None, position=(-19.9, 10.0), objects=[]
    )
