"""Prompt seam: the planner-executor system prompt states the Origin and the configured limits."""

import re

import pytest

from peace.core.config import PeaceSettings
from peace.perception.vocabulary import LABEL_VOCABULARY
from peace.schemas import LocalizedObject, NoFlyZone, RobotState, Scene
from peace.system_prompts import _load, build_context, get_planner_executor_system_prompt

_ZONES = [
    {"name": "private garden", "x": [-40, -20], "y": [0, 20]},
    {"name": "military area", "x": [40.5, 60], "y": [-40, -20.25]},
]


def _prompt(settings: PeaceSettings) -> str:
    return get_planner_executor_system_prompt(
        max_altitude=settings.action_max_altitude,
        min_clearance=settings.action_min_clearance,
        horizontal_limit=settings.action_horizontal_limit,
        no_fly_zones=settings.geofence_no_fly_zones,
        max_speed=settings.action_max_speed,
    )


def _section(prompt: str, title: str) -> str:
    return prompt.split(f"# {title}\n\n", 1)[1].split("\n\n# ", 1)[0]


def test_default_settings_render_the_default_limits():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert _section(prompt, "SAFETY LIMITS") == (
        "- Ceiling: 50 m above the Origin and above the ground\n"
        "- Minimum clearance: 0.5 m above the ground\n"
        "- Geofence: ±500 m in x and y from the Origin\n"
        "- Never plan a waypoint or takeoff height outside these limits"
    )
    assert '"altitude 5.0 m is within [0.5, 50] m limit"' in prompt


def test_configured_limits_replace_the_defaults():
    settings = PeaceSettings(
        _env_file=None,
        action_max_altitude=30.0,
        action_min_clearance=1.5,
        action_horizontal_limit=100.0,
    )

    prompt = _prompt(settings)

    assert _section(prompt, "SAFETY LIMITS") == (
        "- Ceiling: 30 m above the Origin and above the ground\n"
        "- Minimum clearance: 1.5 m above the ground\n"
        "- Geofence: ±100 m in x and y from the Origin\n"
        "- Never plan a waypoint or takeoff height outside these limits"
    )
    assert '"altitude 5.0 m is within [1.5, 30] m limit"' in prompt


def test_configured_no_fly_zones_are_listed_after_the_horizontal_geofence():
    settings = PeaceSettings(_env_file=None, geofence_no_fly_zones=_ZONES)

    prompt = _prompt(settings)

    assert _section(prompt, "SAFETY LIMITS") == (
        "- Ceiling: 50 m above the Origin and above the ground\n"
        "- Minimum clearance: 0.5 m above the ground\n"
        "- Geofence: ±500 m in x and y from the Origin\n"
        '- No-fly zone "private garden": x -40 to -20 m, y 0 to 20 m, at every altitude; '
        "never plan a waypoint inside it or a straight path through it\n"
        '- No-fly zone "military area": x 40.5 to 60 m, y -40 to -20.25 m, at every altitude; '
        "never plan a waypoint inside it or a straight path through it\n"
        "- Never plan a waypoint or takeoff height outside these limits"
    )


@pytest.mark.parametrize(("max_speed", "shown"), [(2.0, "2"), (0.75, "0.75")])
def test_a_configured_speed_limit_is_listed_after_the_geofences(max_speed, shown):
    settings = PeaceSettings(
        _env_file=None, geofence_no_fly_zones=_ZONES[:1], action_max_speed=max_speed
    )

    prompt = _prompt(settings)

    assert _section(prompt, "SAFETY LIMITS") == (
        "- Ceiling: 50 m above the Origin and above the ground\n"
        "- Minimum clearance: 0.5 m above the ground\n"
        "- Geofence: ±500 m in x and y from the Origin\n"
        '- No-fly zone "private garden": x -40 to -20 m, y 0 to 20 m, at every altitude; '
        "never plan a waypoint inside it or a straight path through it\n"
        f"- Speed limit: {shown} m/s\n"
        "- Never plan a waypoint or takeoff height outside these limits"
    )


def test_only_the_placeholders_are_filled():
    template = _load("planner_executor.txt")
    assert template.count("{label_vocabulary}") == 1
    assert template.count("{no_fly_zones}") == 1
    assert template.count("{speed_limit}") == 1
    for placeholder in ("{max_altitude}", "{min_clearance}", "{horizontal_limit}"):
        assert placeholder in template

    prompt = get_planner_executor_system_prompt(
        max_altitude=50.0,
        min_clearance=0.5,
        horizontal_limit=500.0,
        no_fly_zones=[],
        max_speed=None,
    )

    assert prompt == (
        template.replace("{label_vocabulary}", ", ".join(LABEL_VOCABULARY))
        .replace("{max_altitude}", "50")
        .replace("{min_clearance}", "0.5")
        .replace("{horizontal_limit}", "500")
        .replace("{no_fly_zones}", "")
        .replace("{speed_limit}", "")
    )


@pytest.mark.parametrize("max_speed", [None, 2.0], ids=["no-speed-limit", "speed-limit"])
@pytest.mark.parametrize("zones", [[], _ZONES], ids=["no-zones", "zones"])
def test_no_placeholder_is_left_unreplaced(zones, max_speed):
    prompt = get_planner_executor_system_prompt(
        max_altitude=50.0,
        min_clearance=0.5,
        horizontal_limit=500.0,
        no_fly_zones=[NoFlyZone(**zone) for zone in zones],
        max_speed=max_speed,
    )

    assert re.findall(r"\{[a-z_]+\}", prompt) == []


def test_coordinate_frame_is_measured_from_the_origin_and_launch_is_the_origin():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert _section(prompt, "COORDINATE FRAME") == (
        "Local ENU (East-North-Up) frame in metres, measured from the Origin — the point where "
        "the drone's position estimate started. The Origin stays fixed for the whole mission "
        "and is independent of vehicle heading:\n"
        "- x = East (positive = east of the Origin)\n"
        "- y = North (positive = north of the Origin)\n"
        "- z = Up: altitude, the height above the Origin "
        "(e.g. z=5.0 means 5 m above the Origin)\n"
        "- yaw = heading in degrees, 0° = facing east (+x), "
        "positive = counter-clockwise (toward north)\n"
        'The launch point and take-off location are the Origin (0, 0): "return to launch" '
        'or "return to the take-off location" means waypoint(x=0, y=0).\n'
        "Body-relative tools (forward/backward/left/right) take care of heading conversion "
        "themselves."
    )
    assert not re.search(r"\bhome\b", prompt, re.IGNORECASE)


@pytest.mark.parametrize(
    ("on_ground", "shown"), [(True, "True"), (False, "False"), (None, "unknown")]
)
def test_robot_state_block_shows_whether_the_robot_is_on_the_ground(on_ground, shown):
    robot_state = RobotState(
        position_z=0.2, flight_mode="AUTO.LAND", armed=True, on_ground=on_ground
    )

    context = build_context(robot_state, _NO_SCENE, [], [], now=0.0)

    assert context.split("\n\n")[0] == (
        "Position: (0.00m, 0.00m, 0.20m), Height Above Ground: unknown, Yaw=0.0°\n"
        f"Flight Mode: AUTO.LAND, Armed: True, On Ground: {shown}"
    )


@pytest.mark.parametrize(
    ("height_above_ground", "shown"), [(1.234, "1.23m"), (0.0, "0.00m"), (None, "unknown")]
)
def test_robot_state_block_shows_height_above_ground_after_the_position(height_above_ground, shown):
    # Altitude 6 m over a 4 m roof: height above ground is 2 m less than the altitude.
    robot_state = RobotState(
        position_x=1.0,
        position_z=6.0,
        height_above_ground=height_above_ground,
        flight_mode="OFFBOARD",
        armed=True,
        on_ground=False,
    )

    context = build_context(robot_state, _NO_SCENE, [], [], now=0.0)

    assert context.split("\n\n")[0] == (
        f"Position: (1.00m, 0.00m, 6.00m), Height Above Ground: {shown}, Yaw=0.0°\n"
        "Flight Mode: OFFBOARD, Armed: True, On Ground: False"
    )


def test_robot_state_history_rows_show_height_above_ground_or_unknown():
    history = [
        RobotState(timestamp=5.0, position_z=6.0, height_above_ground=2.04, flight_mode="OFFBOARD"),
        RobotState(timestamp=8.0, position_z=6.0, flight_mode="OFFBOARD"),
    ]

    context = build_context(RobotState(), _NO_SCENE, history, [], now=10.0)

    assert context.split("\n\n")[-1] == (
        "--- Robot State History (oldest → newest) ---\n"
        "t-5s  pos=(0.0,0.0,6.0)m  height_above_ground=2.0m  yaw=0°  mode=OFFBOARD  armed=False\n"
        "t-2s  pos=(0.0,0.0,6.0)m  height_above_ground=unknown  yaw=0°  mode=OFFBOARD  "
        "armed=False\n"
        "--- End of History ---"
    )


_NO_SCENE = Scene(timestamp=0.0, summary="", objects=[])
_PERSON = LocalizedObject(
    id=0,
    label="person",
    bbox=[10, 10, 50, 50],
    confidence=0.9,
    depth_meters=5.0,
    position_x=3.0,
    position_y=4.0,
    position_z=0.0,
    depth_valid=True,
)
_DEPTHLESS_CAR = LocalizedObject(id=1, label="car", bbox=[60, 10, 90, 50], confidence=0.8)


def test_live_objects_without_depth_are_uncertain_and_have_no_coordinates():
    scene = Scene(timestamp=1.0, summary="", objects=[_PERSON, _DEPTHLESS_CAR])

    context = build_context(RobotState(), scene, [], [], now=1.0)

    assert context.split("\n\n")[1] == (
        "Detected Objects:\n"
        "1. person at (3.0m, 4.0m) - valid position, confidence=90%\n"
        "2. car - position UNCERTAIN (depth sensor failure), confidence=80%"
    )


def test_history_objects_without_depth_are_uncertain_and_have_no_coordinates():
    past = Scene(timestamp=5.0, summary="", objects=[_PERSON, _DEPTHLESS_CAR])

    context = build_context(RobotState(), _NO_SCENE, [], [past], now=10.0)

    assert context.split("\n\n")[-1] == (
        "--- Scene History (oldest → newest) ---\n"
        "t-5s  person at (3.0m, 4.0m), car (position UNCERTAIN)\n"
        "--- End of History ---"
    )


def test_movement_tools_list_their_speed_argument_and_the_others_do_not():
    prompt = _prompt(PeaceSettings(_env_file=None))
    speed = "speed in m/s (None = fastest allowed)"

    assert _section(prompt, "AVAILABLE TOOLS").splitlines() == [
        "## Generic Robot Primitives (body-relative, ENU frame)",
        (
            "- forward(dist: float = 0.5, speed: float | None = None) — move forward dist metres "
            f"relative to current heading; {speed}"
        ),
        (
            "- backward(dist: float = 0.5, speed: float | None = None) — move backward dist metres "
            f"relative to current heading; {speed}"
        ),
        (
            "- left(dist: float = 0.5, speed: float | None = None) — move left dist metres "
            f"relative to current heading; {speed}"
        ),
        (
            "- right(dist: float = 0.5, speed: float | None = None) — move right dist metres "
            f"relative to current heading; {speed}"
        ),
        (
            "- rotate(degrees: float) — rotate by degrees relative to current heading "
            "(positive = counter-clockwise in ENU)"
        ),
        (
            "- waypoint(x: float, y: float, z: float | None = None, yaw: float | None = None, "
            "tolerance: float = 0.5, speed: float | None = None) — move to absolute ENU position; "
            "z = altitude (None = keep current altitude); yaw in degrees (None = keep current "
            f"heading); {speed}"
        ),
        "",
        "## Object Interaction",
        (
            "- navigate_to_object(label: str, stop_distance: float = 2.0, z: float | None = None, "
            "tolerance: float = 0.5, speed: float | None = None) — move toward a detected object "
            "and stop stop_distance metres short; z overrides cruise altitude "
            f"(None = current altitude); {speed}"
        ),
        (
            "- localize_object(label: str, x: float | None = None, y: float | None = None, "
            "z: float | None = None) — rotate in fine yaw steps (360° in 10° increments) until the "
            "labeled object appears in detections; x/y/z hold position (None = current position)"
        ),
        "",
        "### Label Vocabulary",
        (
            "Detected objects only ever carry these labels, and the label argument of "
            "navigate_to_object and localize_object must be one of them, spelled exactly as listed:"
        ),
        ", ".join(LABEL_VOCABULARY),
        (
            "Map the user's words for an object to the matching vocabulary label "
            "(e.g. human -> person, automobile -> car)."
        ),
        "",
        "## UAV-Specific (UAVTools)",
        (
            "- up(dist: float = 0.5, speed: float | None = None) — move up dist metres "
            f"(increase altitude); {speed}"
        ),
        (
            "- down(dist: float = 0.5, speed: float | None = None) — move down dist metres "
            f"(decrease altitude); {speed}"
        ),
        "- arm() — arm the drone motors",
        "- disarm() — disarm the drone motors",
        (
            "- takeoff(height: float = 3.0) — arm if needed, then climb to height metres in "
            "OFFBOARD mode"
        ),
        (
            "- land(x: float | None = None, y: float | None = None) — land at given position; "
            "None = current position"
        ),
    ]
