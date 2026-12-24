"""Prompt seam: the planner-executor system prompt states the Origin and the configured limits."""

import math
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
        "- Never plan a waypoint or takeoff altitude outside these limits"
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
        "- Never plan a waypoint or takeoff altitude outside these limits"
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
        "- Never plan a waypoint or takeoff altitude outside these limits"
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
        "- Never plan a waypoint or takeoff altitude outside these limits"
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


def test_the_schema_and_the_example_have_the_plan_keys_with_the_verdict_in_one_order():
    prompt = _prompt(PeaceSettings(_env_file=None))

    schema, example = re.findall(r"```json\n(.*?)```", prompt, re.DOTALL)
    for block in (schema, example):
        assert re.findall(r'^  "(\w+)":', block, re.MULTILINE) == [
            "reasoning",
            "verdict",
            "steps",
            "safety_checks",
        ]
    assert '"verdict": "execute | failed | aborted",' in schema
    assert '"verdict": "execute",' in example


def test_the_intro_says_the_planner_is_asked_again_only_after_a_failure():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert prompt.split("\n\n", 1)[0] == (
        "You are a drone mission planner. Given a user request and the current world context, "
        "write a plan: an ordered list of tool calls that an executor runs one by one without "
        "consulting you. If a step fails or your answer is not a valid plan, you are asked "
        "again with the calls that succeeded, the failure, the calls that remain and the "
        "current world context; answer with a revised plan that continues from where "
        "execution stopped, or with a verdict that ends the mission."
    )


def test_the_prompt_ends_by_forbidding_markdown_fences():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert prompt.rstrip().endswith("```\n\nReturn only the JSON object, with no markdown fences.")


def test_objects_without_depth_are_explained_as_out_of_depth_range_not_a_sensor_failure():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert _section(prompt, "DETECTED OBJECTS") == (
        "Each detected object is marked:\n"
        '- "valid position": its coordinates are reliable\n'
        '- "position unknown": no depth was found behind the object (often too far away); '
        "never navigate to it or use its position \u2014 approach it first\n"
        "Objects never move; only the drone does."
    )


def test_the_planner_lands_only_when_the_user_asks():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert "\n2. Plan a land step only when the user asks for landing.\n" in _section(
        prompt, "MISSION RULES"
    )


def test_a_clarification_question_is_a_failed_verdict():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert (
        "4. If multiple objects of the same type exist and the user has not specified which "
        'one, ask for clarification by setting verdict to "failed" and reasoning to start with '
        '"Question:".'
    ) in _section(prompt, "MISSION RULES")


def test_the_rules_say_when_to_give_each_verdict():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert _section(prompt, "MISSION RULES").endswith(
        '5. Set verdict to "failed" when the mission cannot be done (e.g. the target is not '
        'there, or the query asks for something the drone cannot do), or to "aborted" when it '
        "must not go on (e.g. it would break a safety limit, the only route crosses a No-fly zone, "
        "or the query asks to enter one); reasoning then states why, and no step is executed. "
        'Otherwise set verdict to "execute" and give at least one step.'
    )


def test_coordinate_frame_is_measured_from_the_origin_and_launch_is_the_origin():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert _section(prompt, "COORDINATE FRAME") == (
        "Local ENU (East-North-Up) frame in metres, measured from the Origin, the point where "
        "the drone's position estimate started. The Origin stays fixed for the whole mission:\n"
        "- x = East, y = North\n"
        "- z = altitude, the height above the Origin (e.g. z=5.0 means 5 m above the Origin)\n"
        "- yaw = heading in degrees, 0° = facing east (+x), "
        "positive = counter-clockwise (toward north)\n"
        'The launch point is the Origin: "return to launch" '
        'or "return to the take-off location" means waypoint(x=0, y=0).\n'
        "forward/backward/left/right convert the current heading themselves."
    )
    assert not re.search(r"\bhome\b", prompt, re.IGNORECASE)


@pytest.mark.parametrize(
    ("on_ground", "shown"), [(True, "True"), (False, "False"), (None, "unknown")]
)
def test_robot_state_block_shows_whether_the_robot_is_on_the_ground(on_ground, shown):
    robot_state = RobotState(
        position_z=0.2, flight_mode="AUTO.LAND", armed=True, on_ground=on_ground
    )

    context = build_context(robot_state, _NO_SCENE, [], [], now=0.0, scene_now=0.0)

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

    context = build_context(robot_state, _NO_SCENE, [], [], now=0.0, scene_now=0.0)

    assert context.split("\n\n")[0] == (
        f"Position: (1.00m, 0.00m, 6.00m), Height Above Ground: {shown}, Yaw=0.0°\n"
        "Flight Mode: OFFBOARD, Armed: True, On Ground: False"
    )


def test_the_heading_in_radians_is_shown_as_yaw_in_degrees():
    robot_state = RobotState(timestamp=5.0, heading=math.radians(-123.46))

    context = build_context(robot_state, _NO_SCENE, [robot_state], [], now=10.0, scene_now=10.0)

    assert "Yaw=-123.5°\n" in context
    assert "  yaw=-123°  " in context


def test_robot_state_history_rows_show_height_above_ground_or_unknown():
    history = [
        RobotState(
            timestamp=5.0,
            position_z=6.0,
            height_above_ground=2.04,
            flight_mode="OFFBOARD",
            armed=False,
        ),
        RobotState(timestamp=8.0, position_z=6.0, flight_mode="OFFBOARD", armed=False),
    ]

    context = build_context(RobotState(), _NO_SCENE, history, [], now=10.0, scene_now=10.0)

    assert context.split("\n\n")[-1] == (
        "--- Robot State History (oldest → newest) ---\n"
        "t-5s  pos=(0.0,0.0,6.0)m  height_above_ground=2.0m  yaw=0°  mode=OFFBOARD  armed=False\n"
        "t-2s  pos=(0.0,0.0,6.0)m  height_above_ground=unknown  yaw=0°  mode=OFFBOARD  "
        "armed=False\n"
        "--- End of History ---"
    )


def test_an_unknown_armed_flag_shows_as_unknown():
    # A Link loss: armed and flight mode unknown, the pose kept.
    lost = RobotState(timestamp=5.0, position_z=6.0)

    context = build_context(lost, _NO_SCENE, [lost], [], now=10.0, scene_now=10.0)

    assert context.split("\n\n")[0].endswith(
        "Flight Mode: UNKNOWN, Armed: unknown, On Ground: unknown"
    )
    assert context.split("\n\n")[-1].splitlines()[1].endswith("mode=?  armed=unknown")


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


def test_live_objects_without_depth_have_an_unknown_position_and_no_coordinates():
    scene = Scene(timestamp=1.0, summary="", objects=[_PERSON, _DEPTHLESS_CAR])

    context = build_context(RobotState(), scene, [], [], now=1.0, scene_now=1.0)

    assert context.split("\n\n")[1] == (
        "Detected Objects:\n"
        "1. person at (3.0m, 4.0m) - valid position, confidence=90%\n"
        "2. car - position unknown (no depth behind it, e.g. beyond depth range), confidence=80%"
    )


def test_scene_history_rows_are_relative_to_the_ros_clock_and_robot_rows_to_the_wall_clock():
    past_state = RobotState(timestamp=1_700_000_090.0)
    past_scene = Scene(timestamp=40.0, summary="", objects=[_PERSON])

    context = build_context(
        RobotState(), _NO_SCENE, [past_state], [past_scene], now=1_700_000_100.0, scene_now=43.0
    )

    assert "t-10s  pos=(0.0,0.0,0.0)m" in context
    assert "t-3s  person at (3.0m, 4.0m)" in context


def test_history_objects_without_depth_have_an_unknown_position_and_no_coordinates():
    past = Scene(timestamp=5.0, summary="", objects=[_PERSON, _DEPTHLESS_CAR])

    context = build_context(RobotState(), _NO_SCENE, [], [past], now=10.0, scene_now=10.0)

    assert context.split("\n\n")[-1] == (
        "--- Scene History (oldest → newest) ---\n"
        "t-5s  person at (3.0m, 4.0m), car (position unknown)\n"
        "--- End of History ---"
    )


def test_the_tools_are_listed_with_their_signatures_and_one_speed_note():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert _section(prompt, "AVAILABLE TOOLS").splitlines() == [
        "speed is in m/s; None = the fastest speed allowed.",
        "",
        "## Movement",
        (
            "- forward(dist: float = 0.5, speed: float | None = None) — move forward dist metres "
            "relative to current heading"
        ),
        (
            "- backward(dist: float = 0.5, speed: float | None = None) — move backward dist metres "
            "relative to current heading"
        ),
        (
            "- left(dist: float = 0.5, speed: float | None = None) — move left dist metres "
            "relative to current heading"
        ),
        (
            "- right(dist: float = 0.5, speed: float | None = None) — move right dist metres "
            "relative to current heading"
        ),
        (
            "- up(dist: float = 0.5, speed: float | None = None) — move up dist metres "
            "(increase altitude)"
        ),
        (
            "- down(dist: float = 0.5, speed: float | None = None) — move down dist metres "
            "(decrease altitude)"
        ),
        (
            "- rotate(degrees: float) — rotate by degrees relative to current heading "
            "(positive = counter-clockwise)"
        ),
        (
            "- waypoint(x: float, y: float, z: float | None = None, yaw: float | None = None, "
            "tolerance: float = 0.5, speed: float | None = None) — move to an absolute position; "
            "x and y are always required (give the current x and y to change only the altitude); "
            "z = altitude (None = keep current altitude); yaw in degrees (None = keep current "
            "heading)"
        ),
        "",
        "## Objects",
        (
            "- navigate_to_object(label: str, stop_distance: float = 2.0, z: float | None = None, "
            "tolerance: float = 0.5, speed: float | None = None) — move toward a detected object "
            "and stop stop_distance metres short; z = cruise altitude (None = current altitude)"
        ),
        (
            "- localize_object(label: str, x: float | None = None, y: float | None = None, "
            "z: float | None = None) — rotate a full turn in 10° steps until the labeled object "
            "is detected; x/y/z = position to fly to first and scan from (None = current position)"
        ),
        "",
        (
            "The label argument must be one of these labels, spelled exactly as listed; map the "
            "user's words to the matching label (e.g. human -> person, automobile -> car):"
        ),
        ", ".join(LABEL_VOCABULARY),
        "",
        "## Flight",
        (
            "- takeoff(altitude: float = 3.0) — arm if needed, then climb to altitude metres in "
            "OFFBOARD mode"
        ),
        (
            "- land(x: float | None = None, y: float | None = None) — land at the given position "
            "(None = current position)"
        ),
        "- arm() — arm the motors",
        "- disarm() — disarm the motors",
    ]
