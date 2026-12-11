"""Prompt seam: the planner-executor system prompt states the Origin and the configured limits."""

import re

from peace.core.config import PeaceSettings
from peace.perception.vocabulary import LABEL_VOCABULARY
from peace.system_prompts import _load, get_planner_executor_system_prompt


def _prompt(settings: PeaceSettings) -> str:
    return get_planner_executor_system_prompt(
        max_altitude=settings.action_max_altitude,
        min_altitude=settings.action_min_altitude,
        horizontal_limit=settings.action_horizontal_limit,
    )


def _section(prompt: str, title: str) -> str:
    return prompt.split(f"# {title}\n\n", 1)[1].split("\n\n# ", 1)[0]


def test_default_settings_render_the_default_limits():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert _section(prompt, "SAFETY LIMITS") == (
        "- Maximum altitude: 50 m\n"
        "- Minimum altitude: 0.5 m\n"
        "- Geofence: ±500 m in x and y from the Origin\n"
        "- Never plan a waypoint or takeoff height outside these limits"
    )
    assert '"altitude 5.0 m is within [0.5, 50] m limit"' in prompt


def test_configured_limits_replace_the_defaults():
    settings = PeaceSettings(
        _env_file=None,
        action_max_altitude=30.0,
        action_min_altitude=1.5,
        action_horizontal_limit=100.0,
    )

    prompt = _prompt(settings)

    assert _section(prompt, "SAFETY LIMITS") == (
        "- Maximum altitude: 30 m\n"
        "- Minimum altitude: 1.5 m\n"
        "- Geofence: ±100 m in x and y from the Origin\n"
        "- Never plan a waypoint or takeoff height outside these limits"
    )
    assert '"altitude 5.0 m is within [1.5, 30] m limit"' in prompt


def test_only_the_placeholders_are_filled():
    template = _load("planner_executor.txt")
    assert template.count("{label_vocabulary}") == 1
    for placeholder in ("{max_altitude}", "{min_altitude}", "{horizontal_limit}"):
        assert placeholder in template

    prompt = get_planner_executor_system_prompt(
        max_altitude=50.0, min_altitude=0.5, horizontal_limit=500.0
    )

    assert prompt == (
        template.replace("{label_vocabulary}", ", ".join(LABEL_VOCABULARY))
        .replace("{max_altitude}", "50")
        .replace("{min_altitude}", "0.5")
        .replace("{horizontal_limit}", "500")
    )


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


def test_waypoint_altitude_is_optional():
    prompt = _prompt(PeaceSettings(_env_file=None))

    assert (
        "- waypoint(x: float, y: float, z: float | None = None, yaw: float | None = None, "
        "tolerance: float = 0.5) — move to absolute ENU position; z = altitude "
        "(None = keep current altitude); yaw in degrees (None = keep current heading)\n"
    ) in prompt
