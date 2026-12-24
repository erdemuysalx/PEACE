"""
Prompt templates for PEACE.

System prompts are stored as .txt files under system_prompts/ and loaded at
import time. Helper functions format the live robot state and latest Scene into
context strings.
"""

import math
from collections.abc import Sequence
from pathlib import Path

from peace.perception.vocabulary import LABEL_VOCABULARY
from peace.schemas import LocalizedObject, NoFlyZone, RobotState, Scene

_PROMPTS_DIR = Path(__file__).parent


def _load(name: str) -> str:
    """Read and return a prompt file from the system_prompts directory."""
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def _load_with_vocabulary(name: str) -> str:
    """Read a prompt file and fill its `{label_vocabulary}` placeholder."""
    # str.replace, not str.format: the prompts' JSON examples contain literal braces.
    return _load(name).replace("{label_vocabulary}", ", ".join(LABEL_VOCABULARY))


VLM_DETECTOR_PROMPT = _load_with_vocabulary("vlm_detector.txt")
_PLANNER_EXECUTOR_TEMPLATE = _load_with_vocabulary("planner_executor.txt")


# HELPER FUNCTIONS


def get_vlm_detector_prompt() -> str:
    """Return the VLM detector's prompt, with the label vocabulary filled in."""
    return VLM_DETECTOR_PROMPT


def get_planner_executor_system_prompt(
    *,
    max_altitude: float,
    min_clearance: float,
    horizontal_limit: float,
    no_fly_zones: Sequence[NoFlyZone],
    max_speed: float | None,
) -> str:
    """
    Return the planner-executor system prompt with the safety limits filled in.

    Args:
        max_altitude: Ceiling, in metres.
        min_clearance: Minimum clearance (lowest height above ground), in metres.
        horizontal_limit: Geofence half-width in x and y around the Origin, in metres.
        no_fly_zones: No-fly zones, one line each after the horizontal Geofence; an empty list
            adds no line.
        max_speed: Speed limit, in m/s, as a line after the Geofences; None adds no line.

    Returns:
        The prompt with the label vocabulary and every limit placeholder replaced.
    """
    # Same plain replacement as the vocabulary; :g renders 50.0 as "50" and 0.5 as "0.5".
    return (
        _PLANNER_EXECUTOR_TEMPLATE.replace("{max_altitude}", f"{max_altitude:g}")
        .replace("{min_clearance}", f"{min_clearance:g}")
        .replace("{horizontal_limit}", f"{horizontal_limit:g}")
        .replace("{no_fly_zones}", "".join(_format_no_fly_zone(zone) for zone in no_fly_zones))
        .replace("{speed_limit}", _format_speed_limit(max_speed))
    )


def _format_no_fly_zone(zone: NoFlyZone) -> str:
    """Render one No-fly zone as a prompt line, with the newline that precedes it."""
    return (
        f'\n- No-fly zone "{zone.name}": x {zone.x[0]:g} to {zone.x[1]:g} m, '
        f"y {zone.y[0]:g} to {zone.y[1]:g} m, at every altitude; "
        "never plan a waypoint inside it or a straight path through it"
    )


def _format_speed_limit(max_speed: float | None) -> str:
    """Render the Speed limit as a prompt line with the newline before it, or "" without one."""
    if max_speed is None:
        return ""
    return f"\n- Speed limit: {max_speed:g} m/s"


def _format_objects(objects: list[LocalizedObject]) -> str:
    """Format Localized objects into a human-readable summary."""
    if not objects:
        return "No objects detected"
    lines = []
    for i, obj in enumerate(objects, 1):
        position = (
            f" at ({obj.position_x:.1f}m, {obj.position_y:.1f}m) - valid position"
            if obj.depth_valid
            else " - position unknown (no depth behind it, e.g. beyond depth range)"
        )
        lines.append(f"{i}. {obj.label}{position}, confidence={obj.confidence:.0%}")
    return "\n".join(lines)


def _relative_time(timestamp: float, now: float) -> str:
    """Render a snapshot time as whole seconds before now, e.g. `t-25s`."""
    return f"t-{round(now - timestamp)}s"


def _format_height_above_ground(height_above_ground: float | None, decimals: int) -> str:
    """Render the height above ground in metres, or `unknown` without a reading."""
    if height_above_ground is None:
        return "unknown"
    return f"{height_above_ground:.{decimals}f}m"


def _format_flag(flag: bool | None) -> str:
    """Render a Robot state flag as `True`/`False`, or `unknown` when it is None."""
    return "unknown" if flag is None else str(flag)


def _format_robot_state_history(history: list[RobotState], now: float) -> str:
    """Format robot-state snapshots as one row each: position, height above ground, yaw, mode."""
    lines = ["--- Robot State History (oldest → newest) ---"]
    for snap in history:
        lines.append(
            f"{_relative_time(snap.timestamp, now)}  "
            f"pos=({snap.position_x:.1f},{snap.position_y:.1f},{snap.position_z:.1f})m  "
            f"height_above_ground={_format_height_above_ground(snap.height_above_ground, 1)}  "
            f"yaw={math.degrees(snap.heading):.0f}°  "
            f"mode={snap.flight_mode or '?'}  "
            f"armed={_format_flag(snap.armed)}"
        )
    lines.append("--- End of History ---")
    return "\n".join(lines)


def _format_scene_history(history: list[Scene], now: float) -> str:
    """Format past Scenes as one row each: every object's label and position."""
    lines = ["--- Scene History (oldest → newest) ---"]
    for snap in history:
        objects = (
            ", ".join(
                f"{obj.label} at ({obj.position_x:.1f}m, {obj.position_y:.1f}m)"
                if obj.depth_valid
                else f"{obj.label} (position unknown)"
                for obj in snap.objects
            )
            or "No objects detected"
        )
        lines.append(f"{_relative_time(snap.timestamp, now)}  {objects}")
    lines.append("--- End of History ---")
    return "\n".join(lines)


def _format_robot_state_block(robot_state: RobotState) -> str:
    """Format the robot state (position, height above ground, orientation, status) into a block."""
    return (
        f"Position: ({robot_state.position_x:.2f}m, {robot_state.position_y:.2f}m, "
        f"{robot_state.position_z:.2f}m), "
        f"Height Above Ground: {_format_height_above_ground(robot_state.height_above_ground, 2)}, "
        f"Yaw={math.degrees(robot_state.heading):.1f}°\n"
        f"Flight Mode: {robot_state.flight_mode or 'UNKNOWN'}, "
        f"Armed: {_format_flag(robot_state.armed)}, "
        f"On Ground: {_format_flag(robot_state.on_ground)}"
    )


def _format_scene_block(scene: Scene) -> str:
    """Format the objects of a Scene into a compact block."""
    objects_summary = _format_objects(scene.objects)
    return f"Detected Objects:\n{objects_summary}"


def build_context(
    robot_state: RobotState,
    scene: Scene,
    robot_state_history: list[RobotState],
    scene_history: list[Scene],
    now: float,
    scene_now: float,
) -> str:
    """
    Format the current robot state, latest Scene and their histories for the language model.

    Args:
        robot_state: Current robot state snapshot.
        scene: Latest Scene.
        robot_state_history: Past robot-state snapshots, oldest first; may be empty.
        scene_history: Past Scenes, oldest first; may be empty.
        now: Wall-clock time (seconds) the robot-state history rows are made relative to.
        scene_now: ROS-clock time (seconds) the Scene history rows are made relative to;
            Scenes are stamped with their capture time on that clock.

    Returns:
        The robot-state and objects blocks, followed by a block per non-empty history.
    """
    blocks = [_format_robot_state_block(robot_state), _format_scene_block(scene)]
    if robot_state_history:
        blocks.append(_format_robot_state_history(robot_state_history, now))
    if scene_history:
        blocks.append(_format_scene_history(scene_history, scene_now))
    return "\n\n".join(blocks)
