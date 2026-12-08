"""
Prompt templates for PEACE.

System prompts are stored as .txt files under system_prompts/ and loaded at
import time. Helper functions format live robot state and world model data into
context strings.
"""

from pathlib import Path

from peace.perception.vocabulary import LABEL_VOCABULARY
from peace.schemas import RobotState, WorldModel

_PROMPTS_DIR = Path(__file__).parent


def _load(name: str) -> str:
    """Read and return a prompt file from the system_prompts directory."""
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def _load_with_vocabulary(name: str) -> str:
    """Read a prompt file and fill its `{label_vocabulary}` placeholder."""
    # str.replace, not str.format: the prompts' JSON examples contain literal braces.
    return _load(name).replace("{label_vocabulary}", ", ".join(LABEL_VOCABULARY))


VLM_DETECTOR_PROMPT = _load_with_vocabulary("vlm_detector.txt")
LANGUAGE_SYSTEM_PROMPT = _load_with_vocabulary("language.txt")


# HELPER FUNCTIONS


def get_vlm_detector_prompt() -> str:
    """Return the VLM detector's prompt, with the label vocabulary filled in."""
    return VLM_DETECTOR_PROMPT


def _format_objects(objects: list) -> str:
    """Format a list of localized-object dicts into a human-readable summary."""
    if not objects:
        return "No objects detected"
    lines = []
    for i, obj in enumerate(objects[:10], 1):
        depth_status = (
            "valid position"
            if obj.get("depth_valid", False)
            else "position UNCERTAIN (depth sensor failure)"
        )
        lines.append(
            f"{i}. {obj.get('label', 'unknown')} at "
            f"({obj.get('world_x', 0):.1f}m, {obj.get('world_y', 0):.1f}m) - "
            f"{depth_status}, confidence={obj.get('confidence', 0):.0%}"
        )
    return "\n".join(lines)


def _format_memory_block(history: list[RobotState]) -> str:
    """
    Format past robot state snapshots into a compact temporal context block.

    Each row shows position, yaw, flight mode, and armed status so the LLM
    can reason about motion and state changes over time.
    """
    if not history:
        return ""
    lines = ["--- Ego State History (oldest → newest) ---"]
    for i, snap in enumerate(history):
        lines.append(
            f"t-{len(history) - i}  "
            f"pos=({snap.position_x:.1f},{snap.position_y:.1f},{snap.position_z:.1f})m  "
            f"yaw={snap.orientation_yaw:.0f}°  "
            f"mode={snap.flight_mode or '?'}  "
            f"armed={snap.armed}"
        )
    lines.append("--- End of History ---")
    return "\n".join(lines)


def _format_robot_state_block(robot_state: RobotState) -> str:
    """Format the robot state (position, orientation, flight status) into a compact block."""
    return (
        f"Position: ({robot_state.position_x:.2f}m, {robot_state.position_y:.2f}m, {robot_state.position_z:.2f}m), "
        f"Yaw={robot_state.orientation_yaw:.1f}°\n"
        f"Flight Mode: {robot_state.flight_mode or 'UNKNOWN'}, Armed: {robot_state.armed}"
    )


def _format_world_block(world_model: WorldModel) -> str:
    """Format world observations (objects) from a WorldModel into a compact block."""
    objects_summary = _format_objects(world_model.objects)
    return f"Detected Objects:\n{objects_summary}"


def format_world_context(
    robot_state: RobotState,
    world_model: WorldModel,
    history: list[RobotState] | None = None,
) -> str:
    """
    Format current robot state and world model into a context string for the LLM.

    Args:
        robot_state: Current robot state snapshot.
        world_model: Current world observation snapshot.
        history: Optional list of past robot state snapshots for temporal context.

    Returns:
        Formatted context string combining robot state, world, and optional memory blocks.
    """
    robot_state_block = _format_robot_state_block(robot_state)
    world_block = _format_world_block(world_model)
    context = f"{robot_state_block}\n\n{world_block}"
    if history:
        memory = _format_memory_block(history)
        return f"{context}\n\n{memory}"
    return context
