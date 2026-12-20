"""Planner-executor prompt carries the label vocabulary; object tools reject labels outside it."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from peace.perception.vocabulary import LABEL_VOCABULARY
from peace.schemas import LocalizedObject, RobotState, Scene, ToolResult
from peace.system_prompts import get_planner_executor_system_prompt

_PERSON = LocalizedObject(
    id=0,
    label="person",
    bbox=[10, 10, 50, 50],
    confidence=0.9,
    depth_meters=10.0,
    position_x=10.0,
    position_y=0.0,
    position_z=0.0,
    depth_valid=True,
)
_PROMPT = get_planner_executor_system_prompt(
    max_altitude=50.0, min_clearance=0.5, horizontal_limit=500.0, no_fly_zones=[], max_speed=None
)


def test_vocabulary_is_coco_80():
    assert len(LABEL_VOCABULARY) == 80
    assert len(set(LABEL_VOCABULARY)) == 80
    assert {"person", "car", "bench", "traffic light", "fire hydrant"} <= set(LABEL_VOCABULARY)


def test_planner_executor_prompt_lists_every_label_and_the_synonym_instruction():
    for label in LABEL_VOCABULARY:
        assert label in _PROMPT
    assert "human -> person" in _PROMPT
    assert "automobile -> car" in _PROMPT


@pytest.fixture
def tools(ros_stubs):
    from peace.platforms.robot_tools import RobotTools

    class RecordingTools(RobotTools):
        SCAN_SETTLE_TIME = 0.0

        def __init__(self, objects: list[LocalizedObject]) -> None:
            super().__init__(
                node=MagicMock(
                    name="node",
                    get_clock=lambda: SimpleNamespace(
                        now=lambda: SimpleNamespace(nanoseconds=time.time_ns())
                    ),
                ),
                observation=SimpleNamespace(
                    get_robot_state=lambda: RobotState(connected=True),
                    get_scene=lambda: Scene(timestamp=time.time(), summary="", objects=objects),
                ),
                constraint_svc=MagicMock(name="constraint_svc"),
                settings=SimpleNamespace(action_enable_control=True),
            )
            self.motion: list[tuple] = []

        def _navigate_to_waypoint(self, x, y, z, yaw_rad, tolerance, label, speed):
            self.motion.append(("navigate", x, y, z))
            return ToolResult(outcome="succeeded", message=label)

        def _hold_position(self, x, y, z, yaw_rad):
            self.motion.append(("hold", x, y, z))

        def stop_safely(self):
            self.motion.append(("stop",))

    return RecordingTools


@pytest.mark.parametrize("tool_name", ["navigate_to_object", "localize_object"])
def test_unknown_label_errors_before_any_motion(tools, tool_name):
    robot = tools([_PERSON.model_copy(update={"label": "human"})])

    result = robot.execute(tool_name, {"label": "human"})

    assert result == ToolResult(
        outcome="failed", message="ERROR: 'human' is not in the label vocabulary"
    )
    assert robot.motion == []


def test_localize_normalises_the_label(tools):
    robot = tools([_PERSON])

    result = robot.execute("localize_object", {"label": " Person "})

    assert result.outcome == "succeeded"
    assert result.message.startswith("Found 'person'")


def test_navigate_normalises_the_label(tools):
    robot = tools([_PERSON])

    result = robot.execute("navigate_to_object", {"label": "PERSON"})

    assert result == ToolResult(outcome="succeeded", message="Approached 'person' to 2.0m")
    assert robot.motion == [("navigate", 8.0, 0.0, 0.0)]
