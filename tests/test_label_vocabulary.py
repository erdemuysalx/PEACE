"""Planner-executor prompt carries the label vocabulary; object tools reject labels outside it."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from peace.perception.vocabulary import LABEL_VOCABULARY
from peace.schemas import RobotState, WorldModel
from peace.system_prompts import PLANNER_EXECUTOR_SYSTEM_PROMPT, _load

_PERSON = {"label": "person", "depth_valid": True, "world_x": 10.0, "world_y": 0.0}


def test_vocabulary_is_coco_80():
    assert len(LABEL_VOCABULARY) == 80
    assert len(set(LABEL_VOCABULARY)) == 80
    assert {"person", "car", "bench", "traffic light", "fire hydrant"} <= set(LABEL_VOCABULARY)


def test_planner_executor_prompt_lists_every_label_and_the_synonym_instruction():
    for label in LABEL_VOCABULARY:
        assert label in PLANNER_EXECUTOR_SYSTEM_PROMPT
    assert "human -> person" in PLANNER_EXECUTOR_SYSTEM_PROMPT
    assert "automobile -> car" in PLANNER_EXECUTOR_SYSTEM_PROMPT


def test_planner_executor_prompt_only_fills_the_vocabulary_placeholder():
    template = _load("planner_executor.txt")
    assert template.count("{label_vocabulary}") == 1
    assert PLANNER_EXECUTOR_SYSTEM_PROMPT == template.replace(
        "{label_vocabulary}", ", ".join(LABEL_VOCABULARY)
    )


@pytest.fixture
def tools(ros_stubs):
    from peace.platforms.robot_tools import RobotTools

    class RecordingTools(RobotTools):
        SCAN_SETTLE_TIME = 0.0

        def __init__(self, objects: list[dict]) -> None:
            super().__init__(
                node=MagicMock(name="node"),
                observation=SimpleNamespace(
                    get_robot_state=RobotState,
                    get_world_model=lambda: WorldModel(objects=objects),
                ),
                constraint_svc=MagicMock(name="constraint_svc"),
                settings=SimpleNamespace(action_enable_control=True),
            )
            self.motion: list[tuple] = []

        def _navigate_to_waypoint(self, x, y, z, yaw_rad, tolerance, label):
            self.motion.append(("navigate", x, y, z))
            return label

        def _hold_position(self, x, y, z, yaw_rad):
            self.motion.append(("hold", x, y, z))

        def stop_safely(self):
            self.motion.append(("stop",))

    return RecordingTools


@pytest.mark.parametrize("tool_name", ["navigate_to_object", "localize_object"])
def test_unknown_label_errors_before_any_motion(tools, tool_name):
    robot = tools([{**_PERSON, "label": "human"}])

    result = robot.execute(tool_name, {"label": "human"})

    assert result == "ERROR: 'human' is not in the label vocabulary"
    assert robot.motion == []


def test_localize_normalises_the_label(tools):
    robot = tools([_PERSON])

    result = robot.execute("localize_object", {"label": " Person "})

    assert result.startswith("Found 'person'")


def test_navigate_normalises_the_label(tools):
    robot = tools([_PERSON])

    result = robot.execute("navigate_to_object", {"label": "PERSON"})

    assert result == "Approached 'person' to 2.0m"
    assert robot.motion == [("navigate", 8.0, 0.0, 0.0)]
