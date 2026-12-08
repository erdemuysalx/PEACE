"""The planner reads published confidence as [0, 1] and shows it as a percentage."""

from types import SimpleNamespace

from peace.core.config import PeaceSettings
from peace.schemas import LocalizedObject, RobotState, SceneDescription
from peace.system_prompts import format_world_context


def test_published_confidence_reaches_planner_context_as_percentage(ros_stubs, monkeypatch):
    from peace.nodes import memory

    monkeypatch.setattr(memory, "get_settings", lambda: PeaceSettings(_env_file=None))
    memory_node = memory.MemoryNode()
    scene = SceneDescription(
        timestamp=0.0,
        summary="1 object(s) with valid depth",
        objects=[
            LocalizedObject(
                id=0,
                label="car",
                bbox=[10, 10, 50, 50],
                confidence=0.82,
                depth_meters=12.0,
                world_pos=[3.0, 4.0, 5.0],
                depth_valid=True,
            )
        ],
    )

    memory_node.subscriptions["/agent/perception/scene"](
        SimpleNamespace(data=scene.model_dump_json())
    )

    (obj,) = memory_node.get_world_model().objects
    assert obj["confidence"] == 0.82
    context = format_world_context(RobotState(), memory_node.get_world_model())
    assert context.endswith(
        "Detected Objects:\n1. car at (3.0m, 4.0m) - valid position, confidence=82%"
    )
