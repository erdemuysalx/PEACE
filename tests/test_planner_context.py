"""The planner reads published confidence as [0, 1] and shows it as a percentage."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from peace.schemas import LocalizedObject, RobotState, SceneDescription
from peace.services.world_model_service import WorldModelAggregatorService
from peace.system_prompts import format_world_context


def test_published_confidence_reaches_planner_context_as_percentage(ros_stubs):
    from peace.nodes.planner_executor import AgentNode

    scene = SceneDescription(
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
    world_model_svc = WorldModelAggregatorService()
    node = SimpleNamespace(world_model_svc=world_model_svc, get_logger=MagicMock())

    AgentNode._scene_cb(node, SimpleNamespace(data=scene.model_dump_json()))

    (obj,) = world_model_svc.get_world_model().objects
    assert obj["confidence"] == 0.82
    context = format_world_context(RobotState(), world_model_svc.get_world_model())
    # The objects block ends the context: no obstacle-distance section follows it.
    assert context.endswith(
        "Detected Objects:\n1. car at (3.0m, 4.0m) - valid position, confidence=82%"
    )
