"""The LLM context the Agent node builds from a real Memory node."""

import json
import math
from types import SimpleNamespace

from peace.core.config import PeaceSettings
from peace.schemas import LocalizedObject, RobotState, SceneDescription, WorldModel
from peace.system_prompts import build_context

_SCENE_TOPIC = "/agent/perception/scene"
_EMPTY_PLAN = json.dumps({"steps": [], "reasoning": "", "safety_checks": []})


class _FakeClock:
    """Stand-in for the time module with a settable time()."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now


class _RecordingLlm:
    """Language model that records the messages it receives and returns an empty plan."""

    is_ready = True

    def __init__(self) -> None:
        self.messages: list[list[dict]] = []

    def chat(self, messages: list[dict], format: dict) -> str:
        self.messages.append(messages)
        return _EMPTY_PLAN


class _InlineExecutor:
    """Worker pool that runs submitted work immediately on the calling thread."""

    def submit(self, fn, *args) -> None:
        fn(*args)


def _object(label: str, x: float, y: float, confidence: float = 0.9) -> LocalizedObject:
    return LocalizedObject(
        id=0,
        label=label,
        bbox=[10, 10, 50, 50],
        confidence=confidence,
        depth_meters=12.0,
        world_pos=[x, y, 0.0],
        depth_valid=True,
    )


def _odometry(x: float, y: float, z: float, yaw_deg: float):
    half_yaw = math.radians(yaw_deg) / 2.0
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=z),
                orientation=SimpleNamespace(
                    x=0.0, y=0.0, z=math.sin(half_yaw), w=math.cos(half_yaw)
                ),
            )
        ),
        twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.0, y=0.0, z=0.0))),
    )


def _planner_context_after_flight(monkeypatch, **settings) -> str:
    """Feed a 30 s flight into a Memory node, send a query, return the LLM's user message."""
    from peace.nodes import memory, planner_executor

    peace_settings = PeaceSettings(_env_file=None, log_enable=False, **settings)
    llm = _RecordingLlm()
    clock = _FakeClock(100.0)
    monkeypatch.setattr(memory, "get_settings", lambda: peace_settings)
    monkeypatch.setattr(planner_executor, "get_settings", lambda: peace_settings)
    monkeypatch.setattr(planner_executor, "OllamaClient", lambda **_: llm)
    monkeypatch.setattr(memory, "time", clock)
    monkeypatch.setattr(planner_executor, "time", clock)

    memory_node = memory.MemoryNode()
    node = planner_executor.AgentNode(memory_node)
    node._worker_pool = _InlineExecutor()
    (_, sample_robot_state) = memory_node.timers[0]

    def scene(capture_time: float, delivered_at: float, objects: list[LocalizedObject]) -> None:
        clock.now = delivered_at
        description = SceneDescription(timestamp=capture_time, summary="", objects=objects)
        memory_node.subscriptions[_SCENE_TOPIC](SimpleNamespace(data=description.model_dump_json()))

    memory_node.subscriptions["/mavros/state"](
        SimpleNamespace(mode="OFFBOARD", armed=True, connected=True)
    )
    memory_node.subscriptions["/mavros/local_position/odom"](_odometry(0.0, 0.0, 5.0, 90.0))
    sample_robot_state()
    # Detector inference takes 3 s, so delivery lags capture.
    scene(105.0, 108.0, [_object("person", 3.1, 4.0), _object("car", 10.2, -1.0)])
    clock.now = 110.0
    memory_node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 0.0, 5.0, 90.0))
    sample_robot_state()
    scene(110.0, 113.0, [])
    scene(115.0, 118.0, [_object("car", 3.0, 4.0, confidence=0.82)])

    clock.now = 130.0
    node._query_cb(SimpleNamespace(data="Fly to the car"))

    ((_, user),) = llm.messages
    assert user["content"].startswith("Fly to the car\n\n")
    return user["content"].removeprefix("Fly to the car\n\n")


def test_context_shows_both_histories_world_model_rows_relative_to_capture(ros_stubs, monkeypatch):
    context = _planner_context_after_flight(monkeypatch, agent_enable_memory=True)

    assert context == (
        "Position: (1.00m, 0.00m, 5.00m), Yaw=90.0°\n"
        "Flight Mode: OFFBOARD, Armed: True\n"
        "\n"
        "Detected Objects:\n"
        "1. car at (3.0m, 4.0m) - valid position, confidence=82%\n"
        "\n"
        "--- Robot State History (oldest → newest) ---\n"
        "t-30s  pos=(0.0,0.0,5.0)m  yaw=90°  mode=OFFBOARD  armed=True\n"
        "t-20s  pos=(1.0,0.0,5.0)m  yaw=90°  mode=OFFBOARD  armed=True\n"
        "--- End of History ---\n"
        "\n"
        "--- World Model History (oldest → newest) ---\n"
        "t-25s  person at (3.1m, 4.0m), car at (10.2m, -1.0m)\n"
        "t-20s  No objects detected\n"
        "t-15s  car at (3.0m, 4.0m)\n"
        "--- End of History ---"
    )


def test_context_has_no_history_blocks_when_memory_is_disabled(ros_stubs, monkeypatch):
    context = _planner_context_after_flight(monkeypatch, agent_enable_memory=False)

    assert context == (
        "Position: (1.00m, 0.00m, 5.00m), Yaw=90.0°\n"
        "Flight Mode: OFFBOARD, Armed: True\n"
        "\n"
        "Detected Objects:\n"
        "1. car at (3.0m, 4.0m) - valid position, confidence=82%"
    )


def test_relative_times_round_to_whole_seconds():
    old = RobotState(timestamp=10.0)

    context = build_context(RobotState(), WorldModel(), [old], [], now=17.6)

    assert "t-8s  pos=" in context
