"""MemoryNode turns telemetry and scene descriptions into Robot state and World model snapshots."""

import math
from types import SimpleNamespace

import pytest

from peace.core.config import PeaceSettings
from peace.schemas import LocalizedObject, SceneDescription

_SCENE_TOPIC = "/agent/perception/scene"


def _memory_node(monkeypatch, **settings):
    from peace.nodes import memory

    monkeypatch.setattr(memory, "get_settings", lambda: PeaceSettings(_env_file=None, **settings))
    return memory.MemoryNode()


def _odometry(x: float, y: float, z: float, yaw_deg: float, vx: float = 0.0):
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
        twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=vx, y=0.0, z=0.0))),
    )


def _mavros_state(mode: str, armed: bool = False, connected: bool = True):
    return SimpleNamespace(mode=mode, armed=armed, connected=connected)


def _object(id_: int, label: str, world_pos: list[float]) -> LocalizedObject:
    return LocalizedObject(
        id=id_,
        label=label,
        bbox=[10, 10, 50, 50],
        confidence=0.9,
        depth_meters=12.0,
        world_pos=world_pos,
        depth_valid=True,
    )


def test_subscribes_to_mavros_state_odometry_and_scene_descriptions(ros_stubs, monkeypatch):
    node = _memory_node(monkeypatch)

    assert node.node_name == "memory_node"
    assert set(node.subscriptions) == {"/mavros/state", "/mavros/local_position/odom", _SCENE_TOPIC}


def test_scene_description_becomes_world_model_capped_at_memory_max_objects(ros_stubs, monkeypatch):
    node = _memory_node(monkeypatch, memory_max_objects=2)
    scene = SceneDescription(
        timestamp=0.0,
        summary="3 object(s) with valid depth",
        objects=[
            _object(0, "person", [1.0, 2.0, 3.0]),
            _object(1, "car", [4.0, 5.0, 6.0]),
            _object(2, "bench", [7.0, 8.0, 9.0]),
        ],
    )

    node.subscriptions[_SCENE_TOPIC](SimpleNamespace(data=scene.model_dump_json()))

    assert node.get_world_model().objects == [
        {
            "id": 0,
            "label": "person",
            "confidence": 0.9,
            "world_x": 1.0,
            "world_y": 2.0,
            "world_z": 3.0,
            "depth_meters": 12.0,
            "depth_valid": True,
        },
        {
            "id": 1,
            "label": "car",
            "confidence": 0.9,
            "world_x": 4.0,
            "world_y": 5.0,
            "world_z": 6.0,
            "depth_meters": 12.0,
            "depth_valid": True,
        },
    ]


def test_odometry_and_mavros_state_make_up_the_robot_state(ros_stubs, monkeypatch):
    node = _memory_node(monkeypatch)

    node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0, vx=0.5))
    node.subscriptions["/mavros/state"](_mavros_state("OFFBOARD", armed=True))

    state = node.get_robot_state()
    assert (state.position_x, state.position_y, state.position_z) == (1.0, 2.0, 3.0)
    assert state.velocity_x == 0.5
    assert state.orientation_yaw == pytest.approx(90.0)
    assert (state.flight_mode, state.armed, state.connected) == ("OFFBOARD", True, True)


def test_robot_state_history_has_one_snapshot_per_odometry_message(ros_stubs, monkeypatch):
    node = _memory_node(monkeypatch, language_context_window=3)
    odom_cb = node.subscriptions["/mavros/local_position/odom"]

    for x in range(5):
        odom_cb(_odometry(float(x), 0.0, 0.0, 0.0))

    assert [s.position_x for s in node.get_robot_state_history(10)] == [2.0, 3.0, 4.0]
    assert [s.position_x for s in node.get_robot_state_history(2)] == [3.0, 4.0]


def test_robot_state_snapshot_is_a_copy(ros_stubs, monkeypatch):
    node = _memory_node(monkeypatch)

    node.get_robot_state().position_x = 99.0

    assert node.get_robot_state().position_x == 0.0


def test_logs_each_flight_mode_change_once(ros_stubs, monkeypatch):
    node = _memory_node(monkeypatch)
    state_cb = node.subscriptions["/mavros/state"]

    for mode in ("POSCTL", "POSCTL", "OFFBOARD", "OFFBOARD", "AUTO.LOITER"):
        state_cb(_mavros_state(mode))

    logged = [c.args[0] for c in node.get_logger().info.call_args_list if "Mode:" in c.args[0]]
    assert logged == [
        "Mode: None -> POSCTL",
        "Mode: POSCTL -> OFFBOARD",
        "Mode: OFFBOARD -> AUTO.LOITER",
    ]
