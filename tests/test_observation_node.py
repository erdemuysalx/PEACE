"""ObservationNode turns telemetry and Scenes into the Robot state and the latest Scene."""

import math
from types import SimpleNamespace

import pytest

from peace.core.config import PeaceSettings
from peace.memory import Memory
from peace.schemas import LocalizedObject, Scene

_SCENE_TOPIC = "/agent/perception/scene"
_RANGEFINDER_TOPIC = "/mavros/rangefinder_down"
_EXTENDED_STATE_TOPIC = "/mavros/extended_state"
_ODOM_TOPIC = "/mavros/local_position/odom"
# SITL sim time counts from the simulator's start, far behind the wall clock.
_SIM_START = 40.0
# (topic, reading, Robot state field, its value) for each value that goes stale.
_STALE_READINGS = [
    (
        _RANGEFINDER_TOPIC,
        SimpleNamespace(range=4.82, min_range=0.1, max_range=100.0),
        "height_above_ground",
        4.82,
    ),
    (_EXTENDED_STATE_TOPIC, SimpleNamespace(landed_state=1), "on_ground", True),
]


class _FakeClock:
    """Stand-in for the time module with a settable time(); monotonic() reads the same value."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now


def _observation_node(monkeypatch, memory=None, **settings):
    from peace.nodes import observation

    monkeypatch.setattr(
        observation, "get_settings", lambda: PeaceSettings(_env_file=None, **settings)
    )
    node = observation.ObservationNode(memory)
    node.clock.seconds = _SIM_START
    return node


def _odometry(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    vx: float = 0.0,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
):
    # ZYX (yaw, pitch, roll) Euler angles to a quaternion.
    cr, sr = math.cos(math.radians(roll_deg) / 2), math.sin(math.radians(roll_deg) / 2)
    cp, sp = math.cos(math.radians(pitch_deg) / 2), math.sin(math.radians(pitch_deg) / 2)
    cy, sy = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=z),
                orientation=SimpleNamespace(
                    x=sr * cp * cy - cr * sp * sy,
                    y=cr * sp * cy + sr * cp * sy,
                    z=cr * cp * sy - sr * sp * cy,
                    w=cr * cp * cy + sr * sp * sy,
                ),
            )
        ),
        twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=vx, y=0.0, z=0.0))),
    )


def _range(reading: float, min_range: float = 0.1, max_range: float = 100.0):
    return SimpleNamespace(range=reading, min_range=min_range, max_range=max_range)


def _mavros_state(mode: str, armed: bool = False, connected: bool = True):
    return SimpleNamespace(mode=mode, armed=armed, connected=connected)


def _object(id_: int, label: str, position: tuple[float, float, float]) -> LocalizedObject:
    return LocalizedObject(
        id=id_,
        label=label,
        bbox=[10, 10, 50, 50],
        confidence=0.9,
        depth_meters=12.0,
        position_x=position[0],
        position_y=position[1],
        position_z=position[2],
        depth_valid=True,
    )


def test_subscribes_to_mavros_state_extended_state_rangefinder_odometry_and_scenes(
    ros_stubs, monkeypatch
):
    node = _observation_node(monkeypatch)

    assert node.node_name == "observation_node"
    assert set(node.subscriptions) == {
        "/mavros/state",
        "/mavros/extended_state",
        _RANGEFINDER_TOPIC,
        "/mavros/local_position/odom",
        _SCENE_TOPIC,
    }


def test_takes_scenes_from_the_configured_scene_topic(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch, topic_scene="/x/scene")
    scene = Scene(timestamp=7.0, summary="", objects=[_object(0, "person", [1.0, 2.0, 3.0])])

    node.subscriptions["/x/scene"](SimpleNamespace(data=scene.model_dump_json()))

    assert _SCENE_TOPIC not in node.subscriptions
    assert node.get_scene().timestamp == 7.0


def test_the_received_scene_becomes_the_latest_scene_capped_at_scene_max_objects(
    ros_stubs, monkeypatch
):
    node = _observation_node(monkeypatch, scene_max_objects=2)
    person = _object(0, "person", (1.0, 2.0, 3.0))
    car = _object(1, "car", (4.0, 5.0, 6.0))
    scene = Scene(
        timestamp=0.0,
        summary="3 object(s) with valid depth",
        objects=[person, car, _object(2, "bench", (7.0, 8.0, 9.0))],
        camera_position_x=0.5,
        camera_position_y=1.5,
        camera_position_z=4.0,
        img_res=[640, 480],
    )

    node.subscriptions[_SCENE_TOPIC](SimpleNamespace(data=scene.model_dump_json()))

    assert node.get_scene() == scene.model_copy(update={"objects": [person, car]})


def test_an_object_without_depth_keeps_its_position_empty(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch)
    depthless = LocalizedObject(id=0, label="car", bbox=[10, 10, 50, 50], confidence=0.8)
    scene = Scene(timestamp=7.0, summary="", objects=[depthless])

    node.subscriptions[_SCENE_TOPIC](SimpleNamespace(data=scene.model_dump_json()))

    (received,) = node.get_scene().objects
    assert received.depth_valid is False
    assert (received.position_x, received.position_y, received.position_z) == (None, None, None)


def test_odometry_and_mavros_state_make_up_the_robot_state(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch)

    node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0, vx=0.5))
    node.subscriptions["/mavros/state"](_mavros_state("OFFBOARD", armed=True))

    state = node.get_robot_state()
    assert (state.position_x, state.position_y, state.position_z) == (1.0, 2.0, 3.0)
    assert (state.velocity_x, state.velocity_y) == pytest.approx((0.0, 0.5))
    assert state.heading == pytest.approx(math.pi / 2)
    assert (state.flight_mode, state.armed, state.connected) == ("OFFBOARD", True, True)


@pytest.mark.parametrize(
    ("yaw_deg", "pitch_deg", "velocity"),
    [
        (90.0, 0.0, (0.0, 2.0, 0.0)),  # facing north, flying forward
        (0.0, 0.0, (2.0, 0.0, 0.0)),  # facing east
        (180.0, 0.0, (-2.0, 0.0, 0.0)),
        (90.0, -30.0, (0.0, 2.0 * math.cos(math.radians(30.0)), 1.0)),  # nose up 30 deg
    ],
)
def test_the_odometry_velocity_comes_out_in_the_local_frame(
    ros_stubs, monkeypatch, yaw_deg, pitch_deg, velocity
):
    node = _observation_node(monkeypatch)

    # MAVROS sends the odometry twist in the body axes (forward, left, up).
    node.subscriptions[_ODOM_TOPIC](_odometry(1.0, 2.0, 3.0, yaw_deg, vx=2.0, pitch_deg=pitch_deg))

    state = node.get_robot_state()
    assert (state.velocity_x, state.velocity_y, state.velocity_z) == pytest.approx(
        velocity, abs=1e-9
    )


def _fly_connected(node, clock) -> None:
    """Report an armed drone hovering at (1, 2, 3) in OFFBOARD, 3 m above ground, at t=100."""
    clock.now = 100.0
    node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0, vx=0.5))
    node.subscriptions["/mavros/state"](_mavros_state("OFFBOARD", armed=True))
    node.subscriptions["/mavros/extended_state"](SimpleNamespace(landed_state=2))
    node.subscriptions[_RANGEFINDER_TOPIC](_range(3.0))


def _assert_link_lost_keeping_the_pose(state, pose_timestamp: float = 100.0) -> None:
    assert (state.connected, state.armed, state.flight_mode) == (False, None, None)
    assert (state.on_ground, state.height_above_ground) == (None, None)
    assert (state.position_x, state.position_y, state.position_z) == pytest.approx((1, 2, 3))
    assert (state.velocity_y, state.heading) == pytest.approx((0.5, math.pi / 2))
    assert state.pose_timestamp == pose_timestamp


def test_a_mavros_link_down_report_while_odometry_arrives_is_no_link_loss(ros_stubs, monkeypatch):
    from peace.nodes import observation

    clock = _FakeClock(0.0)
    monkeypatch.setattr(observation, "time", clock)
    node = _observation_node(monkeypatch)
    _fly_connected(node, clock)

    # MAVROS's heartbeat timeout runs on wall time, so a slow simulator trips it while
    # odometry keeps arriving; it then reports disconnected, disarmed and an empty mode.
    node.subscriptions["/mavros/state"](_mavros_state("", connected=False))
    for step in range(1, 21):
        clock.now = 100.0 + step * 0.3
        node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0))
        state = node.get_robot_state()
        assert (state.connected, state.armed, state.flight_mode) == (True, True, "OFFBOARD")


def test_a_mavros_link_down_report_without_odometry_is_a_link_loss_after_5_s(
    ros_stubs, monkeypatch
):
    from peace.nodes import observation

    clock = _FakeClock(0.0)
    monkeypatch.setattr(observation, "time", clock)
    node = _observation_node(monkeypatch)
    _fly_connected(node, clock)
    clock.now = 101.0
    node.subscriptions["/mavros/state"](_mavros_state("", connected=False))

    clock.now = 104.9
    assert node.get_robot_state().connected is True
    clock.now = 105.1
    _assert_link_lost_keeping_the_pose(node.get_robot_state())


def test_odometry_keeps_the_link_up_on_a_slow_simulator(ros_stubs, monkeypatch):
    from peace.nodes import observation

    clock = _FakeClock(0.0)
    monkeypatch.setattr(observation, "time", clock)
    node = _observation_node(monkeypatch)
    _fly_connected(node, clock)

    # At 0.1x real time the 1 Hz status comes every 10 s of wall time, 30 Hz odometry every 0.3 s.
    for step in range(1, 101):
        clock.now = 100.0 + step * 0.3
        node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0))
        if step % 33 == 0:
            node.subscriptions["/mavros/state"](_mavros_state("OFFBOARD", armed=True))
        state = node.get_robot_state()
        assert (state.connected, state.armed, state.flight_mode) == (True, True, "OFFBOARD")
        assert (state.on_ground, state.height_above_ground) == (False, 3.0)


def test_neither_status_nor_odometry_for_5_s_of_wall_time_is_a_link_loss(ros_stubs, monkeypatch):
    from peace.nodes import observation

    clock = _FakeClock(0.0)
    monkeypatch.setattr(observation, "time", clock)
    node = _observation_node(monkeypatch)
    _fly_connected(node, clock)
    clock.now = 102.0
    node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0, vx=0.5))
    # The pose was last measured at t=102 here, not at t=100.
    clock.now = 106.9
    assert node.get_robot_state().connected is True

    clock.now = 107.1
    _assert_link_lost_keeping_the_pose(node.get_robot_state(), pose_timestamp=102.0)


def test_odometry_does_not_end_a_link_loss(ros_stubs, monkeypatch):
    from peace.nodes import observation

    clock = _FakeClock(0.0)
    monkeypatch.setattr(observation, "time", clock)
    node = _observation_node(monkeypatch)
    _fly_connected(node, clock)
    clock.now = 106.0
    assert node.get_robot_state().connected is False

    # A resumed simulator or restarted PX4 streams odometry before its next status.
    node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0))

    state = node.get_robot_state()
    assert (state.connected, state.armed, state.flight_mode) == (False, None, None)


def test_odometry_before_the_first_status_is_no_link_loss_and_no_link(ros_stubs, monkeypatch):
    from peace.nodes import observation

    clock = _FakeClock(100.0)
    monkeypatch.setattr(observation, "time", clock)
    node = _observation_node(monkeypatch)

    for step in range(30):
        clock.now = 100.0 + step * 0.3
        node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 2.0, 3.0, 90.0))
        state = node.get_robot_state()
        assert (state.connected, state.armed, state.flight_mode) == (False, None, None)
    node.subscriptions["/mavros/extended_state"](SimpleNamespace(landed_state=1))
    node.subscriptions[_RANGEFINDER_TOPIC](_range(0.2))
    clock.now = 120.0
    node.subscriptions["/mavros/state"](_mavros_state("AUTO.LOITER", armed=False))

    state = node.get_robot_state()
    assert (state.connected, state.armed, state.flight_mode) == (True, False, "AUTO.LOITER")
    # The first status starts the link; it ends no loss, so it forgets nothing.
    assert (state.on_ground, state.height_above_ground) == (True, 0.2)


def test_a_link_back_reports_its_flags_again(ros_stubs, monkeypatch):
    from peace.nodes import observation

    clock = _FakeClock(0.0)
    monkeypatch.setattr(observation, "time", clock)
    node = _observation_node(monkeypatch)
    _fly_connected(node, clock)
    node.subscriptions["/mavros/state"](_mavros_state("", connected=False))

    # Nothing reads the Robot state during the loss.
    clock.now = 200.0
    node.subscriptions["/mavros/state"](_mavros_state("AUTO.LOITER", armed=True))

    state = node.get_robot_state()
    assert (state.connected, state.armed, state.flight_mode) == (True, True, "AUTO.LOITER")
    # Unknown until the extended state and the rangefinder report again.
    assert (state.on_ground, state.height_above_ground) == (None, None)


def test_on_ground_is_unknown_until_the_extended_state_arrives(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch)

    assert node.get_robot_state().on_ground is None


# mavros_msgs/ExtendedState landed_state: 0 undefined, 1 on ground, 2 in air, 3 takeoff, 4 landing.
@pytest.mark.parametrize(
    ("landed_state", "on_ground"), [(0, None), (1, True), (2, False), (3, False), (4, False)]
)
def test_extended_state_tells_whether_the_robot_is_on_the_ground(
    ros_stubs, monkeypatch, landed_state, on_ground
):
    node = _observation_node(monkeypatch)
    clock = _FakeClock(100.0)
    from peace.nodes import observation

    monkeypatch.setattr(observation, "time", clock)

    node.subscriptions["/mavros/extended_state"](SimpleNamespace(landed_state=landed_state))

    state = node.get_robot_state()
    assert state.on_ground is on_ground
    assert state.timestamp == 100.0


def test_height_above_ground_is_unknown_until_the_rangefinder_reading_arrives(
    ros_stubs, monkeypatch
):
    node = _observation_node(monkeypatch)

    assert node.get_robot_state().height_above_ground is None


def test_rangefinder_reading_sets_the_height_above_ground(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch)
    clock = _FakeClock(100.0)
    from peace.nodes import observation

    monkeypatch.setattr(observation, "time", clock)

    node.subscriptions[_RANGEFINDER_TOPIC](_range(4.82))

    state = node.get_robot_state()
    assert state.height_above_ground == pytest.approx(4.82)
    assert state.timestamp == 100.0


@pytest.mark.parametrize(("topic", "reading", "field", "value"), _STALE_READINGS)
def test_a_value_is_unknown_1_s_after_its_last_reading_and_known_again_on_the_next(
    ros_stubs, monkeypatch, topic, reading, field, value
):
    from peace.nodes import observation

    wall = _FakeClock(100_000.0)
    monkeypatch.setattr(observation, "time", wall)
    node = _observation_node(monkeypatch)
    node.subscriptions["/mavros/state"](_mavros_state("OFFBOARD", armed=True))
    node.subscriptions[topic](reading)

    # The age runs on the ROS clock (sim time in SITL); the wall clock stands still.
    node.clock.seconds = _SIM_START + 0.9
    assert getattr(node.get_robot_state(), field) == value
    node.clock.seconds = _SIM_START + 1.1
    state = node.get_robot_state()
    assert getattr(state, field) is None
    assert (state.connected, state.armed, state.flight_mode) == (True, True, "OFFBOARD")

    node.subscriptions[topic](reading)

    assert getattr(node.get_robot_state(), field) == value


@pytest.mark.parametrize(("topic", "reading", "field", "value"), _STALE_READINGS)
def test_a_reading_taken_before_the_ros_clock_started_is_unknown(
    ros_stubs, monkeypatch, topic, reading, field, value
):
    node = _observation_node(monkeypatch)
    # With use_sim_time on and no /clock yet, ROS time reads 0 and never ages.
    node.clock.seconds = 0.0

    node.subscriptions[topic](reading)

    assert getattr(node.get_robot_state(), field) is None


@pytest.mark.parametrize(("topic", "reading", "field", "value"), _STALE_READINGS)
def test_a_reading_from_before_a_simulator_restart_is_unknown(
    ros_stubs, monkeypatch, topic, reading, field, value
):
    node = _observation_node(monkeypatch)
    node.clock.seconds = 1000.0
    node.subscriptions[topic](reading)

    # The restarted simulator's clock counts from 0 again.
    node.clock.seconds = 5.0

    assert getattr(node.get_robot_state(), field) is None


def test_takes_the_rangefinder_reading_from_the_configured_mavros_namespace(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch, topic_namespace="/uav1/mavros")

    node.subscriptions["/uav1/mavros/rangefinder_down"](_range(4.82))

    assert node.get_robot_state().height_above_ground == pytest.approx(4.82)


@pytest.mark.parametrize(
    "reading",
    [
        math.nan,
        math.inf,
        -math.inf,
        0.05,  # below min_range: too close to measure
        100.5,  # beyond max_range: nothing in reach
    ],
)
def test_a_reading_that_is_not_finite_or_out_of_range_makes_height_above_ground_unknown(
    ros_stubs, monkeypatch, reading
):
    node = _observation_node(monkeypatch)
    range_cb = node.subscriptions[_RANGEFINDER_TOPIC]

    range_cb(_range(4.82))
    range_cb(_range(reading, min_range=0.1, max_range=100.0))

    assert node.get_robot_state().height_above_ground is None


@pytest.mark.parametrize(
    ("roll_deg", "pitch_deg", "expected"),
    [
        (0.0, 43.0, 5.0 * math.cos(math.radians(43.0))),  # pitched while braking
        (-30.0, 0.0, 5.0 * math.cos(math.radians(30.0))),
        (20.0, 30.0, 5.0 * math.cos(math.radians(20.0)) * math.cos(math.radians(30.0))),
    ],
)
def test_a_tilted_drone_gets_the_slant_range_corrected_to_the_vertical(
    ros_stubs, monkeypatch, roll_deg, pitch_deg, expected
):
    node = _observation_node(monkeypatch)

    node.subscriptions["/mavros/local_position/odom"](
        _odometry(0.0, 0.0, 5.0, 90.0, roll_deg=roll_deg, pitch_deg=pitch_deg)
    )
    node.subscriptions[_RANGEFINDER_TOPIC](_range(5.0))

    assert node.get_robot_state().height_above_ground == pytest.approx(expected)


@pytest.mark.parametrize(
    ("roll_deg", "pitch_deg"),
    [
        (0.0, 50.0),
        (-50.0, 0.0),
        (35.0, 35.0),  # each axis within 45 deg, but the beam is tilted 47.9 deg from vertical
    ],
)
def test_height_above_ground_is_unknown_above_the_tilt_limit(
    ros_stubs, monkeypatch, roll_deg, pitch_deg
):
    node = _observation_node(monkeypatch)
    node.subscriptions[_RANGEFINDER_TOPIC](_range(5.0))

    node.subscriptions["/mavros/local_position/odom"](
        _odometry(0.0, 0.0, 5.0, 90.0, roll_deg=roll_deg, pitch_deg=pitch_deg)
    )
    node.subscriptions[_RANGEFINDER_TOPIC](_range(6.0))

    assert node.get_robot_state().height_above_ground is None


def test_records_one_robot_state_per_memory_interval_tick_capped_at_the_window(
    ros_stubs, monkeypatch
):
    memory = Memory(window=3)
    node = _observation_node(monkeypatch, memory, memory_interval=2.5)
    odom_cb = node.subscriptions["/mavros/local_position/odom"]
    ((period, sample),) = node.timers

    odom_cb(_odometry(0.0, 0.0, 0.0, 0.0))
    odom_cb(_odometry(1.0, 0.0, 0.0, 0.0))
    assert memory.get_robot_state_history() == []

    for x in range(2, 7):
        odom_cb(_odometry(float(x), 0.0, 0.0, 0.0))
        sample()

    assert period == 2.5
    assert [s.position_x for s in memory.get_robot_state_history()] == [4.0, 5.0, 6.0]


def test_records_no_robot_state_before_any_telemetry(ros_stubs, monkeypatch):
    memory = Memory(window=6)
    node = _observation_node(monkeypatch, memory)
    ((_, sample),) = node.timers

    sample()
    assert memory.get_robot_state_history() == []

    node.subscriptions["/mavros/state"](_mavros_state("POSCTL"))
    sample()
    assert len(memory.get_robot_state_history()) == 1


def test_without_memory_no_history_timer_is_created(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch)

    assert node.timers == []


def test_robot_state_is_stamped_when_telemetry_arrives(ros_stubs, monkeypatch):
    memory = Memory(window=6)
    node = _observation_node(monkeypatch, memory)
    clock = _FakeClock(100.0)
    from peace.nodes import observation

    monkeypatch.setattr(observation, "time", clock)

    node.subscriptions["/mavros/local_position/odom"](_odometry(1.0, 0.0, 0.0, 0.0))
    clock.now = 103.0
    (_, sample) = node.timers[0]
    sample()

    assert node.get_robot_state().timestamp == 100.0
    assert memory.get_robot_state_history()[0].timestamp == 100.0
    clock.now = 104.0
    node.subscriptions["/mavros/state"](_mavros_state("OFFBOARD"))
    assert node.get_robot_state().timestamp == 104.0


def _send_scene(node, capture_time: float, label: str) -> None:
    scene = Scene(timestamp=capture_time, summary="", objects=[_object(0, label, (1.0, 2.0, 3.0))])
    node.subscriptions[_SCENE_TOPIC](SimpleNamespace(data=scene.model_dump_json()))


def test_each_scene_after_the_first_records_the_previous_scene(ros_stubs, monkeypatch):
    memory = Memory(window=6)
    node = _observation_node(monkeypatch, memory)

    _send_scene(node, 10.0, "person")
    assert memory.get_scene_history() == []

    _send_scene(node, 15.0, "car")
    previous = node.get_scene()
    _send_scene(node, 20.0, "bench")

    history = memory.get_scene_history()
    assert [(s.timestamp, s.objects[0].label) for s in history] == [
        (10.0, "person"),
        (15.0, "car"),
    ]
    assert history[-1] == previous
    assert node.get_scene().timestamp == 20.0


def test_scene_history_is_capped_at_the_window(ros_stubs, monkeypatch):
    memory = Memory(window=2)
    node = _observation_node(monkeypatch, memory)

    for t, label in [(10.0, "person"), (15.0, "car"), (20.0, "bench"), (25.0, "dog")]:
        _send_scene(node, t, label)

    assert [s.timestamp for s in memory.get_scene_history()] == [15.0, 20.0]


def test_a_scene_without_capture_time_is_dropped_and_records_nothing(ros_stubs, monkeypatch):
    memory = Memory(window=6)
    node = _observation_node(monkeypatch, memory)
    _send_scene(node, 10.0, "person")

    node.subscriptions[_SCENE_TOPIC](SimpleNamespace(data='{"objects": []}'))

    assert memory.get_scene_history() == []
    assert node.get_scene().timestamp == 10.0


def test_a_message_that_is_not_json_is_dropped_and_records_nothing(ros_stubs, monkeypatch):
    memory = Memory(window=6)
    node = _observation_node(monkeypatch, memory)
    _send_scene(node, 10.0, "person")

    node.subscriptions[_SCENE_TOPIC](SimpleNamespace(data="not json"))

    assert memory.get_scene_history() == []
    assert node.get_scene().timestamp == 10.0


def test_changing_a_returned_scene_leaves_the_latest_scene_and_its_history_unchanged(
    ros_stubs, monkeypatch
):
    memory = Memory(window=6)
    node = _observation_node(monkeypatch, memory)
    _send_scene(node, 10.0, "person")

    node.get_scene().objects[0].label = "car"
    node.get_scene().objects.clear()
    _send_scene(node, 15.0, "bench")

    (past,) = memory.get_scene_history()
    assert [o.label for o in past.objects] == ["person"]


def test_robot_state_snapshot_is_a_copy(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch)

    node.get_robot_state().position_x = 99.0

    assert node.get_robot_state().position_x == 0.0


def test_logs_each_flight_mode_change_once(ros_stubs, monkeypatch):
    node = _observation_node(monkeypatch)
    state_cb = node.subscriptions["/mavros/state"]

    for mode in ("POSCTL", "POSCTL", "OFFBOARD", "OFFBOARD", "AUTO.LOITER"):
        state_cb(_mavros_state(mode))

    logged = [c.args[0] for c in node.get_logger().info.call_args_list if "Mode:" in c.args[0]]
    assert logged == [
        "Mode: None -> POSCTL",
        "Mode: POSCTL -> OFFBOARD",
        "Mode: OFFBOARD -> AUTO.LOITER",
    ]
