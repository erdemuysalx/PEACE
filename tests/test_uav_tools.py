"""Tool seam: UAVTools with a real Observation node and constraint service, and a simulated drone.

Only the MAVROS boundary is faked: `_SimDrone` is the rclpy node handed to UAVTools, so it
receives every setpoint and mode/arming call, and answers through the Observation node's
subscriptions the way MAVROS would.
"""

import concurrent.futures
import itertools
import math
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from peace.core.config import PeaceSettings
from peace.exceptions import RobotError
from peace.schemas import LocalizedObject, NoFlyZone, Scene, ToolResult
from peace.services.constraint_enforcement_service import ConstraintEnforcementService

_COMMAND_TIMEOUT = 0.5
_TIMEOUT = 5.0

# rcl_interfaces/msg/ParameterType.
_NOT_SET = 0
_DOUBLE = 3

# PX4's defaults for its speed caps and the speeds it clamps to them.
_PX4_DEFAULTS = {
    "MPC_XY_VEL_MAX": 12.0,
    "MPC_Z_VEL_MAX_UP": 3.0,
    "MPC_Z_VEL_MAX_DN": 1.5,
    "MPC_XY_VEL_ALL": -10.0,
    "MPC_Z_VEL_ALL": -3.0,
    "MPC_XY_CRUISE": 5.0,
    "MPC_VEL_MANUAL": 10.0,
    "MPC_VEL_MAN_BACK": -1.0,
    "MPC_VEL_MAN_SIDE": -1.0,
    "MPC_Z_V_AUTO_UP": 3.0,
    "MPC_Z_V_AUTO_DN": 1.5,
}


class _PoseStamped:
    """Real stand-in for geometry_msgs PoseStamped, so each setpoint keeps its own values."""

    def __init__(self) -> None:
        self.header = None
        self.pose = SimpleNamespace(position=None, orientation=None)


class _String:
    def __init__(self, data: str = "") -> None:
        self.data = data


class _Client:
    """MAVROS service client that answers at once through a handler."""

    def __init__(self, handler) -> None:
        self._handler = handler

    def wait_for_service(self, timeout_sec: float) -> bool:
        return True

    def call_async(self, request) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(self._handler(request))
        return future


class _SimClock:
    """The drone's ROS clock: sim time runs at `real_time_factor` times wall time.

    At 1.0 it is the wall clock; below 1.0 it is a simulator running slower than real time.
    It starts at `sim_start`, or at the wall clock's time without one.
    """

    def __init__(self, real_time_factor: float = 1.0, sim_start: float | None = None) -> None:
        self._real_time_factor = real_time_factor
        self._wall_start = time.monotonic()
        self._sim_start = time.time() if sim_start is None else sim_start
        self._frozen_at: float | None = None

    def freeze(self) -> None:
        """Stop sim time for good, as a simulator that hangs does."""
        self._frozen_at = self.seconds()

    def seconds(self) -> float:
        if self._frozen_at is not None:
            return self._frozen_at
        return self._sim_start + (time.monotonic() - self._wall_start) * self._real_time_factor

    def now(self) -> SimpleNamespace:
        seconds = self.seconds()
        return SimpleNamespace(nanoseconds=int(seconds * 1e9), to_msg=lambda: seconds)


class _SimDrone:
    """The rclpy node UAVTools talks to, standing in for MAVROS and a drone.

    An armed drone in OFFBOARD flies straight to each setpoint, but never further than
    `reach` metres from its spawn point (an obstacle it can't pass), and turns to the
    setpoint heading only if `turns`. MAVROS sends a switch to any mode in `ignored_modes`, but
    PX4 stays in its current mode (e.g. PX4 dead behind MAVROS). AUTO.LAND puts it on the
    ground if `lands`, still armed
    (PX4 disarms only seconds after touchdown); with a `touchdown_delay` it first hangs 0.2 m
    above the ground, in the air, for that long. `ground(x, y)` is the altitude of the surface
    below; the drone reports being on the ground at or below it, and its rangefinder reports
    the height above ground (NaN without a `rangefinder`). It reports a velocity of `speed` m/s
    east (0 by default); after `lose_link` it reports nothing more. Its clock runs at
    `real_time_factor` times wall time from `sim_start` (the wall clock's time by default), it
    flies toward a setpoint at no more than `top_speed` m/s of that clock (PX4's
    own cap; unlimited by default), and `setpoint_times` holds each setpoint's arrival on it.
    Its PX4 parameters (`params`, PX4's defaults unless given) are served through MAVROS's
    parameter services and react to a change the way PX4's position controller does; with
    `params_loaded=False` MAVROS has not pulled them yet and reports each one as not set.
    Arming moves it by `arm_shift` metres (e.g. a bump on the ground), and `armed_at` holds the
    number of setpoints received before the last accepted arming and `armed_time` its clock
    time; for `spoolup` seconds of its clock after arming it doesn't move (PX4 spooling up its
    motors and ramping its climb).
    """

    def __init__(
        self,
        observation,
        settings,
        *,
        reach=math.inf,
        turns=True,
        lands=True,
        arms=True,
        ignored_modes=(),
        ground=lambda x, y: 0.0,
        rangefinder=True,
        touchdown_delay=0.0,
        speed=0.0,
        real_time_factor=1.0,
        sim_start: float | None = None,
        top_speed=math.inf,
        params: dict[str, float] | None = None,
        params_loaded=True,
        arm_shift=(0.0, 0.0, 0.0),
        spoolup=0.0,
    ) -> None:
        self._observation = observation
        self._settings = settings
        self.params = {**_PX4_DEFAULTS, **(params or {})}
        self._px4_parameters_update()
        self._params_loaded = params_loaded
        # ("get", name) and ("set", name, value), in the order MAVROS received them.
        self.param_calls: list[tuple[str, str] | tuple[str, str, float]] = []
        self._reach = reach
        self._turns = turns
        self._lands = lands
        self._arms = arms
        self._ignored_modes = ignored_modes
        self._ground = ground
        self._rangefinder = rangefinder
        self._rangefinder_silent = False
        self._touchdown_delay = touchdown_delay
        self._speed = speed
        self._top_speed = top_speed
        self._arm_shift = arm_shift
        self.armed_at: int | None = None
        self._spoolup = spoolup
        self.armed_time = -math.inf
        self.clock = _SimClock(real_time_factor, sim_start)
        self._lock = threading.Lock()
        self.setpoints: list[tuple[float, float, float, float]] = []
        self.setpoint_times: list[float] = []
        self.modes: list[str] = []
        self.arming_calls: list[bool] = []
        self.mode = "AUTO.LOITER"
        self.armed = False
        self.connected = True
        self.pose = (0.0, 0.0, 0.0, 0.0)
        self._start = self.pose
        self._moved_at = self.clock.seconds()

    # rclpy.node.Node surface used by UAVTools.

    def get_logger(self) -> MagicMock:
        return MagicMock(name="logger")

    def get_clock(self) -> _SimClock:
        return self.clock

    def create_publisher(self, msg_type, topic: str, qos) -> SimpleNamespace:
        assert topic == "/mavros/setpoint_position/local"
        return SimpleNamespace(publish=self._setpoint)

    def create_client(self, srv_type, name: str) -> _Client:
        handlers = {
            "/mavros/set_mode": self._set_mode,
            "/mavros/cmd/arming": self._arming,
            "/mavros/param/get_parameters": self._get_parameters,
            "/mavros/param/set_parameters": self._set_parameters,
        }
        return _Client(handlers.get(name, lambda _: SimpleNamespace(success=False)))

    # Scenario control.

    def spawn(
        self,
        x: float,
        y: float,
        z: float,
        yaw_deg: float,
        *,
        airborne: bool,
        armed: bool | None = None,
    ) -> None:
        with self._lock:
            self.pose = self._start = (x, y, z, yaw_deg)
            self._moved_at = self.clock.seconds()
            self.armed = airborne if armed is None else armed
            self.mode = "AUTO.LOITER" if airborne else "POSCTL"
        self._report()

    def stop_rangefinder(self) -> None:
        """The rangefinder goes silent while the rest of the telemetry keeps coming."""
        with self._lock:
            self._rangefinder_silent = True

    def lose_link(self) -> None:
        """A real Link loss: MAVROS reports the link down, and the drone reports nothing more."""
        with self._lock:
            self.connected = False
        self.report_link_down()

    def report_link_down(self) -> None:
        """MAVROS's wall-clock heartbeat timeout: link down, disarmed and in no mode."""
        self._observation.subscriptions[self._settings.topic_namespace + "/state"](
            SimpleNamespace(mode="", armed=False, connected=False)
        )

    def setpoint_count(self) -> int:
        with self._lock:
            return len(self.setpoints)

    def next_setpoint(self, after: int) -> tuple[float, float, float, float]:
        """Wait for a setpoint published after the first `after` ones and return the latest."""
        deadline = time.time() + _TIMEOUT
        while self.setpoint_count() <= after:
            assert time.time() < deadline, "no setpoint published"
            time.sleep(0.01)
        with self._lock:
            return self.setpoints[-1]

    # MAVROS side.

    def _setpoint(self, msg: _PoseStamped) -> None:
        p, q = msg.pose.position, msg.pose.orientation
        yaw_deg = math.degrees(2.0 * math.atan2(q.z, q.w))
        now = self.clock.seconds()
        with self._lock:
            self.setpoints.append((p.x, p.y, p.z, yaw_deg))
            self.setpoint_times.append(now)
            elapsed, self._moved_at = now - self._moved_at, now
            if self.mode != "OFFBOARD" or not self.armed:
                return
            if now - self.armed_time < self._spoolup:
                return
            sx, sy, sz, _ = self._start
            dx, dy, dz = p.x - sx, p.y - sy, p.z - sz
            scale = min(1.0, self._reach / max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-9))
            goal = (sx + dx * scale, sy + dy * scale, sz + dz * scale)
            here = self.pose[:3]
            gap = math.dist(here, goal)
            fraction = min(1.0, self._top_speed * elapsed / gap) if gap > 0.0 else 1.0
            yaw = yaw_deg if self._turns else self.pose[3]
            self.pose = (*(h + (g - h) * fraction for h, g in zip(here, goal, strict=True)), yaw)
        self._report()

    def _set_mode(self, request) -> SimpleNamespace:
        with self._lock:
            self.modes.append(request.custom_mode)
            if request.custom_mode in self._ignored_modes:
                return SimpleNamespace(mode_sent=True)
            self.mode = request.custom_mode
            if self.mode == "AUTO.LAND" and self._lands:
                x, y, _, yaw = self.pose
                if self._touchdown_delay:
                    self.pose = (x, y, self._ground(x, y) + 0.2, yaw)
                    threading.Timer(self._touchdown_delay, self._touch_down).start()
                else:
                    self.pose = (x, y, self._ground(x, y), yaw)
        self._report()
        return SimpleNamespace(mode_sent=True)

    def _touch_down(self) -> None:
        with self._lock:
            x, y, _, yaw = self.pose
            self.pose = (x, y, self._ground(x, y), yaw)
        self._report()

    def _arming(self, request) -> SimpleNamespace:
        self.arming_calls.append(request.value)
        if not self._arms:
            return SimpleNamespace(success=False)
        with self._lock:
            self.armed = request.value
            if request.value:
                self.armed_at = len(self.setpoints)
                self.armed_time = self.clock.seconds()
                x, y, z, yaw = self.pose
                dx, dy, dz = self._arm_shift
                self.pose = (x + dx, y + dy, z + dz, yaw)
        self._report()
        return SimpleNamespace(success=True)

    def _get_parameters(self, request) -> SimpleNamespace:
        self.param_calls.extend(("get", name) for name in request.names)
        values = []
        for name in request.names:
            if self._params_loaded and name in self.params:
                values.append(SimpleNamespace(type=_DOUBLE, double_value=self.params[name]))
            else:
                values.append(SimpleNamespace(type=_NOT_SET, double_value=0.0))
        return SimpleNamespace(values=values)

    def _set_parameters(self, request) -> SimpleNamespace:
        for parameter in request.parameters:
            assert parameter.value.type == _DOUBLE
            self.param_calls.append(("set", parameter.name, parameter.value.double_value))
            self.params[parameter.name] = parameter.value.double_value
        self._px4_parameters_update()
        return SimpleNamespace(
            results=[SimpleNamespace(successful=True, reason="") for _ in request.parameters]
        )

    def _px4_parameters_update(self) -> None:
        """PX4's position controller on a parameter change (MulticopterPositionControl.cpp)."""
        p = self.params
        if p["MPC_XY_VEL_ALL"] >= 0.0:
            p["MPC_XY_VEL_MAX"] = p["MPC_XY_CRUISE"] = p["MPC_VEL_MANUAL"] = p["MPC_XY_VEL_ALL"]
        if p["MPC_Z_VEL_ALL"] >= 0.0:
            p["MPC_Z_VEL_MAX_UP"] = p["MPC_Z_V_AUTO_UP"] = p["MPC_Z_VEL_ALL"]
            p["MPC_Z_VEL_MAX_DN"] = p["MPC_Z_V_AUTO_DN"] = p["MPC_Z_VEL_ALL"] * 0.75
        p["MPC_XY_CRUISE"] = min(p["MPC_XY_CRUISE"], p["MPC_XY_VEL_MAX"])
        p["MPC_VEL_MANUAL"] = min(p["MPC_VEL_MANUAL"], p["MPC_XY_VEL_MAX"])
        p["MPC_VEL_MAN_BACK"] = min(p["MPC_VEL_MAN_BACK"], p["MPC_VEL_MANUAL"])
        p["MPC_VEL_MAN_SIDE"] = min(p["MPC_VEL_MAN_SIDE"], p["MPC_VEL_MANUAL"])
        p["MPC_Z_V_AUTO_UP"] = min(p["MPC_Z_V_AUTO_UP"], p["MPC_Z_VEL_MAX_UP"])
        p["MPC_Z_V_AUTO_DN"] = min(p["MPC_Z_V_AUTO_DN"], p["MPC_Z_VEL_MAX_DN"])

    def _report(self) -> None:
        with self._lock:
            x, y, z, yaw_deg = self.pose
            if not self.connected:
                return
            state = SimpleNamespace(mode=self.mode, armed=self.armed, connected=True)
            rangefinder_silent = self._rangefinder_silent
        height_above_ground = z - self._ground(x, y)
        # mavros_msgs/ExtendedState landed_state: 1 = on ground, 2 = in air.
        extended_state = SimpleNamespace(landed_state=1 if height_above_ground <= 0.0 else 2)
        # A level drone's range is its height; min_range 0 keeps the landed reading of 0 valid.
        rangefinder = SimpleNamespace(
            range=height_above_ground if self._rangefinder else math.nan,
            min_range=0.0,
            max_range=100.0,
        )
        half_yaw = math.radians(yaw_deg) / 2.0
        odometry = SimpleNamespace(
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=x, y=y, z=z),
                    orientation=SimpleNamespace(
                        x=0.0, y=0.0, z=math.sin(half_yaw), w=math.cos(half_yaw)
                    ),
                )
            ),
            # MAVROS sends the twist in the body axes: east is rotated by the heading.
            twist=SimpleNamespace(
                twist=SimpleNamespace(
                    linear=SimpleNamespace(
                        x=self._speed * math.cos(math.radians(yaw_deg)),
                        y=-self._speed * math.sin(math.radians(yaw_deg)),
                        z=0.0,
                    )
                )
            ),
        )
        self._observation.subscriptions[self._settings.topic_namespace + "/state"](state)
        self._observation.subscriptions[self._settings.topic_odom](odometry)
        topic = self._settings.topic_namespace + "/extended_state"
        self._observation.subscriptions[topic](extended_state)
        if not rangefinder_silent:
            topic = self._settings.topic_namespace + "/rangefinder_down"
            self._observation.subscriptions[topic](rangefinder)


class _ToolSeam:
    """UAVTools wired to a real Observation node, a real constraint service and a _SimDrone."""

    def __init__(
        self,
        ros_stubs,
        monkeypatch,
        no_fly_zones: list[NoFlyZone] | None = None,
        max_speed: float | None = None,
        **drone,
    ) -> None:
        ros_stubs["geometry_msgs.msg"].PoseStamped = _PoseStamped
        ros_stubs["geometry_msgs.msg"].Point = SimpleNamespace
        ros_stubs["geometry_msgs.msg"].Quaternion = SimpleNamespace
        ros_stubs["mavros_msgs.srv"].SetMode = SimpleNamespace(Request=SimpleNamespace)
        ros_stubs["mavros_msgs.srv"].CommandBool = SimpleNamespace(Request=SimpleNamespace)
        ros_stubs["rcl_interfaces.msg"].Parameter = SimpleNamespace
        ros_stubs["rcl_interfaces.msg"].ParameterValue = SimpleNamespace
        ros_stubs["rcl_interfaces.msg"].ParameterType = SimpleNamespace(
            PARAMETER_NOT_SET=_NOT_SET, PARAMETER_DOUBLE=_DOUBLE
        )
        ros_stubs["rcl_interfaces.srv"].GetParameters = SimpleNamespace(
            Request=SimpleNamespace, Response=SimpleNamespace
        )
        ros_stubs["rcl_interfaces.srv"].SetParameters = SimpleNamespace(
            Request=SimpleNamespace, Response=SimpleNamespace
        )
        from peace.nodes import observation
        from peace.platforms import uav_tools

        self.settings = PeaceSettings(
            _env_file=None,
            action_enable_control=True,
            action_command_timeout=_COMMAND_TIMEOUT,
            action_max_altitude=50.0,
            action_min_clearance=0.5,
            action_horizontal_limit=100.0,
            geofence_no_fly_zones=no_fly_zones or [],
            action_max_speed=max_speed,
        )
        monkeypatch.setattr(observation, "get_settings", lambda: self.settings)
        self.observation = observation.ObservationNode()
        self.drone = _SimDrone(self.observation, self.settings, **drone)
        # MAVROS and the Observation node share the ROS clock (sim time in SITL).
        self.observation.clock = self.drone.clock
        self.tools = uav_tools.UAVTools(
            node=self.drone,
            observation=self.observation,
            constraint_svc=ConstraintEnforcementService(
                min_clearance=self.settings.action_min_clearance,
                max_altitude=self.settings.action_max_altitude,
                horizontal_limit=self.settings.action_horizontal_limit,
                no_fly_zones=self.settings.geofence_no_fly_zones,
                max_speed=self.settings.action_max_speed,
            ),
            settings=self.settings,
        )

    def scene(self, *objects: LocalizedObject, age: float = 0.0) -> None:
        scene = Scene(timestamp=self.drone.clock.seconds() - age, summary="", objects=list(objects))
        scene_cb = self.observation.subscriptions[self.settings.topic_scene]
        scene_cb(_String(scene.model_dump_json()))

    def measured(self) -> tuple[float, float, float, float]:
        state = self.observation.get_robot_state()
        return state.position_x, state.position_y, state.position_z, math.degrees(state.heading)


@pytest.fixture
def seam(ros_stubs, monkeypatch):
    built: list[_ToolSeam] = []

    def make(**kwargs) -> _ToolSeam:
        built.append(_ToolSeam(ros_stubs, monkeypatch, **kwargs))
        return built[-1]

    yield make
    for s in built:
        s.tools.stop_safely()


def _assert_pose(actual, expected) -> None:
    assert actual == pytest.approx(expected, abs=1e-6)


# ── Success and failure flags ─────────────────────────────────────────────────


def test_a_reached_waypoint_succeeds_and_reports_the_measured_position(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 90.0, airborne=True)

    result = s.tools.execute("waypoint", {"x": 10.0, "y": -5.0})

    assert result.outcome == "succeeded"
    assert result.message == (
        "Moved to waypoint (10.0,-5.0,5.0)m. Position: (10.0,-5.0,5.0)m, yaw=90°, alt=5.0m"
    )


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("waypoint", {"x": 10.0, "y": 0.0, "yaw": 0.0}),
        ("forward", {"dist": 10.0}),
        ("up", {"dist": 10.0}),
    ],
)
def test_an_unreached_target_fails_and_holds_at_the_measured_position_and_heading(seam, tool, args):
    s = seam(reach=4.0, turns=False)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0 if tool == "forward" else 90.0, airborne=True)

    result = s.tools.execute(tool, args)
    published = s.drone.setpoint_count()

    assert result.outcome == "failed"
    assert "(arrival timeout)" in result.message
    stopped = s.measured()
    assert math.dist(stopped[:3], (0.0, 0.0, 5.0)) == pytest.approx(4.0)
    _assert_pose(s.drone.next_setpoint(after=published), stopped)


def test_a_takeoff_that_does_not_reach_its_altitude_fails_and_holds(seam):
    s = seam(reach=1.0)
    s.drone.spawn(2.0, 3.0, 0.0, 45.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})
    published = s.drone.setpoint_count()

    assert result.outcome == "failed"
    assert result.message == "Takeoff timeout — current altitude=1.0m (target=5.0m)"
    _assert_pose(s.drone.next_setpoint(after=published), (2.0, 3.0, 1.0, 45.0))


def test_a_takeoff_that_reaches_its_altitude_succeeds(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})

    assert result.outcome == "succeeded"
    assert result.message == "Takeoff complete. Altitude=5.0m"


def test_a_takeoff_whose_arming_is_rejected_fails_and_holds_on_the_ground(seam):
    s = seam(arms=False)
    s.drone.spawn(2.0, 3.0, 0.0, 45.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})
    published = s.drone.setpoint_count()

    assert result.outcome == "failed"
    assert result.message == "Arming failed before takeoff"
    _assert_pose(s.drone.next_setpoint(after=published), (2.0, 3.0, 0.0, 45.0))


def test_a_landing_without_touchdown_in_time_fails(seam, monkeypatch):
    from peace.platforms import uav_tools

    monkeypatch.setattr(uav_tools, "_LAND_SLACK_S", 0.0)
    s = seam(lands=False)
    s.drone.spawn(0.0, 0.0, 0.5, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result.outcome == "failed"
    assert result.message.startswith("Land timeout")
    assert s.drone.modes == ["AUTO.LAND"]


def test_a_landing_succeeds_at_touchdown_before_the_drone_disarms(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result.outcome == "succeeded"
    assert result.message == "Landed at (0.0,0.0), altitude=0.00m"
    assert s.observation.get_robot_state().armed


def _make_touchdown_budget_the_drop(monkeypatch) -> None:
    """Make the touchdown budget the drop in metres, as seconds; call after building the seam.

    Imported before the seam swaps in the ROS message stubs, uav_tools would bind mocks.
    """
    from peace.platforms import uav_tools

    monkeypatch.setattr(uav_tools, "_LAND_DESCENT_RATE", 1.0)
    monkeypatch.setattr(uav_tools, "_LAND_SLACK_S", 0.0)


def test_a_landing_over_ground_below_the_origin_waits_for_the_height_above_ground(
    seam, monkeypatch
):
    # Altitude 0.5 m, height above ground 2.5 m: touchdown after 1 s, within 2.5 s but not 0.5 s.
    s = seam(ground=lambda x, y: -2.0, touchdown_delay=1.0)
    _make_touchdown_budget_the_drop(monkeypatch)
    s.drone.spawn(0.0, 0.0, 0.5, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result == ToolResult(outcome="succeeded", message="Landed at (0.0,0.0), altitude=-2.00m")


def test_a_landing_on_a_roof_times_out_by_the_height_above_ground_not_the_altitude(
    seam, monkeypatch
):
    # Altitude 2.5 m, height above ground 0.5 m: touchdown after 1 s, past the 0.5 s budget.
    s = seam(ground=lambda x, y: 2.0, touchdown_delay=1.0)
    _make_touchdown_budget_the_drop(monkeypatch)
    s.drone.spawn(0.0, 0.0, 2.5, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result.outcome == "failed"
    assert result.message.startswith("Land timeout")


# ── Landing constraints ───────────────────────────────────────────────────────


def _person(x: float, y: float, *, depth_valid: bool = True) -> LocalizedObject:
    return LocalizedObject(
        id=0,
        label="person",
        bbox=[10, 10, 50, 50],
        confidence=0.9,
        depth_meters=12.0 if depth_valid else None,
        position_x=x if depth_valid else None,
        position_y=y if depth_valid else None,
        position_z=0.0 if depth_valid else None,
        depth_valid=depth_valid,
    )


def test_a_landing_whose_move_falls_short_fails_and_holds_without_landing(seam):
    s = seam(reach=4.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {"x": 10.0, "y": 0.0})
    published = s.drone.setpoint_count()

    assert result.outcome == "failed"
    assert result.message.startswith("Navigating to landing position (arrival timeout)")
    assert "AUTO.LAND" not in s.drone.modes
    _assert_pose(s.drone.next_setpoint(after=published), s.measured())
    assert s.measured()[2] == pytest.approx(5.0)


def test_a_landing_outside_the_geofence_fails_without_commanding_anything(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {"x": 150.0, "y": 0.0})

    assert result.outcome == "failed"
    assert result.message.startswith("Safety violation")
    assert s.drone.setpoints == []
    assert s.drone.modes == []


def test_a_landing_here_near_an_object_is_refused_without_commanding_anything(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(2.0, 0.0))

    result = s.tools.execute("land", {})

    assert result == ToolResult(
        outcome="failed",
        message=(
            "Safety violation — Landing keep-out violated: 'person' at (2.0, 0.0) is "
            "2.0 m from the landing spot (0.0, 0.0); at least 3 m required"
        ),
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_a_landing_at_a_spot_near_an_object_is_refused_and_the_drone_holds_there(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(12.0, 1.0))

    result = s.tools.execute("land", {"x": 10.0, "y": 0.0})
    published = s.drone.setpoint_count()

    assert result.outcome == "failed"
    assert result.message.startswith("Safety violation — Landing keep-out violated: ")
    assert "AUTO.LAND" not in s.drone.modes
    _assert_pose(s.drone.next_setpoint(after=published), (10.0, 0.0, 5.0, 0.0))
    _assert_pose(s.measured(), (10.0, 0.0, 5.0, 0.0))


def test_a_landing_spot_clear_of_objects_lands_even_when_the_drone_hovers_just_short_of_it(seam):
    s = seam()
    s.drone.spawn(10.4, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(13.1, 0.0))

    result = s.tools.execute("land", {"x": 10.0, "y": 0.0})

    assert result == ToolResult(outcome="succeeded", message="Landed at (10.0,0.0), altitude=0.00m")
    assert s.drone.modes == ["AUTO.LAND"]


def test_a_landing_clear_of_objects_ignores_objects_without_a_position(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(4.0, 0.0), _person(0.0, 0.0, depth_valid=False))

    result = s.tools.execute("land", {})

    assert result == ToolResult(outcome="succeeded", message="Landed at (0.0,0.0), altitude=0.00m")
    assert s.drone.modes == ["AUTO.LAND"]


def test_a_rejected_arming_fails(seam):
    s = seam(arms=False)
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("arm", {})

    assert result.outcome == "failed"
    assert result.message == "Arming failed"


# Wall seconds without telemetry before the Link loss, shortened from 5 s for these tests.
_SHORT_LINK_TIMEOUT_S = 0.5


def _shorten_the_link_timeout(monkeypatch) -> None:
    from peace.nodes import observation

    monkeypatch.setattr(observation, "_LINK_TIMEOUT_S", _SHORT_LINK_TIMEOUT_S)


@pytest.mark.parametrize("tool", ["arm", "takeoff", "land", "waypoint"])
def test_a_tool_without_a_flight_controller_link_aborts_without_commanding_anything(
    seam, monkeypatch, tool
):
    s = seam()
    _shorten_the_link_timeout(monkeypatch)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.drone.lose_link()
    time.sleep(_SHORT_LINK_TIMEOUT_S + 0.1)
    args = {"x": 1.0, "y": 0.0} if tool == "waypoint" else {}

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="aborted",
        message="No link to the robot — cannot command it",
    )
    assert (s.drone.arming_calls, s.drone.modes, s.drone.setpoints) == ([], [], [])


# Wall seconds a tool may take to return once the link is lost (polls run every 0.2 s at most).
_LINK_LOSS_REACTION_S = 1.0


def test_a_mavros_link_down_report_while_telemetry_arrives_neither_aborts_nor_skips_the_safe_stop(
    seam,
):
    s = seam(max_speed=5.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    threading.Timer(0.3, s.drone.report_link_down).start()

    result = s.tools.execute("waypoint", {"x": 5.0, "y": 0.0})
    s.drone.report_link_down()
    s.tools.stop_safely()

    assert result.outcome == "succeeded"
    assert s.drone.modes == ["OFFBOARD", "AUTO.LOITER"]


@pytest.mark.parametrize(
    ("tool", "args", "airborne"),
    [
        ("waypoint", {"x": 20.0, "y": 0.0}, True),
        ("rotate", {"degrees": 180.0}, True),
        ("land", {}, True),
        ("takeoff", {"altitude": 20.0}, False),
    ],
)
def test_a_tool_whose_link_drops_mid_wait_aborts_once_the_link_times_out(
    seam, monkeypatch, tool, args, airborne
):
    # 1 m/s caps every move, so each wait would otherwise last well over 10 s.
    s = seam(max_speed=1.0, top_speed=1.0, touchdown_delay=30.0)
    _shorten_the_link_timeout(monkeypatch)
    s.drone.spawn(0.0, 0.0, 5.0 if airborne else 0.0, 0.0, airborne=airborne)
    threading.Timer(0.5, s.drone.lose_link).start()
    started = time.monotonic()

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="aborted",
        message="No link to the robot — cannot command it",
    )
    assert time.monotonic() - started < 0.5 + _SHORT_LINK_TIMEOUT_S + _LINK_LOSS_REACTION_S


# ── Mode switches ─────────────────────────────────────────────────────────────

# PX4 time per mode switch before it counts as failed (UAVTools._set_mode's default).
_MODE_SWITCH_DEADLINE = 5.0


def test_a_mode_switch_px4_accepts_but_never_reports_fails_at_its_deadline(seam):
    # 20x real time, so the switch's deadline passes in a quarter of a wall second.
    s = seam(ignored_modes=("OFFBOARD",), real_time_factor=20.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    started = s.drone.clock.seconds()

    result = s.tools.execute("waypoint", {"x": 10.0, "y": 0.0})

    assert result == ToolResult(
        outcome="failed",
        message="'waypoint' raised RobotError: Failed to switch to OFFBOARD mode",
    )
    elapsed = s.drone.clock.seconds() - started
    assert _MODE_SWITCH_DEADLINE <= elapsed < _MODE_SWITCH_DEADLINE + 1.0
    assert s.drone.modes == ["OFFBOARD"]


@pytest.mark.parametrize(
    ("tool", "args", "ignored_mode", "airborne"),
    [
        ("land", {}, "AUTO.LAND", True),
        ("takeoff", {}, "OFFBOARD", False),
        ("waypoint", {"x": 10.0, "y": 0.0}, "OFFBOARD", True),
    ],
)
def test_a_mode_switch_ends_once_the_link_times_out_while_px4_has_not_reported_it(
    seam, monkeypatch, tool, args, ignored_mode, airborne
):
    s = seam(ignored_modes=(ignored_mode,))
    _shorten_the_link_timeout(monkeypatch)
    s.drone.spawn(0.0, 0.0, 5.0 if airborne else 0.0, 0.0, airborne=airborne)
    threading.Timer(0.5, s.drone.lose_link).start()
    started = time.monotonic()

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="aborted",
        message="No link to the robot — cannot command it",
    )
    assert time.monotonic() - started < 0.5 + _SHORT_LINK_TIMEOUT_S + _LINK_LOSS_REACTION_S


def test_a_mode_switch_ends_when_a_frozen_simulator_stops_the_flight_controller_status(
    seam, monkeypatch
):
    s = seam(ignored_modes=("AUTO.LAND",))
    from peace.nodes import observation

    # 0.5 wall seconds without a status count as a Link loss, instead of 5.
    monkeypatch.setattr(observation, "_LINK_TIMEOUT_S", 0.5)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    # Sim time stops, so neither the switch's deadline nor the setpoint stream's next tick
    # comes, and the drone reports nothing more.
    threading.Timer(0.5, s.drone.clock.freeze).start()
    result: list[ToolResult] = []
    started = time.monotonic()

    landing = threading.Thread(
        target=lambda: result.append(s.tools.execute("land", {})), daemon=True
    )
    landing.start()
    landing.join(timeout=_TIMEOUT)

    assert not landing.is_alive(), "the mode switch waits for a frozen clock"
    assert result == [
        ToolResult(
            outcome="aborted",
            message="No link to the robot — cannot command it",
        )
    ]
    assert time.monotonic() - started < 0.5 + 0.5 + _LINK_LOSS_REACTION_S


def test_the_safe_stop_ends_when_a_frozen_simulator_stops_the_flight_controller_status(
    seam, monkeypatch
):
    s = seam()
    from peace.nodes import observation

    monkeypatch.setattr(observation, "_LINK_TIMEOUT_S", 0.5)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    assert s.tools.execute("waypoint", {"x": 1.0, "y": 0.0}).outcome == "succeeded"
    # Frozen while PX4 still reads OFFBOARD: the switch to AUTO.LOITER is never confirmed.
    s.drone.clock.freeze()
    started = time.monotonic()

    stop = threading.Thread(target=s.tools.stop_safely, daemon=True)
    stop.start()
    stop.join(timeout=_TIMEOUT)

    assert not stop.is_alive(), "the safe stop waits for a frozen clock"
    assert time.monotonic() - started < 0.5 + _LINK_LOSS_REACTION_S


def test_a_landing_whose_auto_land_switch_fails_holds_the_measured_position(seam):
    s = seam(ignored_modes=("AUTO.LAND",), real_time_factor=20.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {"x": 10.0, "y": 0.0})
    published = s.drone.setpoint_count()

    assert result == ToolResult(outcome="failed", message="Failed to set AUTO.LAND mode")
    assert s.drone.modes == ["OFFBOARD", "AUTO.LAND"]
    assert s.drone.mode == "OFFBOARD"
    _assert_pose(s.drone.next_setpoint(after=published), s.measured())
    _assert_pose(s.measured(), (10.0, 0.0, 5.0, 0.0))


def test_the_setpoint_stream_never_pauses_past_px4s_offboard_loss_timeout_while_landing(seam):
    # PX4's offboard-loss failsafe acts after COM_OF_LOSS_T (1 s by default) without setpoints.
    s = seam(ignored_modes=("AUTO.LAND",), real_time_factor=20.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    s.tools.execute("land", {"x": 10.0, "y": 0.0})
    s.drone.next_setpoint(after=s.drone.setpoint_count())

    times = s.drone.setpoint_times
    assert max(b - a for a, b in itertools.pairwise(times)) < 1.0


def test_a_landing_stops_the_setpoint_stream_once_px4_reports_auto_land(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {"x": 10.0, "y": 0.0})
    published = s.drone.setpoint_count()
    time.sleep(0.3)  # three stream periods

    assert result.outcome == "succeeded", result.message
    assert s.drone.setpoint_count() == published


def test_a_takeoff_whose_offboard_switch_fails_leaves_no_setpoint_stream(seam):
    s = seam(ignored_modes=("OFFBOARD",), real_time_factor=20.0)
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})
    published = s.drone.setpoint_count()
    time.sleep(0.3)  # three stream periods of wall time; 6 s of the drone's clock

    assert result == ToolResult(
        outcome="failed", message="Failed to switch to OFFBOARD mode for takeoff"
    )
    assert s.drone.setpoint_count() == published
    assert s.drone.arming_calls == []


@pytest.mark.parametrize(
    ("tool", "args"), [("rotate", {"degrees": 90.0}), ("localize_object", {"label": "person"})]
)
def test_a_turn_whose_hold_cannot_switch_to_offboard_fails(seam, tool, args):
    s = seam(ignored_modes=("OFFBOARD",), real_time_factor=20.0)
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(0.0, 12.0))

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="failed",
        message=f"'{tool}' raised RobotError: Failed to switch to OFFBOARD mode",
    )
    assert s.drone.modes == ["OFFBOARD"]


def test_disarming_an_already_disarmed_drone_succeeds_without_an_arming_call(seam):
    s = seam(arms=False)
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("disarm", {})

    assert result == ToolResult(outcome="succeeded", message="Already disarmed")
    assert s.drone.arming_calls == []


def test_arming_on_the_ground_is_allowed(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("arm", {})

    assert result == ToolResult(outcome="succeeded", message="Armed successfully")
    assert s.drone.arming_calls == [True]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("forward", {}),
        ("backward", {}),
        ("left", {}),
        ("right", {}),
        ("up", {}),
        ("down", {}),
        ("rotate", {"degrees": 90.0}),
        ("waypoint", {"x": 5.0, "y": 0.0, "z": 5.0}),
        ("navigate_to_object", {"label": "person"}),
        ("localize_object", {"label": "person"}),
        ("land", {}),
    ],
)
@pytest.mark.parametrize(("armed", "reason"), [(False, "disarmed"), (True, "on the ground")])
def test_a_movement_on_the_ground_fails_at_once_without_commanding_anything(
    seam, tool, args, armed, reason
):
    s = seam()
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False, armed=armed)
    s.scene(
        LocalizedObject(
            id=0,
            label="person",
            bbox=[10, 10, 50, 50],
            confidence=0.9,
            depth_meters=12.0,
            position_x=12.0,
            position_y=0.0,
            position_z=0.0,
            depth_valid=True,
        )
    )
    started = time.time()

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="failed", message=f"Not airborne ({reason}) — take off first"
    )
    assert time.time() - started < _COMMAND_TIMEOUT
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_a_missing_object_fails(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("navigate_to_object", {"label": "car"})

    assert result.outcome == "failed"
    assert result.message == "Object 'car' not found or depth invalid"


def test_an_object_without_depth_cannot_be_approached(seam):
    s = seam()
    s.drone.spawn(1.0, 2.0, 5.0, 0.0, airborne=True)
    s.scene(_person(0.0, 0.0, depth_valid=False))

    result = s.tools.execute("navigate_to_object", {"label": "person"})

    assert result == ToolResult(
        outcome="failed", message="Object 'person' not found or depth invalid"
    )
    assert s.drone.setpoints == []


def test_an_object_last_seen_more_than_5_s_ago_is_refused_with_its_age(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(12.0, 0.0), age=60.0)

    result = s.tools.execute("navigate_to_object", {"label": "person"})

    assert result.outcome == "failed"
    match = re.fullmatch(
        r"Object 'person' was last seen (\d+\.\d) s ago \(limit 5 s\)", result.message
    )
    assert match, result.message
    assert float(match.group(1)) == pytest.approx(60.0, abs=0.5)
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_an_object_last_seen_within_5_s_is_approached(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(12.0, 0.0), age=3.0)

    result = s.tools.execute("navigate_to_object", {"label": "person"})

    assert result.outcome == "succeeded", result.message
    assert result.message.startswith("Approached 'person' to 2.0m")


@pytest.mark.parametrize(("age", "outcome"), [(3.0, "succeeded"), (60.0, "failed")])
def test_the_scene_age_is_measured_on_the_ros_clock_the_scene_was_stamped_on(seam, age, outcome):
    # SITL sim time counts from the simulator's start, far behind the wall clock.
    s = seam(sim_start=1000.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(12.0, 0.0), age=age)

    result = s.tools.execute("navigate_to_object", {"label": "person"})

    assert result.outcome == outcome, result.message
    if outcome == "failed":
        assert result.message.startswith(f"Object 'person' was last seen {age:.0f}.")


def test_a_geofence_violation_fails_without_moving(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("waypoint", {"x": 150.0, "y": 0.0})

    assert result.outcome == "failed"
    assert result.message.startswith("Safety violation")
    assert s.drone.setpoints == []


_GARDEN = NoFlyZone(name="private garden", x=(-40.0, -20.0), y=(0.0, 20.0))
_GARDEN_REFUSAL = (
    "Safety violation — No-fly zone violated: target (-30.0, 10.0) is inside "
    "'private garden' (x -40 to -20 m, y 0 to 20 m)"
)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("waypoint", {"x": -30.0, "y": 10.0}),
        ("localize_object", {"label": "person", "x": -30.0, "y": 10.0}),
        ("land", {"x": -30.0, "y": 10.0}),
    ],
)
def test_a_target_inside_a_no_fly_zone_is_refused_without_commanding_anything(seam, tool, args):
    s = seam(no_fly_zones=[_GARDEN])
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute(tool, args)

    assert result == ToolResult(outcome="failed", message=_GARDEN_REFUSAL)
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_a_plain_landing_inside_a_no_fly_zone_is_refused_without_commanding_anything(seam):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-30.0, 10.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result == ToolResult(
        outcome="failed",
        message=(
            "Safety violation — No-fly zone violated: landing spot (-30.0, 10.0) is inside "
            "'private garden' (x -40 to -20 m, y 0 to 20 m)"
        ),
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_a_plain_landing_outside_every_no_fly_zone_lands(seam):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-19.0, 10.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result.outcome == "succeeded", result.message
    assert s.drone.modes == ["AUTO.LAND"]


def test_a_plain_landing_beyond_the_horizontal_limit_lands(seam):
    # Only the No-fly zones bind a plain landing: a drone that drifted out must still come down.
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(150.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result.outcome == "succeeded", result.message
    assert s.drone.modes == ["AUTO.LAND"]


def test_a_landing_spot_within_the_site_tolerance_inside_a_no_fly_zone_is_refused(seam):
    # The drone hovers 0.3 m east of the garden: close enough to land without a move first.
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-19.8, 10.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {"x": -20.1, "y": 10.0})

    assert result == ToolResult(
        outcome="failed",
        message=(
            "Safety violation — No-fly zone violated: target (-20.1, 10.0) is inside "
            "'private garden' (x -40 to -20 m, y 0 to 20 m)"
        ),
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_a_landing_spot_just_outside_a_no_fly_zone_is_refused_while_the_drone_hovers_inside(seam):
    # The spot is 0.4 m from the drone, within the site tolerance, so no move comes first.
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-20.2, 10.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {"x": -19.8, "y": 10.0})

    assert result == ToolResult(
        outcome="failed",
        message=(
            "Safety violation — No-fly zone violated: the drone at (-20.2, 10.0) is inside "
            "'private garden' (x -40 to -20 m, y 0 to 20 m)"
        ),
    )
    assert s.drone.modes == []


def test_a_waypoint_just_outside_a_no_fly_zone_is_flown(seam):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("waypoint", {"x": -19.0, "y": 10.0})

    assert result.outcome == "succeeded", result.message
    _assert_pose(s.measured()[:2], (-19.0, 10.0))


_GARDEN_CROSSING = (
    "Safety violation — No-fly zone violated: path from (-10.0, 10.0) to (-50.0, 10.0) "
    "crosses 'private garden' (x -40 to -20 m, y 0 to 20 m)"
)


@pytest.mark.parametrize(
    ("tool", "args", "yaw_deg"),
    [
        ("waypoint", {"x": -50.0, "y": 10.0}, 0.0),
        ("forward", {"dist": 40.0}, 180.0),
        ("backward", {"dist": 40.0}, 0.0),
        ("left", {"dist": 40.0}, 90.0),
        ("right", {"dist": 40.0}, -90.0),
        ("localize_object", {"label": "person", "x": -50.0, "y": 10.0}, 0.0),
        ("land", {"x": -50.0, "y": 10.0}, 0.0),
    ],
)
def test_a_path_across_a_no_fly_zone_is_refused_without_commanding_anything(
    seam, tool, args, yaw_deg
):
    s = seam(no_fly_zones=[_GARDEN])
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.drone.spawn(-10.0, 10.0, 5.0, yaw_deg, airborne=True)

    result = s.tools.execute(tool, args)

    assert result == ToolResult(outcome="failed", message=_GARDEN_CROSSING)
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


@pytest.mark.parametrize(
    ("person", "refusal"),
    [
        ((-30.0, 10.0), "target (-28.0, 10.0) is inside"),
        ((-55.0, 10.0), "path from (-10.0, 10.0) to (-53.0, 10.0) crosses"),
    ],
    ids=["object-inside", "object-behind"],
)
def test_navigating_to_an_object_inside_or_behind_a_no_fly_zone_is_refused(seam, person, refusal):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-10.0, 10.0, 5.0, 180.0, airborne=True)
    s.scene(_person(*person))

    result = s.tools.execute("navigate_to_object", {"label": "person"})

    assert result == ToolResult(
        outcome="failed",
        message=(
            f"Safety violation — No-fly zone violated: {refusal} "
            "'private garden' (x -40 to -20 m, y 0 to 20 m)"
        ),
    )
    assert s.drone.setpoints == []


def test_a_detour_around_a_no_fly_zone_is_flown(seam):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-10.0, 10.0, 5.0, 180.0, airborne=True)

    results = [
        s.tools.execute("waypoint", {"x": -10.0, "y": 25.0}),
        s.tools.execute("waypoint", {"x": -50.0, "y": 25.0}),
        s.tools.execute("waypoint", {"x": -50.0, "y": 10.0}),
    ]

    assert all(r.outcome == "succeeded" for r in results), [r.message for r in results]
    _assert_pose(s.measured()[:2], (-50.0, 10.0))


def test_a_takeoff_inside_a_no_fly_zone_is_flown(seam):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-30.0, 10.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})

    assert result.outcome == "succeeded", result.message
    _assert_pose(s.measured()[:3], (-30.0, 10.0, 5.0))


@pytest.mark.parametrize(
    ("tool", "args", "yaw_deg", "end"),
    [
        ("waypoint", {"x": -10.0, "y": 10.0}, 0.0, (-10.0, 10.0)),
        ("forward", {"dist": 20.0}, 0.0, (-10.0, 10.0)),
        ("backward", {"dist": 20.0}, 180.0, (-10.0, 10.0)),
        ("left", {"dist": 15.0}, 0.0, (-30.0, 25.0)),
        ("right", {"dist": 15.0}, 0.0, (-30.0, -5.0)),
        ("land", {"x": -10.0, "y": 10.0}, 0.0, (-10.0, 10.0)),
    ],
)
def test_any_move_from_inside_a_no_fly_zone_to_a_point_outside_is_flown(
    seam, tool, args, yaw_deg, end
):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-30.0, 10.0, 5.0, yaw_deg, airborne=True)

    result = s.tools.execute(tool, args)

    assert result.outcome == "succeeded", result.message
    _assert_pose(s.measured()[:2], end)


@pytest.mark.parametrize(
    ("tool", "args", "target"),
    [
        ("up", {"dist": 2.0}, "(-30.0, 10.0)"),
        ("down", {"dist": 2.0}, "(-30.0, 10.0)"),
        ("land", {"x": -30.0, "y": 10.0}, "(-30.0, 10.0)"),
        ("land", {"x": -25.0, "y": 10.0}, "(-25.0, 10.0)"),
        ("forward", {"dist": 5.0}, "(-25.0, 10.0)"),
        ("waypoint", {"x": -25.0, "y": 15.0}, "(-25.0, 15.0)"),
    ],
)
def test_a_move_that_stays_inside_a_no_fly_zone_is_refused_without_commanding_anything(
    seam, tool, args, target
):
    s = seam(no_fly_zones=[_GARDEN])
    s.drone.spawn(-30.0, 10.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="failed",
        message=(
            f"Safety violation — No-fly zone violated: target {target} is inside "
            "'private garden' (x -40 to -20 m, y 0 to 20 m)"
        ),
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


@pytest.mark.parametrize(
    ("tool", "args", "message"),
    [
        ("fly", {}, "Unknown tool 'fly'"),
        ("waypoint", {"x": 1.0}, "Bad arguments for 'waypoint'"),
        (
            "takeoff",
            {"height": 5.0},
            "Bad arguments for 'takeoff': got an unexpected keyword argument 'height'",
        ),
        ("localize_object", {"label": 7}, "'localize_object' raised AttributeError"),
    ],
)
def test_dispatch_errors_are_failed_results(seam, tool, args, message):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute(tool, args)

    assert result.outcome == "failed"
    assert result.message.startswith(message)


_BAD_NUMBERS = {
    "forward-zero-dist": ("forward", {"dist": 0.0}, "'dist' must be above 0, got 0.0"),
    "backward-negative-dist": ("backward", {"dist": -1.0}, "'dist' must be above 0, got -1.0"),
    "left-negative-dist": ("left", {"dist": -1}, "'dist' must be above 0, got -1"),
    "right-negative-dist": ("right", {"dist": -0.5}, "'dist' must be above 0, got -0.5"),
    "up-negative-dist": ("up", {"dist": -2.0}, "'dist' must be above 0, got -2.0"),
    "down-zero-dist": ("down", {"dist": 0}, "'dist' must be above 0, got 0"),
    "waypoint-zero-tolerance": (
        "waypoint",
        {"x": 1.0, "y": 1.0, "tolerance": 0.0},
        "'tolerance' must be above 0, got 0.0",
    ),
    "navigate-negative-tolerance": (
        "navigate_to_object",
        {"label": "car", "tolerance": -0.5},
        "'tolerance' must be above 0, got -0.5",
    ),
    "navigate-zero-stop-distance": (
        "navigate_to_object",
        {"label": "car", "stop_distance": 0.0},
        "'stop_distance' must be above 0, got 0.0",
    ),
    "navigate-negative-stop-distance": (
        "navigate_to_object",
        {"label": "car", "stop_distance": -2.0},
        "'stop_distance' must be above 0, got -2.0",
    ),
    "forward-nan-dist": ("forward", {"dist": math.nan}, "'dist' must be a finite number, got nan"),
    "up-inf-dist": ("up", {"dist": math.inf}, "'dist' must be a finite number, got inf"),
    "forward-nan-speed": (
        "forward",
        {"dist": 1.0, "speed": math.nan},
        "'speed' must be a finite number, got nan",
    ),
    "waypoint-nan-x": (
        "waypoint",
        {"x": math.nan, "y": 1.0},
        "'x' must be a finite number, got nan",
    ),
    "waypoint-inf-yaw": (
        "waypoint",
        {"x": 1.0, "y": 1.0, "yaw": math.inf},
        "'yaw' must be a finite number, got inf",
    ),
    "navigate-negative-inf-z": (
        "navigate_to_object",
        {"label": "car", "z": -math.inf},
        "'z' must be a finite number, got -inf",
    ),
    "rotate-nan-degrees": (
        "rotate",
        {"degrees": math.nan},
        "'degrees' must be a finite number, got nan",
    ),
    "takeoff-inf-altitude": (
        "takeoff",
        {"altitude": math.inf},
        "'altitude' must be a finite number, got inf",
    ),
    "land-nan-y": ("land", {"x": 1.0, "y": math.nan}, "'y' must be a finite number, got nan"),
    "forward-int-beyond-float-dist": (
        "forward",
        {"dist": 10**400},
        f"'dist' must be a finite number, got {10**400}",
    ),
    "backward-negative-int-beyond-float-dist": (
        "backward",
        {"dist": -(10**400)},
        f"'dist' must be a finite number, got {-(10**400)}",
    ),
}


@pytest.mark.parametrize(("tool", "args", "reason"), _BAD_NUMBERS.values(), ids=_BAD_NUMBERS.keys())
def test_bad_numeric_arguments_fail_naming_the_tool_and_argument_without_commanding_anything(
    seam, tool, args, reason
):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute(tool, args)

    assert result == ToolResult(outcome="failed", message=f"Bad arguments for '{tool}': {reason}")
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_every_bad_numeric_argument_of_a_call_is_named(seam):
    s = seam()

    error = s.tools.check_call(
        "navigate_to_object", {"label": "car", "stop_distance": -1.0, "z": math.nan}
    )

    assert error == (
        "Bad arguments for 'navigate_to_object': 'stop_distance' must be above 0, got -1.0; "
        "'z' must be a finite number, got nan"
    )


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("forward", {"dist": 0.01, "speed": 1}),
        ("down", {"dist": 1}),
        ("waypoint", {"x": -3.0, "y": 0, "z": 2.0, "yaw": -90.0, "tolerance": 0.01}),
        ("navigate_to_object", {"label": "car", "stop_distance": 0.1, "tolerance": 1, "z": None}),
        ("rotate", {"degrees": -45.0}),
        ("land", {"x": -1.0, "y": 0.0}),
    ],
)
def test_valid_numeric_arguments_pass_the_check(seam, tool, args):
    assert seam().tools.check_call(tool, args) is None


def test_a_scan_that_finds_nothing_fails_and_holds_at_the_measured_position_and_heading(seam):
    s = seam()
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.tools.LOCALIZE_STEPS = 4
    s.drone.spawn(1.0, 2.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("localize_object", {"label": "car"})
    published = s.drone.setpoint_count()

    assert result.outcome == "failed"
    assert result.message == "'car' not found after full 360° scan"
    _assert_pose(s.drone.next_setpoint(after=published), s.measured())


def test_a_scan_that_finds_an_object_without_depth_holds_the_scan_heading_and_succeeds(seam):
    s = seam()
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.tools.LOCALIZE_STEPS = 4
    s.drone.spawn(1.0, 2.0, 5.0, 0.0, airborne=True)
    s.scene(_person(0.0, 0.0, depth_valid=False))

    result = s.tools.execute("localize_object", {"label": "person"})
    published = s.drone.setpoint_count()

    assert result == ToolResult(outcome="succeeded", message="Found 'person' (position uncertain)")
    # The first scan step faces 90 deg; turning toward the Origin would face -116.6 deg.
    _assert_pose(s.drone.next_setpoint(after=published), (1.0, 2.0, 5.0, 90.0))


def test_a_scan_prefers_an_object_with_a_position_over_one_without(seam):
    s = seam()
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.tools.LOCALIZE_STEPS = 4
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(0.0, 0.0, depth_valid=False), _person(0.0, -10.0))

    result = s.tools.execute("localize_object", {"label": "person"})
    published = s.drone.setpoint_count()

    assert result == ToolResult(outcome="succeeded", message="Found 'person' at yaw=-90.0°")
    _assert_pose(s.drone.next_setpoint(after=published), (0.0, 0.0, 5.0, -90.0))


def test_a_scan_at_a_given_position_fails_on_arrival_timeout_without_scanning(seam):
    s = seam(reach=4.0)
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.tools.LOCALIZE_STEPS = 4
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(10.0, 10.0))

    result = s.tools.execute("localize_object", {"label": "person", "x": 10.0, "y": 0.0})
    published = s.drone.setpoint_count()

    assert result == ToolResult(
        outcome="failed",
        message=(
            "Moved to scan position (10.0,0.0,5.0)m (arrival timeout). "
            "Position: (4.0,0.0,5.0)m, yaw=0°, alt=5.0m"
        ),
    )
    assert {sp[3] for sp in s.drone.setpoints} == {0.0}
    _assert_pose(s.drone.next_setpoint(after=published), (4.0, 0.0, 5.0, 0.0))


def test_a_scan_at_a_given_position_that_breaches_the_minimum_clearance_aborts_without_scanning(
    seam,
):
    s = seam(ground=_roof_between_x_4_and_8)
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.tools.LOCALIZE_STEPS = 4
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(6.0, 10.0))

    result = s.tools.execute("localize_object", {"label": "person", "x": 6.0, "y": 0.0})

    assert result == ToolResult(
        outcome="aborted",
        message=(
            "Moved to scan position (6.0,0.0,5.0)m (minimum clearance breached: height above "
            "ground 0.2 m, below 0.5 m; climbed back at altitude 5.5 m, height above ground "
            "0.7 m). Position: (6.0,0.0,5.5)m, yaw=0°, alt=5.5m"
        ),
    )
    assert {sp[3] for sp in s.drone.setpoints} == {0.0}


def test_a_scan_at_a_given_position_starts_once_the_drone_has_arrived(seam):
    # Paced at 10 m/s, the 10 m move needs ten setpoints to reach the scan position.
    s = seam(max_speed=10.0)
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.tools.LOCALIZE_STEPS = 4
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(10.0, 10.0))

    result = s.tools.execute("localize_object", {"label": "person", "x": 10.0, "y": 0.0})
    s.drone.next_setpoint(after=s.drone.setpoint_count())

    assert result == ToolResult(outcome="succeeded", message="Found 'person' at yaw=90.0°")
    first_turn = next(sp for sp in s.drone.setpoints if sp[3] != 0.0)
    _assert_pose(first_turn, (10.0, 0.0, 5.0, 90.0))


# ── Altitude clamp ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tool", "args", "airborne", "requested"),
    [
        ("up", {"dist": 60.0}, True, 65.0),
        ("waypoint", {"x": 1.0, "y": 0.0, "z": 60.0}, True, 60.0),
        ("navigate_to_object", {"label": "person", "z": 60.0}, True, 60.0),
        ("takeoff", {"altitude": 60.0}, False, 60.0),
    ],
)
def test_a_clamped_altitude_succeeds_and_names_the_clamp(seam, tool, args, airborne, requested):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0 if airborne else 0.0, 0.0, airborne=airborne)
    s.scene(
        LocalizedObject(
            id=0,
            label="person",
            bbox=[10, 10, 50, 50],
            confidence=0.9,
            depth_meters=12.0,
            position_x=12.0,
            position_y=0.0,
            position_z=0.0,
            depth_valid=True,
        )
    )

    result = s.tools.execute(tool, args)

    assert result.outcome == "succeeded"
    assert (
        f"Altitude clamped to 50.0 m (requested {requested:.1f} m) "
        "by the ceiling of 50 m above the Origin"
    ) in result.message
    assert s.measured()[2] == pytest.approx(50.0)


def test_a_scan_at_a_clamped_altitude_names_the_clamp(seam):
    s = seam()
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(
        LocalizedObject(
            id=0,
            label="car",
            bbox=[10, 10, 50, 50],
            confidence=0.9,
            depth_meters=12.0,
            position_x=0.0,
            position_y=12.0,
            position_z=0.0,
            depth_valid=True,
        )
    )

    result = s.tools.execute("localize_object", {"label": "car", "z": 60.0})

    assert result.outcome == "succeeded"
    assert result.message == (
        "Found 'car' at yaw=90.0°. "
        "Altitude clamped to 50.0 m (requested 60.0 m) by the ceiling of 50 m above the Origin"
    )


def test_an_unclamped_move_does_not_mention_a_clamp(seam):
    s = seam()
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("up", {"dist": 10.0})

    assert result.outcome == "succeeded"
    assert "clamped" not in result.message


# ── Minimum clearance and ceiling from the ground ─────────────────────────────


def test_a_descent_over_a_roof_is_raised_to_the_minimum_clearance(seam):
    s = seam(ground=lambda x, y: 4.0)
    s.drone.spawn(0.0, 0.0, 6.0, 0.0, airborne=True)

    result = s.tools.execute("down", {"dist": 3.0})

    assert result == ToolResult(
        outcome="succeeded",
        message=(
            "Moved down 3.0m. Altitude clamped to 4.7 m (requested 3.0 m) by the minimum "
            "clearance of 0.5 m above the ground plus a 0.2 m margin. "
            "Position: (0.0,0.0,4.7)m, yaw=0°, alt=4.7m"
        ),
    )


def test_a_takeoff_from_a_roof_is_raised_to_the_minimum_clearance(seam):
    s = seam(ground=lambda x, y: 4.0)
    s.drone.spawn(0.0, 0.0, 4.0, 0.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 3.0})
    published = s.drone.setpoint_count()

    assert result.outcome == "succeeded"
    assert (
        "Altitude clamped to 4.7 m (requested 3.0 m) by the minimum clearance of 0.5 m "
        "above the ground plus a 0.2 m margin"
    ) in result.message
    _assert_pose(s.drone.next_setpoint(after=published), (0.0, 0.0, 4.7, 0.0))


def test_a_climb_over_a_quarry_is_capped_by_the_ceiling_above_the_ground(seam):
    s = seam(ground=lambda x, y: -10.0)
    s.drone.spawn(0.0, 0.0, 2.0, 0.0, airborne=True)

    result = s.tools.execute("up", {"dist": 43.0})

    assert result.outcome == "succeeded"
    assert (
        "Altitude clamped to 40.0 m (requested 45.0 m) by the ceiling of 50 m above the ground"
    ) in result.message
    assert s.measured()[2] == pytest.approx(40.0)


def _roof_between_x_4_and_8(x: float, y: float) -> float:
    return 4.8 if 4.0 <= x <= 8.0 else 0.0


@pytest.mark.parametrize(
    ("tool", "args", "label"),
    [
        ("waypoint", {"x": 6.0, "y": 0.0}, "Moved to waypoint (6.0,0.0,5.0)m"),
        ("forward", {"dist": 6.0}, "Moved forward 6.0m"),
        ("navigate_to_object", {"label": "person"}, "Approached 'person' to 2.0m"),
    ],
)
def test_a_move_that_drops_below_the_minimum_clearance_climbs_back_and_is_aborted(
    seam, tool, args, label
):
    # Planned over flat ground at altitude 5 m, the move ends 0.2 m above a 4.8 m roof.
    s = seam(ground=_roof_between_x_4_and_8)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(8.0, 0.0))

    result = s.tools.execute(tool, args)
    published = s.drone.setpoint_count()

    assert result == ToolResult(
        outcome="aborted",
        message=(
            f"{label} (minimum clearance breached: height above ground 0.2 m, below 0.5 m; "
            "climbed back at altitude 5.5 m, height above ground 0.7 m). "
            "Position: (6.0,0.0,5.5)m, yaw=0°, alt=5.5m"
        ),
    )
    _assert_pose(s.drone.next_setpoint(after=published), (6.0, 0.0, 5.5, 0.0))


def test_the_climb_after_a_breach_is_not_done_while_the_drone_still_moves(seam):
    s = seam(ground=_roof_between_x_4_and_8, speed=1.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("waypoint", {"x": 6.0, "y": 0.0})

    assert result == ToolResult(
        outcome="aborted",
        message=(
            "Moved to waypoint (6.0,0.0,5.0)m (minimum clearance breached: height above ground "
            "0.2 m, below 0.5 m; climb to altitude 5.5 m timed out). "
            "Position: (6.0,0.0,5.5)m, yaw=0°, alt=5.5m"
        ),
    )


def test_a_landing_whose_move_to_the_spot_breaches_the_minimum_clearance_aborts_without_landing(
    seam,
):
    s = seam(ground=_roof_between_x_4_and_8)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {"x": 6.0, "y": 0.0})

    assert result == ToolResult(
        outcome="aborted",
        message=(
            "Navigating to landing position (minimum clearance breached: height above ground "
            "0.2 m, below 0.5 m; climbed back at altitude 5.5 m, height above ground 0.7 m). "
            "Position: (6.0,0.0,5.5)m, yaw=0°, alt=5.5m"
        ),
    )
    assert "AUTO.LAND" not in s.drone.modes


@pytest.mark.parametrize(
    ("tool", "args"),
    [("forward", {"dist": 2.0}), ("waypoint", {"x": 1.0, "y": 0.0, "z": 4.3})],
)
def test_a_move_that_starts_below_the_minimum_clearance_is_not_a_breach(seam, tool, args):
    # 0.3 m above a 4 m roof, the drone can't climb (reach 0.1 m): it never clears the minimum.
    s = seam(ground=lambda x, y: 4.0, reach=0.1)
    s.drone.spawn(0.0, 0.0, 4.3, 0.0, airborne=True)

    result = s.tools.execute(tool, args)

    assert result.outcome == "failed"
    assert "(arrival timeout)" in result.message
    assert "breached" not in result.message


def test_a_move_that_starts_below_the_minimum_clearance_climbs_to_the_margin_and_succeeds(seam):
    s = seam(ground=lambda x, y: 4.0)
    s.drone.spawn(0.0, 0.0, 4.3, 0.0, airborne=True)

    result = s.tools.execute("forward", {"dist": 2.0})

    assert result == ToolResult(
        outcome="succeeded",
        message=(
            "Moved forward 2.0m. Altitude clamped to 4.7 m (requested 4.3 m) by the minimum "
            "clearance of 0.5 m above the ground plus a 0.2 m margin. "
            "Position: (2.0,0.0,4.7)m, yaw=0°, alt=4.7m"
        ),
    )


def test_a_landing_is_not_stopped_by_the_minimum_clearance_on_its_way_down(seam):
    s = seam(touchdown_delay=0.5)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("land", {})

    assert result == ToolResult(outcome="succeeded", message="Landed at (0.0,0.0), altitude=0.00m")
    assert s.drone.modes == ["AUTO.LAND"]


@pytest.mark.parametrize(
    ("tool", "args", "refusal"),
    [
        ("down", {}, "descending from 5.0 m to 4.5 m is refused"),
        ("down", {"dist": 0.1}, "descending from 5.0 m to 4.9 m is refused"),
        ("waypoint", {"x": 1.0, "y": 0.0, "z": 3.0}, "descending from 5.0 m to 3.0 m is refused"),
        (
            "navigate_to_object",
            {"label": "person", "z": 3.0},
            "descending from 5.0 m to 3.0 m is refused",
        ),
    ],
)
def test_a_descent_with_unknown_height_above_ground_fails_at_once_without_commanding_anything(
    seam, tool, args, refusal
):
    s = seam(rangefinder=False)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(12.0, 0.0))

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="failed",
        message=f"Safety violation — Height above ground unknown: {refusal}",
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_a_descent_after_the_rangefinder_went_silent_for_over_1_s_is_refused(seam):
    s = seam(real_time_factor=10.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.drone.stop_rangefinder()
    time.sleep(0.15)  # 1.5 s of the drone's clock
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)  # status and odometry still arrive

    result = s.tools.execute("down", {"dist": 1.0})

    assert result == ToolResult(
        outcome="failed",
        message="Safety violation — Height above ground unknown: "
        "descending from 5.0 m to 4.0 m is refused",
    )
    assert s.drone.setpoints == []


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({}, "Landed at (0.0,0.0), altitude=0.00m"),
        ({"x": 5.0, "y": 0.0}, "Landed at (5.0,0.0), altitude=0.00m"),
    ],
)
def test_a_landing_with_unknown_height_above_ground_lands_through_auto_land(
    seam, monkeypatch, args, message
):
    # The budget falls back to the 2.5 m Altitude: touchdown after 1 s is within it.
    s = seam(rangefinder=False, touchdown_delay=1.0)
    _make_touchdown_budget_the_drop(monkeypatch)
    s.drone.spawn(0.0, 0.0, 2.5, 0.0, airborne=True)

    result = s.tools.execute("land", args)

    assert result == ToolResult(outcome="succeeded", message=message)
    assert s.drone.modes[-1] == "AUTO.LAND"
    assert s.observation.get_robot_state().height_above_ground is None


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("forward", {"dist": 2.0}),
        ("up", {"dist": 2.0}),
        ("waypoint", {"x": 1.0, "y": 0.0, "z": 5.0}),
    ],
)
def test_level_and_climbing_moves_with_unknown_height_above_ground_proceed(seam, tool, args):
    s = seam(rangefinder=False)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute(tool, args)

    assert result.outcome == "succeeded", result.message


# ── Speed limit ───────────────────────────────────────────────────────────────


def _gaps(start, setpoints) -> list[float]:
    """Distances between consecutive setpoint positions, starting from the start position."""
    points = [start] + [setpoint[:3] for setpoint in setpoints]
    return [math.dist(a, b) for a, b in itertools.pairwise(points)]


def _settled_setpoints(s: _ToolSeam) -> list[tuple[float, float, float, float]]:
    """Wait until the commanded position stops changing, then return every setpoint so far."""
    deadline = time.time() + _TIMEOUT
    while True:
        assert time.time() < deadline, "setpoint never settled"
        before = s.drone.setpoints[-1][:3]
        time.sleep(0.3)
        if s.drone.setpoints[-1][:3] == before:
            return list(s.drone.setpoints)


def test_with_a_speed_limit_a_move_paces_its_setpoint_along_the_straight_line_from_the_drone(
    seam,
):
    s = seam(max_speed=10.0)
    s.drone.spawn(1.0, 2.0, 5.0, 0.0, airborne=True)
    start, target = (1.0, 2.0, 5.0), (7.0, 10.0, 9.0)

    result = s.tools.execute("waypoint", {"x": 7.0, "y": 10.0, "z": 9.0, "yaw": 90.0})
    setpoints = list(s.drone.setpoints)

    assert result.outcome == "succeeded", result.message
    # 10 m/s at the 10 Hz stream rate: at most 1 m per setpoint, over the 10.8 m move.
    assert max(_gaps(start, setpoints)) <= 1.0 + 1e-9
    assert len({setpoint[:3] for setpoint in setpoints}) == 11
    direction = [(t - a) / math.dist(start, target) for a, t in zip(start, target, strict=True)]
    progress = []
    for x, y, z, yaw in setpoints:
        offset = [p - a for p, a in zip((x, y, z), start, strict=True)]
        along = sum(o * d for o, d in zip(offset, direction, strict=True))
        assert math.dist(offset, [along * d for d in direction]) == pytest.approx(0.0, abs=1e-9)
        assert yaw == pytest.approx(90.0)
        progress.append(along)
    assert progress == sorted(progress)
    _assert_pose(setpoints[-1], (*target, 90.0))


def test_without_a_speed_limit_a_move_commands_its_target_at_once(seam):
    s = seam()
    s.drone.spawn(1.0, 2.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("waypoint", {"x": 7.0, "y": 10.0, "z": 9.0, "yaw": 90.0})

    assert result.outcome == "succeeded", result.message
    _assert_pose(s.drone.setpoints[0], (7.0, 10.0, 9.0, 90.0))


@pytest.mark.parametrize(
    ("drone", "spawn", "tool", "args", "outcome", "end"),
    [
        ({}, (0.0, 0.0, 0.0, False), "takeoff", {"altitude": 5.0}, "succeeded", (0.0, 0.0, 5.0)),
        ({}, (0.0, 0.0, 5.0, True), "land", {"x": 10.0, "y": 0.0}, "succeeded", (10.0, 0.0, 5.0)),
        (
            {},
            (0.0, 0.0, 5.0, True),
            "localize_object",
            {"label": "person", "x": 10.0, "y": 0.0},
            "succeeded",
            (10.0, 0.0, 5.0),
        ),
        (
            {"reach": 4.0},
            (0.0, 0.0, 5.0, True),
            "waypoint",
            {"x": 10.0, "y": 0.0},
            "failed",
            (4.0, 0.0, 5.0),
        ),
        (
            {"ground": _roof_between_x_4_and_8},
            (0.0, 0.0, 5.0, True),
            "waypoint",
            {"x": 6.0, "y": 0.0},
            "aborted",
            (None, 0.0, 5.5),
        ),
    ],
    ids=[
        "takeoff-climb",
        "land-reposition",
        "localize-reposition",
        "hold-after-timeout",
        "climb-after-breach",
    ],
)
def test_with_a_speed_limit_every_streamed_setpoint_is_paced(
    seam, monkeypatch, drone, spawn, tool, args, outcome, end
):
    s = seam(max_speed=10.0, **drone)
    from peace.platforms import uav_tools

    # A 1 s slack keeps the unreachable move's timeout short and the others' well above 0.5 s.
    monkeypatch.setattr(uav_tools, "_PACED_SLACK_S", 1.0)
    s.tools.SCAN_SETTLE_TIME = 0.0
    s.tools.LOCALIZE_STEPS = 4
    x, y, z, airborne = spawn
    s.drone.spawn(x, y, z, 0.0, airborne=airborne)
    s.scene(_person(10.0, 12.0))

    result = s.tools.execute(tool, args)
    setpoints = _settled_setpoints(s)

    assert result.outcome == outcome, result.message
    assert max(_gaps((x, y, z), setpoints)) <= 1.0 + 1e-9
    for actual, expected in zip(setpoints[-1][:3], end, strict=True):
        if expected is not None:
            assert actual == pytest.approx(expected)


def test_with_a_speed_limit_a_takeoff_holds_the_start_position_until_offboard_and_armed(seam):
    s = seam(max_speed=10.0)
    s.drone.spawn(2.0, 3.0, 0.0, 45.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})

    assert result.outcome == "succeeded", result.message
    assert s.drone.modes[0] == "OFFBOARD"
    # The 0.3 s pre-stream alone publishes about three setpoints at 10 Hz.
    assert s.drone.armed_at >= 3
    for setpoint in s.drone.setpoints[: s.drone.armed_at]:
        _assert_pose(setpoint, (2.0, 3.0, 0.0, 45.0))


def test_with_a_speed_limit_a_takeoff_paces_from_the_position_measured_at_arming(seam):
    s = seam(max_speed=10.0, arm_shift=(3.0, 0.0, 0.0))
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})
    climb = _settled_setpoints(s)[s.drone.armed_at :]

    assert result.outcome == "succeeded", result.message
    # 1 m per setpoint (10 m/s at 10 Hz) from (3, 0, 0), where arming left the drone.
    assert max(_gaps((3.0, 0.0, 0.0), climb)) <= 1.0 + 1e-9
    _assert_pose(climb[-1], (0.0, 0.0, 5.0, 0.0))


def test_with_a_speed_limit_a_takeoff_keeps_its_setpoint_near_the_ground_until_liftoff(seam):
    s = seam(max_speed=10.0, spoolup=1.0, ground=lambda x, y: 1.0)
    s.drone.spawn(2.0, 3.0, 1.0, 45.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 6.0})
    setpoints = _settled_setpoints(s)
    times = list(s.drone.setpoint_times)

    assert result.outcome == "succeeded", result.message
    armed = times[s.drone.armed_at]
    grounded = [p for p, t in zip(setpoints, times, strict=True) if t < armed + 1.0]
    # About ten setpoints while the drone spools up; a climb paced at 10 m/s would be 5 m up.
    assert len(grounded) - s.drone.armed_at >= 8
    assert max(z for _, _, z, _ in grounded) <= 1.0 + 1.0 + 1e-9
    _assert_pose(setpoints[-1], (2.0, 3.0, 6.0, 45.0))


def test_at_a_realistic_speed_limit_a_takeoff_setpoint_never_steps_more_than_one_tick(seam):
    s = seam(max_speed=2.0, top_speed=1.0, spoolup=0.5, real_time_factor=4.0)
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 2.0})
    climb = _settled_setpoints(s)[s.drone.armed_at :]

    assert result.outcome == "succeeded", result.message
    # 2 m/s at 10 Hz: 0.2 m per setpoint, also where liftoff hands over to the climb.
    assert max(_gaps((0.0, 0.0, 0.0), climb)) <= 0.2 + 1e-9
    _assert_pose(climb[-1], (0.0, 0.0, 2.0, 0.0))


def test_without_a_speed_limit_a_takeoff_commands_its_altitude_at_arming(seam):
    s = seam()
    s.drone.spawn(2.0, 3.0, 0.0, 45.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})

    assert result.outcome == "succeeded", result.message
    _assert_pose(s.drone.setpoints[s.drone.armed_at], (2.0, 3.0, 5.0, 45.0))


def test_a_takeoff_that_never_lifts_off_fails_at_the_liftoff_deadline_and_holds(seam, monkeypatch):
    s = seam(max_speed=10.0, spoolup=math.inf, real_time_factor=4.0)
    from peace.platforms import uav_tools

    monkeypatch.setattr(uav_tools, "_LIFTOFF_TIMEOUT_S", 1.0)
    s.drone.spawn(2.0, 3.0, 0.0, 45.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 5.0})
    published = s.drone.setpoint_count()
    stopped = s.drone.clock.seconds()

    assert result == ToolResult(
        outcome="failed",
        message="Takeoff timeout — no liftoff, current altitude=0.0m (target=5.0m)",
    )
    assert 1.0 <= stopped - s.drone.armed_time < 2.0
    _assert_pose(s.drone.next_setpoint(after=published), (2.0, 3.0, 0.0, 45.0))


def test_a_slow_takeoff_that_px4_reports_airborne_counts_as_lifted_off(seam, monkeypatch):
    s = seam(max_speed=10.0, top_speed=0.1, real_time_factor=4.0)
    from peace.platforms import uav_tools

    # At 0.1 m/s the drone is still below the 0.2 m liftoff climb at this deadline.
    monkeypatch.setattr(uav_tools, "_LIFTOFF_TIMEOUT_S", 1.0)
    s.drone.spawn(0.0, 0.0, 0.0, 0.0, airborne=False)

    result = s.tools.execute("takeoff", {"altitude": 1.0})

    assert result.outcome == "succeeded", result.message


def test_a_paced_move_longer_than_the_command_timeout_still_arrives(seam):
    s = seam(max_speed=5.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    started = time.time()

    result = s.tools.execute("waypoint", {"x": 10.0, "y": 0.0})

    assert result.outcome == "succeeded", result.message
    # 10 m at 5 m/s takes 2 s, four times the command timeout.
    assert time.time() - started > 1.5
    assert math.dist(s.measured()[:3], (10.0, 0.0, 5.0)) <= 0.5


def test_a_paced_move_waits_its_distance_over_its_speed_plus_the_slack(seam, monkeypatch):
    s = seam(max_speed=10.0, reach=4.0)
    from peace.platforms import uav_tools

    monkeypatch.setattr(uav_tools, "_PACED_SLACK_S", 1.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    started = time.time()

    result = s.tools.execute("waypoint", {"x": 10.0, "y": 0.0})
    elapsed = time.time() - started

    assert result.outcome == "failed"
    assert "(arrival timeout)" in result.message
    # 10 m at 10 m/s plus 1 s slack: a 2 s wait after the 0.3 s OFFBOARD pre-stream.
    assert 2.0 <= elapsed < 3.0


def test_an_unpaced_move_keeps_the_fixed_command_timeout(seam):
    s = seam(reach=4.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    started = time.time()

    result = s.tools.execute("waypoint", {"x": 10.0, "y": 0.0})

    assert result.outcome == "failed"
    assert time.time() - started < _COMMAND_TIMEOUT + 1.0


@pytest.mark.parametrize(
    ("tool", "args"), [("waypoint", {"x": 5.0, "y": 0.0}), ("forward", {"dist": 5.0})]
)
def test_at_0_4x_real_time_a_paced_move_commands_at_most_the_speed_limit_in_sim_time(
    seam, tool, args
):
    s = seam(max_speed=10.0, real_time_factor=0.4)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute(tool, args)
    setpoints, times = list(s.drone.setpoints), list(s.drone.setpoint_times)

    assert result.outcome == "succeeded", result.message
    arrived = next(i for i, p in enumerate(setpoints) if p[:3] == pytest.approx((5.0, 0.0, 5.0)))
    # From the first setpoint (1 m out) to the target: 4 m over at least 0.4 s of sim time.
    commanded = math.dist(setpoints[0][:3], setpoints[arrived][:3]) / (times[arrived] - times[0])
    assert commanded <= 10.0 * 1.05


def test_at_0_4x_real_time_a_climb_that_fits_its_budget_in_sim_time_succeeds(seam, monkeypatch):
    s = seam(max_speed=10.0, real_time_factor=0.4, top_speed=5.0)
    from peace.platforms import uav_tools

    monkeypatch.setattr(uav_tools, "_PACED_SLACK_S", 1.0)
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    started = time.monotonic()

    result = s.tools.execute("up", {"dist": 4.0})

    assert result.outcome == "succeeded", result.message
    # 4 m at the drone's 5 m/s is 0.8 s of sim time, inside the 4 m / 10 m/s + 1 s = 1.4 s
    # budget, but about 1.9 s of wall time at 0.4x after the 0.3 s pre-stream (0.75 s of wall).
    assert time.monotonic() - started > 1.4 + 0.75


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("forward", {}),
        ("backward", {}),
        ("left", {}),
        ("right", {}),
        ("up", {}),
        ("down", {}),
        ("waypoint", {"x": 5.0, "y": 0.0}),
        ("navigate_to_object", {"label": "person"}),
        ("takeoff", {}),
        ("land", {"x": 5.0, "y": 0.0}),
        ("localize_object", {"label": "person", "x": 5.0, "y": 0.0}),
    ],
)
def test_a_dry_run_with_a_speed_limit_succeeds_without_commanding_anything(seam, tool, args):
    s = seam(max_speed=2.0)
    s.settings.action_enable_control = False
    s.drone.spawn(0.0, 0.0, 5.0, 0.0, airborne=True)
    s.scene(_person(12.0, 0.0))

    result = s.tools.execute(tool, args)

    assert result == ToolResult(
        outcome="succeeded", message="Control disabled (ACTION_ENABLE_CONTROL=False)"
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


def test_with_a_speed_limit_a_path_across_a_no_fly_zone_is_still_refused(seam):
    s = seam(no_fly_zones=[_GARDEN], max_speed=2.0)
    s.drone.spawn(-10.0, 10.0, 5.0, 0.0, airborne=True)

    result = s.tools.execute("waypoint", {"x": -50.0, "y": 10.0})

    assert result == ToolResult(outcome="failed", message=_GARDEN_CROSSING)
    assert s.drone.setpoints == []
    assert s.drone.modes == []


# ── Planner-chosen move speed ─────────────────────────────────────────────────

# Each move starts at (0, 0, 10) facing east and ends 3 m away (the person is 5 m east and
# navigate_to_object stops 2 m short of it).
_SPEED_MOVES = [
    ("forward", {"dist": 3.0}, (3.0, 0.0, 10.0)),
    ("backward", {"dist": 3.0}, (-3.0, 0.0, 10.0)),
    ("left", {"dist": 3.0}, (0.0, 3.0, 10.0)),
    ("right", {"dist": 3.0}, (0.0, -3.0, 10.0)),
    ("up", {"dist": 3.0}, (0.0, 0.0, 13.0)),
    ("down", {"dist": 3.0}, (0.0, 0.0, 7.0)),
    ("waypoint", {"x": 3.0, "y": 0.0}, (3.0, 0.0, 10.0)),
    ("navigate_to_object", {"label": "person"}, (3.0, 0.0, 10.0)),
]
_SPEED_MOVE_IDS = [tool for tool, _, _ in _SPEED_MOVES]


def _speed_seam(seam, max_speed: float | None) -> _ToolSeam:
    s = seam(max_speed=max_speed)
    s.drone.spawn(0.0, 0.0, 10.0, 0.0, airborne=True)
    s.scene(_person(5.0, 0.0))
    return s


@pytest.mark.parametrize("max_speed", [None, 10.0], ids=["no-speed-limit", "speed-limit"])
@pytest.mark.parametrize(("tool", "args", "end"), _SPEED_MOVES, ids=_SPEED_MOVE_IDS)
def test_a_move_with_a_speed_is_paced_at_that_speed(seam, tool, args, end, max_speed):
    s = _speed_seam(seam, max_speed)

    result = s.tools.execute(tool, {**args, "speed": 5.0})
    setpoints = _settled_setpoints(s)

    assert result.outcome == "succeeded", result.message
    assert "Speed clamped" not in result.message
    # 5 m/s at the 10 Hz stream rate: 0.5 m per setpoint.
    gaps = _gaps((0.0, 0.0, 10.0), setpoints)
    assert max(gaps) == pytest.approx(0.5)
    assert all(gap <= 0.5 + 1e-9 for gap in gaps)
    _assert_pose(setpoints[-1], (*end, 0.0))


@pytest.mark.parametrize(("tool", "args", "end"), _SPEED_MOVES, ids=_SPEED_MOVE_IDS)
def test_a_speed_above_the_limit_flies_at_the_limit_and_names_the_clamp(seam, tool, args, end):
    s = _speed_seam(seam, max_speed=10.0)

    result = s.tools.execute(tool, {**args, "speed": 50.0})
    setpoints = _settled_setpoints(s)

    assert result.outcome == "succeeded", result.message
    assert "Speed clamped to 10.0 m/s (requested 50.0 m/s) by the speed limit" in result.message
    # 10 m/s at the 10 Hz stream rate: 1 m per setpoint.
    gaps = _gaps((0.0, 0.0, 10.0), setpoints)
    assert max(gaps) == pytest.approx(1.0)
    assert all(gap <= 1.0 + 1e-9 for gap in gaps)
    _assert_pose(setpoints[-1], (*end, 0.0))


def test_the_speed_clamp_note_follows_the_altitude_clamp_note(seam):
    s = seam(max_speed=10.0)
    s.drone.spawn(0.0, 0.0, 45.0, 0.0, airborne=True)

    result = s.tools.execute("waypoint", {"x": 1.0, "y": 0.0, "z": 60.0, "speed": 50.0})

    assert result.outcome == "succeeded", result.message
    assert result.message.startswith(
        "Moved to waypoint (1.0,0.0,60.0)m. "
        "Altitude clamped to 50.0 m (requested 60.0 m) by the ceiling of 50 m above the Origin. "
        "Speed clamped to 10.0 m/s (requested 50.0 m/s) by the speed limit. Position: "
    )


@pytest.mark.parametrize("speed", [math.nan, math.inf])
@pytest.mark.parametrize(("tool", "args", "end"), _SPEED_MOVES, ids=_SPEED_MOVE_IDS)
def test_a_non_finite_speed_fails_naming_it_without_commanding_anything(
    seam, tool, args, end, speed
):
    s = _speed_seam(seam, max_speed=10.0)

    result = s.tools.execute(tool, {**args, "speed": speed})

    assert result == ToolResult(
        outcome="failed",
        message=f"Bad arguments for '{tool}': 'speed' must be a finite number, got {speed}",
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


@pytest.mark.parametrize("speed", [0.0, -1.0])
@pytest.mark.parametrize("max_speed", [None, 10.0], ids=["no-speed-limit", "speed-limit"])
@pytest.mark.parametrize(("tool", "args", "end"), _SPEED_MOVES, ids=_SPEED_MOVE_IDS)
def test_a_speed_of_zero_or_less_fails_without_commanding_anything(
    seam, tool, args, end, max_speed, speed
):
    s = _speed_seam(seam, max_speed)

    result = s.tools.execute(tool, {**args, "speed": speed})

    assert result == ToolResult(
        outcome="failed",
        message=f"Safety violation — Speed must be above 0 m/s (requested {speed:g} m/s)",
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


@pytest.mark.parametrize(("tool", "args", "end"), _SPEED_MOVES, ids=_SPEED_MOVE_IDS)
def test_a_dry_run_with_a_speed_succeeds_without_commanding_anything(seam, tool, args, end):
    s = _speed_seam(seam, max_speed=2.0)
    s.settings.action_enable_control = False

    result = s.tools.execute(tool, {**args, "speed": 1.0})

    assert result == ToolResult(
        outcome="succeeded", message="Control disabled (ACTION_ENABLE_CONTROL=False)"
    )
    assert s.drone.setpoints == []
    assert s.drone.modes == []
    assert s.drone.arming_calls == []


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("takeoff", {}),
        ("land", {}),
        ("localize_object", {"label": "person"}),
        ("rotate", {"degrees": 90.0}),
    ],
)
def test_tools_without_a_speed_argument_reject_one_without_commanding_anything(seam, tool, args):
    s = _speed_seam(seam, max_speed=2.0)

    result = s.tools.execute(tool, {**args, "speed": 1.0})

    assert result.outcome == "failed"
    assert result.message.startswith(f"Bad arguments for '{tool}':")
    assert s.drone.setpoints == []
    assert s.drone.modes == []


# ── PX4 speed caps ────────────────────────────────────────────────────────────

_SPEED_CAPS = ("MPC_XY_VEL_MAX", "MPC_Z_VEL_MAX_UP", "MPC_Z_VEL_MAX_DN")


def test_with_a_speed_limit_px4s_speed_caps_are_lowered_to_it_at_startup(seam):
    s = seam(max_speed=2.0)

    s.tools.apply_speed_caps()

    assert [s.drone.params[name] for name in _SPEED_CAPS] == [2.0, 2.0, 1.5]
    writes = [call for call in s.drone.param_calls if call[0] == "set"]
    assert writes == [
        ("set", name, value) for name, value in zip(_SPEED_CAPS, [2.0, 2.0, 1.5], strict=True)
    ]
    # Read back: every cap is read after the last write.
    last_write = s.drone.param_calls.index(writes[-1])
    read_back = {call[1] for call in s.drone.param_calls[last_write:] if call[0] == "get"}
    assert read_back >= set(_SPEED_CAPS)


@pytest.mark.parametrize(
    ("override", "cap", "reads"),
    [
        ({"MPC_XY_VEL_ALL": 3.0}, "MPC_XY_VEL_MAX", 3),
        ({"MPC_Z_VEL_ALL": 4.0}, "MPC_Z_VEL_MAX_UP", 4),
    ],
)
def test_a_speed_cap_that_px4_overwrites_fails_startup_naming_the_parameter(
    seam, override, cap, reads
):
    s = seam(max_speed=2.0, params=override)

    with pytest.raises(RobotError) as error:
        s.tools.apply_speed_caps()

    (overrider,) = override
    assert str(error.value) == (
        f"PX4 speed cap {cap} reads {reads} m/s after writing 2 m/s; "
        f"PX4 changed it (e.g. {overrider} >= 0 overwrites it)"
    )


def test_a_speed_cap_mavros_has_not_pulled_fails_startup_naming_the_parameter(seam, monkeypatch):
    from peace.platforms import uav_tools

    monkeypatch.setattr(uav_tools, "_PARAM_TIMEOUT_S", 0.2)
    s = seam(max_speed=2.0, params_loaded=False)

    with pytest.raises(RobotError) as error:
        s.tools.apply_speed_caps()

    assert str(error.value) == "PX4 parameter MPC_XY_VEL_MAX not available from MAVROS after 0.2 s"
    assert [call for call in s.drone.param_calls if call[0] == "set"] == []


def test_stopping_restores_the_caps_and_the_speeds_px4_lowered_to_them(seam):
    s = seam(max_speed=2.0, params={"MPC_VEL_MAN_BACK": 8.0})
    s.tools.apply_speed_caps()
    # PX4 clamped its cruise, manual and climb speeds to the lowered caps.
    assert [s.drone.params[n] for n in ("MPC_XY_CRUISE", "MPC_VEL_MANUAL", "MPC_Z_V_AUTO_UP")] == [
        2.0,
        2.0,
        2.0,
    ]

    s.tools.restore_speed_caps()

    assert s.drone.params == {**_PX4_DEFAULTS, "MPC_VEL_MAN_BACK": 8.0}


@pytest.mark.parametrize(
    ("max_speed", "control"), [(None, True), (2.0, False)], ids=["no-speed-limit", "dry-run"]
)
def test_without_a_speed_limit_or_with_control_disabled_no_parameter_is_read_or_written(
    seam, max_speed, control
):
    s = seam(max_speed=max_speed)
    s.settings.action_enable_control = control

    s.tools.apply_speed_caps()
    s.tools.restore_speed_caps()

    assert s.drone.param_calls == []
    assert s.drone.params == _PX4_DEFAULTS


def test_with_px4s_caps_at_the_limit_a_slower_move_is_still_paced_at_its_own_speed(seam):
    s = _speed_seam(seam, max_speed=2.0)
    s.tools.apply_speed_caps()

    result = s.tools.execute("waypoint", {"x": 1.0, "y": 0.0, "speed": 1.0})
    setpoints = _settled_setpoints(s)

    assert result.outcome == "succeeded", result.message
    assert s.drone.params["MPC_XY_VEL_MAX"] == 2.0
    # 1 m/s at the 10 Hz stream rate: 0.1 m per setpoint, half of what the caps allow.
    gaps = _gaps((0.0, 0.0, 10.0), setpoints)
    assert max(gaps) == pytest.approx(0.1)
    assert all(gap <= 0.1 + 1e-9 for gap in gaps)


# ── Interruption and safety stop ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("mode", "expected_modes"), [("OFFBOARD", ["AUTO.LOITER"]), ("POSCTL", [])]
)
def test_stop_safely_loiters_only_when_the_observation_node_reports_offboard(
    ros_stubs, monkeypatch, mode, expected_modes
):
    from peace.nodes import observation
    from peace.platforms import uav_tools

    settings = PeaceSettings(_env_file=None)
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    observation_node = observation.ObservationNode()
    tools = uav_tools.UAVTools(
        node=MagicMock(name="node", get_clock=_SimClock),
        observation=observation_node,
        constraint_svc=MagicMock(name="constraint_svc"),
        settings=settings,
    )
    modes: list[str] = []
    tools._set_mode = lambda mode, timeout=5.0: modes.append(mode) or True

    observation_node.subscriptions["/mavros/state"](
        SimpleNamespace(mode=mode, armed=True, connected=True)
    )
    tools.stop_safely()

    assert modes == expected_modes


def test_interrupt_ends_a_waypoint_wait_at_once_and_stop_safely_still_loiters(
    ros_stubs, monkeypatch
):
    from peace.nodes import observation
    from peace.platforms import uav_tools

    settings = PeaceSettings(
        _env_file=None, action_enable_control=True, action_command_timeout=30.0
    )
    monkeypatch.setattr(observation, "get_settings", lambda: settings)
    observation_node = observation.ObservationNode()
    tools = uav_tools.UAVTools(
        node=MagicMock(name="node", get_clock=_SimClock),
        observation=observation_node,
        constraint_svc=ConstraintEnforcementService(
            min_clearance=1.0,
            max_altitude=50.0,
            horizontal_limit=500.0,
            no_fly_zones=[],
            max_speed=None,
        ),
        settings=settings,
    )
    modes: list[str] = []
    tools._set_mode = lambda mode, timeout=5.0: modes.append(mode) or True
    tools._start_position_stream = lambda *_: None
    observation_node.subscriptions["/mavros/state"](
        SimpleNamespace(mode="OFFBOARD", armed=True, connected=True)
    )
    results: list[ToolResult] = []
    flight = threading.Thread(
        target=lambda: results.append(tools.execute("waypoint", {"x": 20.0, "y": 0.0, "z": 5.0}))
    )

    flight.start()
    time.sleep(0.5)
    started = time.time()
    tools.interrupt()
    flight.join(5.0)

    assert not flight.is_alive()
    assert time.time() - started < 0.5
    assert [(r.outcome, r.message) for r in results] == [
        ("aborted", "Interrupted: 'waypoint' stopped before completion")
    ]
    tools.stop_safely()
    assert modes == ["AUTO.LOITER"]
