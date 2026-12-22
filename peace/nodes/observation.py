"""Observation node — holds the live Robot state and latest Scene and feeds Memory."""

import math
import threading
import time

from mavros_msgs.msg import ExtendedState, State
from nav_msgs.msg import Odometry
from pydantic import ValidationError
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Range
from std_msgs.msg import String

from peace.core.config import get_settings
from peace.memory import Memory
from peace.schemas import RobotState, Scene

# mavros_msgs/ExtendedState landed_state values; the message constants are unavailable in tests.
_LANDED_STATE_UNDEFINED = 0
_LANDED_STATE_ON_GROUND = 1

# Beyond this tilt from vertical the beam hits the ground farther to the side than the drone is
# high, so the reading no longer describes the surface below; PX4's MPC_TILTMAX_AIR is 45 deg too.
_MAX_RANGEFINDER_TILT_DEG = 45.0

# ROS-clock seconds (sim time in SITL) without a new reading before Height above ground or
# on-ground counts as stale; PX4 streams both at several Hz of sim time.
_READING_TIMEOUT_S = 1.0

# Wall seconds without a flight-controller message (status or odometry) before the link counts
# as lost; ~30 Hz odometry keeps the gap under 1 s down to SITL at 0.05x, unlike the 1 Hz status.
_LINK_TIMEOUT_S = 5.0


class ObservationNode(Node):
    """
    Thread-safe store of the live robot state and latest Scene.

    Subscribes to:
      - TOPIC_NAMESPACE/state    — flight mode, armed and connected flags
      - TOPIC_NAMESPACE/extended_state — whether the vehicle is on the ground
      - TOPIC_NAMESPACE/rangefinder_down — height above ground (downward rangefinder range)
      - TOPIC_ODOM               — position, velocity and orientation
      - TOPIC_SCENE              — Scene (localized objects) from PerceptionNode

    The robot state is stamped when telemetry arrives; the Scene carries the capture
    time of its frame. Readers on any thread get copies, never
    the live snapshots. Height above ground and on-ground read as unknown once their topic
    has been silent for _READING_TIMEOUT_S on the node's ROS clock.

    With a Memory, the node records the live robot state every MEMORY_INTERVAL
    seconds once telemetry has arrived, and on each Scene the outgoing Scene before
    replacing it. Without one it records nothing.
    """

    def __init__(self, memory: Memory | None = None) -> None:
        """Set up the live snapshots, the subscriptions and, with a Memory, the sampler.

        Args:
            memory: Memory to record past snapshots into, or None to keep no history.
        """
        super().__init__("observation_node")
        self.settings = get_settings()
        self.memory = memory

        self._lock = threading.Lock()
        self._robot_state = RobotState()
        # Wall time (time.monotonic) of the latest flight-controller message that keeps the link
        # alive; None before the first status.
        self._link_alive_at: float | None = None
        # ROS-clock time (`now()`) of the latest rangefinder and extended-state readings; None
        # before the first one.
        self._height_read_at: float | None = None
        self._on_ground_read_at: float | None = None
        self._scene = Scene(timestamp=0.0, summary="", objects=[])
        self._prev_mode: str | None = None

        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        reentrant_cb = ReentrantCallbackGroup()

        self.create_subscription(
            State,
            self.settings.topic_namespace + "/state",
            self._state_cb,
            best_effort_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            ExtendedState,
            self.settings.topic_namespace + "/extended_state",
            self._extended_state_cb,
            best_effort_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            Range,
            self.settings.topic_namespace + "/rangefinder_down",
            self._rangefinder_down_cb,
            best_effort_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            Odometry,
            self.settings.topic_odom,
            self._odom_cb,
            best_effort_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            String,
            self.settings.topic_scene,
            self._scene_cb,
            reliable_qos,
            callback_group=reentrant_cb,
        )
        if self.memory is not None:
            self.create_timer(
                self.settings.memory_interval,
                self._sample_robot_state,
                callback_group=reentrant_cb,
            )

    # ── Telemetry and scene callbacks ─────────────────────────────────────────

    def _state_cb(self, msg: State) -> None:
        """Update flight mode, armed and connected flags; log flight-mode changes.

        A status that reports or ends a Link loss forgets on-ground and height above ground,
        which stay unknown until their own topics report again.
        """
        with self._lock:
            if not msg.connected or self._link_lost():
                self._robot_state.on_ground = self._robot_state.height_above_ground = None
            self._robot_state.timestamp = time.time()
            self._link_alive_at = time.monotonic()
            self._robot_state.flight_mode = msg.mode
            self._robot_state.armed = msg.armed
            self._robot_state.connected = msg.connected
        mode = msg.mode or "UNKNOWN"
        if mode != self._prev_mode:
            self.get_logger().info(f"Mode: {self._prev_mode} -> {mode}")
            self._prev_mode = mode

    def _extended_state_cb(self, msg: ExtendedState) -> None:
        """Update whether the vehicle is on the ground; an undefined landed state is unknown."""
        if msg.landed_state == _LANDED_STATE_UNDEFINED:
            on_ground = None
        else:
            on_ground = msg.landed_state == _LANDED_STATE_ON_GROUND
        with self._lock:
            self._robot_state.timestamp = time.time()
            self._on_ground_read_at = self.now()
            self._robot_state.on_ground = on_ground

    def _rangefinder_down_cb(self, msg: Range) -> None:
        """Update the height above ground from the downward rangefinder's slant range.

        The range is corrected to the vertical by the latest odometry attitude. A reading that
        is not finite, lies outside `min_range`..`max_range`, or is taken above the tilt limit
        makes the height above ground unknown.
        """
        reading = msg.range
        in_range = math.isfinite(reading) and msg.min_range <= reading <= msg.max_range
        with self._lock:
            cos_tilt = math.cos(math.radians(self._robot_state.orientation_roll)) * math.cos(
                math.radians(self._robot_state.orientation_pitch)
            )
            upright = cos_tilt >= math.cos(math.radians(_MAX_RANGEFINDER_TILT_DEG))
            self._robot_state.timestamp = time.time()
            self._height_read_at = self.now()
            self._robot_state.height_above_ground = (
                reading * cos_tilt if in_range and upright else None
            )

    def _odom_cb(self, msg: Odometry) -> None:
        """Update position, velocity and orientation; keep an established link alive.

        MAVROS sends the twist in the body axes; the velocity is rotated into the Local frame
        by the orientation in the same message. Odometry neither starts a link before the first
        status nor ends a Link loss, because
        the flags it would leave showing come from a status sent before the loss.
        """
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear

        # ZYX Euler angles from the orientation quaternion.
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        sinp = 2.0 * (q.w * q.y - q.z * q.x)
        pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)

        sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        # Body (forward, left, up) to ENU: the rotation matrix of the orientation quaternion.
        vx = (
            (1.0 - 2.0 * (q.y * q.y + q.z * q.z)) * v.x
            + 2.0 * (q.x * q.y - q.w * q.z) * v.y
            + 2.0 * (q.x * q.z + q.w * q.y) * v.z
        )
        vy = (
            2.0 * (q.x * q.y + q.w * q.z) * v.x
            + (1.0 - 2.0 * (q.x * q.x + q.z * q.z)) * v.y
            + 2.0 * (q.y * q.z - q.w * q.x) * v.z
        )
        vz = (
            2.0 * (q.x * q.z - q.w * q.y) * v.x
            + 2.0 * (q.y * q.z + q.w * q.x) * v.y
            + (1.0 - 2.0 * (q.x * q.x + q.y * q.y)) * v.z
        )

        with self._lock:
            if self._link_alive_at is not None and not self._link_lost():
                self._link_alive_at = time.monotonic()
            self._robot_state.timestamp = time.time()
            self._robot_state.pose_timestamp = self._robot_state.timestamp
            self._robot_state.position_x = p.x
            self._robot_state.position_y = p.y
            self._robot_state.position_z = p.z
            self._robot_state.velocity_x = vx
            self._robot_state.velocity_y = vy
            self._robot_state.velocity_z = vz
            self._robot_state.orientation_roll = math.degrees(roll)
            self._robot_state.orientation_pitch = math.degrees(pitch)
            self._robot_state.orientation_yaw = math.degrees(yaw)

    def _sample_robot_state(self) -> None:
        """Record a copy of the live robot state into Memory, once telemetry has arrived."""
        with self._lock:
            if self._robot_state.timestamp:
                self.memory.record_robot_state(self._read_robot_state())

    def _scene_cb(self, msg: String) -> None:
        """Replace the latest Scene with the received one, recording the outgoing one."""
        try:
            scene = Scene.model_validate_json(msg.data)
        except ValidationError as e:
            self.get_logger().error(f"Failed to parse scene: {e}")
            return
        scene.objects = scene.objects[: self.settings.scene_max_objects]
        with self._lock:
            # A zero timestamp means no scene has arrived yet, so there is nothing to record.
            if self.memory is not None and self._scene.timestamp:
                self.memory.record_scene(self._scene)
            self._scene = scene
        self.get_logger().debug(
            f"Objects updated: {len(scene.objects)} objects — "
            + ", ".join(
                f"{o.label}(pos=({o.position_x:.1f},{o.position_y:.1f}))"
                if o.depth_valid
                else f"{o.label}(no position)"
                for o in scene.objects
            )
        )

    # ── Read API (thread-safe, returns copies) ────────────────────────────────

    def now(self) -> float:
        """Return the node's ROS clock in seconds (sim time in SITL); Scenes are stamped on it."""
        return self.get_clock().now().nanoseconds / 1e9

    def get_robot_state(self) -> RobotState:
        """Return a copy of the current robot state (see `RobotState` for a Link loss)."""
        with self._lock:
            return self._read_robot_state()

    def _read_robot_state(self) -> RobotState:
        """Return a copy of the robot state, its flags unknown on a Link loss.

        Height above ground and on-ground are also unknown when their reading is stale.
        Call with the lock held.
        """
        if not self._link_lost():
            now = self.now()
            stale = {}
            if not self._is_fresh(self._height_read_at, now):
                stale["height_above_ground"] = None
            if not self._is_fresh(self._on_ground_read_at, now):
                stale["on_ground"] = None
            return self._robot_state.model_copy(update=stale)
        return self._robot_state.model_copy(
            update={
                "connected": False,
                "armed": None,
                "flight_mode": None,
                "on_ground": None,
                "height_above_ground": None,
            }
        )

    @staticmethod
    def _is_fresh(read_at: float | None, now: float) -> bool:
        """Return True if a reading taken at `read_at` is at most _READING_TIMEOUT_S old.

        A reading at ROS time 0 (use_sim_time before the first /clock) never ages, and one
        from after `now` predates a simulator restart, so neither counts as fresh.
        """
        if read_at is None or read_at == 0.0:
            return False
        return 0.0 <= now - read_at <= _READING_TIMEOUT_S

    def _link_lost(self) -> bool:
        """Return True on a Link loss; never before the first flight-controller status.

        A Link loss is MAVROS reporting the link down, or no flight-controller message (status
        or odometry) for _LINK_TIMEOUT_S of wall time (a frozen simulator also freezes sim
        time). Call with the lock held.
        """
        if self._link_alive_at is None:
            return False
        stale = time.monotonic() - self._link_alive_at > _LINK_TIMEOUT_S
        return stale or not self._robot_state.connected

    def get_scene(self) -> Scene:
        """Return a deep copy of the latest Scene, so changing it never touches Memory."""
        with self._lock:
            return self._scene.model_copy(deep=True)
