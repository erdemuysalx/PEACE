"""Observation node — holds the live Robot state and World model and feeds Memory."""

import json
import math
import threading
import time

from mavros_msgs.msg import ExtendedState, State
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Range
from std_msgs.msg import String

from peace.core.config import get_settings
from peace.memory import Memory
from peace.schemas import RobotState, WorldModel

# mavros_msgs/ExtendedState landed_state values; the message constants are unavailable in tests.
_LANDED_STATE_UNDEFINED = 0
_LANDED_STATE_ON_GROUND = 1

# Beyond this tilt from vertical the beam hits the ground farther to the side than the drone is
# high, so the reading no longer describes the surface below; PX4's MPC_TILTMAX_AIR is 45 deg too.
_MAX_RANGEFINDER_TILT_DEG = 45.0


class ObservationNode(Node):
    """
    Thread-safe store of the live robot state and world model.

    Subscribes to:
      - TOPIC_NAMESPACE/state    — flight mode, armed and connected flags
      - TOPIC_NAMESPACE/extended_state — whether the vehicle is on the ground
      - TOPIC_NAMESPACE/rangefinder_down — height above ground (downward rangefinder range)
      - TOPIC_ODOM               — position, velocity and orientation
      - TOPIC_SCENE_DESCRIPTION  — SceneDescription (localized objects) from PerceptionNode

    The robot state is stamped when telemetry arrives; the world model carries the
    capture time of its scene description. Readers on any thread get copies, never
    the live snapshots.

    With a Memory, the node records the live robot state every MEMORY_INTERVAL
    seconds once telemetry has arrived, and on each scene description the outgoing
    world model before replacing it. Without one it records nothing.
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
        self._world_model = WorldModel()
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
            self.settings.topic_scene_description,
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
        """Update flight mode, armed and connected flags; log flight-mode changes."""
        with self._lock:
            self._robot_state.timestamp = time.time()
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
            self._robot_state.height_above_ground = (
                reading * cos_tilt if in_range and upright else None
            )

    def _odom_cb(self, msg: Odometry) -> None:
        """Update position, velocity and orientation."""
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

        with self._lock:
            self._robot_state.timestamp = time.time()
            self._robot_state.position_x = p.x
            self._robot_state.position_y = p.y
            self._robot_state.position_z = p.z
            self._robot_state.velocity_x = v.x
            self._robot_state.velocity_y = v.y
            self._robot_state.velocity_z = v.z
            self._robot_state.orientation_roll = math.degrees(roll)
            self._robot_state.orientation_pitch = math.degrees(pitch)
            self._robot_state.orientation_yaw = math.degrees(yaw)

    def _sample_robot_state(self) -> None:
        """Record a copy of the live robot state into Memory, once telemetry has arrived."""
        with self._lock:
            if self._robot_state.timestamp:
                self.memory.record_robot_state(self._robot_state.model_copy())

    def _scene_cb(self, msg: String) -> None:
        """Replace the world model with a SceneDescription, recording the outgoing one."""
        try:
            data = json.loads(msg.data)
            objects = []
            for obj in data.get("objects", []):
                # An object without depth has no position, so its world x/y/z stay empty.
                world_pos = obj.get("world_pos") or [None, None, None]
                objects.append(
                    {
                        "id": obj.get("id", -1),
                        "label": obj.get("label", "unknown"),
                        "confidence": obj.get("confidence", 0.0),
                        "world_x": world_pos[0],
                        "world_y": world_pos[1],
                        "world_z": world_pos[2],
                        "depth_meters": obj.get("depth_meters", 0.0),
                        "depth_valid": obj.get("depth_valid", False),
                    }
                )
            capture_time = data["timestamp"]
            with self._lock:
                # A zero timestamp means no scene has arrived yet, so there is nothing to record.
                if self.memory is not None and self._world_model.timestamp:
                    self.memory.record_world_model(self._world_model.model_copy())
                self._world_model.timestamp = capture_time
                self._world_model.objects = objects[: self.settings.world_model_max_objects]
            self.get_logger().debug(
                f"Objects updated: {len(objects)} objects — "
                + ", ".join(
                    f"{d['label']}(pos=({d['world_x']:.1f},{d['world_y']:.1f}))"
                    if d["depth_valid"]
                    else f"{d['label']}(no position)"
                    for d in objects
                )
            )
        except Exception as e:
            self.get_logger().error(f"Failed to parse scene description: {e}")

    # ── Read API (thread-safe, returns copies) ────────────────────────────────

    def get_robot_state(self) -> RobotState:
        """Return a copy of the current robot state."""
        with self._lock:
            return self._robot_state.model_copy()

    def get_world_model(self) -> WorldModel:
        """Return a copy of the current world model."""
        with self._lock:
            return self._world_model.model_copy()
