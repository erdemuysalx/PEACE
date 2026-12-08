"""Observation node — holds the current Robot state and World model and their histories."""

import json
import math
import threading
import time
from collections import deque

from mavros_msgs.msg import State
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from peace.core.config import get_settings
from peace.schemas import RobotState, WorldModel


class ObservationNode(Node):
    """
    Thread-safe store of what the system knows about the robot and its environment.

    Subscribes to:
      - MAVROS state             — flight mode, armed and connected flags
      - odometry                 — position, velocity and orientation
      - TOPIC_SCENE_DESCRIPTION  — SceneDescription (localized objects) from PerceptionNode

    The robot state is stamped when telemetry arrives; the world model carries the
    capture time of its scene description. The robot-state history is sampled every
    AGENT_MEMORY_INTERVAL seconds and the world-model history gets one snapshot per
    scene description; both keep the last AGENT_MEMORY_WINDOW snapshots. Readers on
    any thread get copies, never the live snapshots.
    """

    def __init__(self) -> None:
        """Set up the snapshots, the bounded histories, the subscriptions and the sampler."""
        super().__init__("observation_node")
        self.settings = get_settings()

        self._lock = threading.Lock()
        self._robot_state = RobotState()
        self._world_model = WorldModel()
        self._robot_state_history: deque[RobotState] = deque(
            maxlen=self.settings.agent_memory_window
        )
        self._world_model_history: deque[WorldModel] = deque(
            maxlen=self.settings.agent_memory_window
        )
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
        self.create_timer(
            self.settings.agent_memory_interval,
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
        """Append a copy of the current robot state to the history, once telemetry has arrived."""
        with self._lock:
            if self._robot_state.timestamp:
                self._robot_state_history.append(self._robot_state.model_copy())

    def _scene_cb(self, msg: String) -> None:
        """Parse a SceneDescription into the world model and append it to the history."""
        try:
            data = json.loads(msg.data)
            objects = []
            for obj in data.get("objects", []):
                world_pos = obj.get("world_pos", [0.0, 0.0, 0.0])
                objects.append(
                    {
                        "id": obj.get("id", -1),
                        "label": obj.get("label", "unknown"),
                        "confidence": obj.get("confidence", 0.0),
                        "world_x": world_pos[0] if len(world_pos) > 0 else 0.0,
                        "world_y": world_pos[1] if len(world_pos) > 1 else 0.0,
                        "world_z": world_pos[2] if len(world_pos) > 2 else 0.0,
                        "depth_meters": obj.get("depth_meters", 0.0),
                        "depth_valid": obj.get("depth_valid", False),
                    }
                )
            with self._lock:
                self._world_model.timestamp = data["timestamp"]
                self._world_model.objects = objects[: self.settings.world_model_max_objects]
                self._world_model_history.append(self._world_model.model_copy())
            self.get_logger().debug(
                f"Objects updated: {len(objects)} objects — "
                + ", ".join(
                    f"{d['label']}(depth_valid={d['depth_valid']}, "
                    f"pos=({d['world_x']:.1f},{d['world_y']:.1f}))"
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

    def get_robot_state_history(self, n: int) -> list[RobotState]:
        """Return the last n robot-state snapshots, oldest first."""
        return self._last(self._robot_state_history, n)

    def get_world_model_history(self, n: int) -> list[WorldModel]:
        """Return the last n world-model snapshots, oldest first."""
        return self._last(self._world_model_history, n)

    def _last(self, history: deque, n: int) -> list:
        """Copy the last n entries of a history under the lock."""
        with self._lock:
            entries = list(history)
        return entries[-n:] if n < len(entries) else entries
