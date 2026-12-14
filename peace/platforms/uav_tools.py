"""
UAVTools — UAV-specific tool set, MAVROS/PX4 actuation backend for the agent.

Inherits the generic motion primitives (forward/back/left/right/rotate/waypoint/
navigate_to_object/localize_object) from RobotTools and provides:
  - The actuation backend (_navigate_to_waypoint, _hold_position, stop_safely)
    over OFFBOARD setpoint streaming.
  - UAV-only tools registered via @tool: arm/disarm/takeoff/land/up/down.
All MAVROS infrastructure (publisher, service clients, setpoint stream thread)
lives here; the Agent node injects the rclpy node, the Observation node and shared services.
"""

import math
import threading
import time
from typing import Optional

from geometry_msgs.msg import Point, PoseStamped, Quaternion
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Header

from peace.exceptions import SafetyViolationError, RobotError
from peace.nodes.observation import ObservationNode
from peace.platforms.robot_tools import CONTROL_DISABLED, RobotTools, tool
from peace.schemas import ToolResult
from peace.services.constraint_enforcement_service import LANDING_SITE_TOLERANCE

# Setpoint streaming constants (PX4-specific)
_STREAM_RATE: float = 10.0               # Hz
_OFFBOARD_PRESTREAM_DELAY: float = 0.3   # seconds (PX4 requirement before mode switch)
_ARRIVAL_MAX_SPEED: float = 0.5          # m/s; a target counts as reached only below this
_LAND_DESCENT_RATE: float = 0.7          # m/s; PX4's default AUTO.LAND descent rate
_LAND_SLACK_S: float = 10.0              # seconds added to the touchdown budget


class UAVTools(RobotTools):
    """
    UAV tool set. Owns MAVROS infrastructure and exposes flight-specific tools
    on top of the generic RobotTools primitives.

    Each tool method returns a ToolResult (ok flag plus success or failure message).
    When ACTION_ENABLE_CONTROL=False all control methods return immediately with
    a successful dry-run message and never call any MAVROS service.
    """

    def __init__(self, node, observation: ObservationNode, constraint_svc, settings) -> None:
        """Inject dependencies and create the MAVROS publisher and service clients."""
        super().__init__(node, observation, constraint_svc, settings)

        # ── Execution state ────────────────────────────────────────────────────
        self._lock = threading.RLock()

        # ── Setpoint streaming ─────────────────────────────────────────────────
        self._stream_thread: Optional[threading.Thread] = None
        self._stream_stop = threading.Event()
        self._stream_target: Optional[dict] = None

        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        reentrant_cb = ReentrantCallbackGroup()

        # ── Publisher ──────────────────────────────────────────────────────────
        self._position_pub = node.create_publisher(
            PoseStamped, "/mavros/setpoint_position/local", best_effort_qos
        )

        # ── Service clients ────────────────────────────────────────────────────
        self._set_mode_client = node.create_client(
            SetMode, "/mavros/set_mode", callback_group=reentrant_cb
        )
        self._arming_client = node.create_client(
            CommandBool, "/mavros/cmd/arming", callback_group=reentrant_cb
        )
        self._takeoff_client = node.create_client(
            CommandTOL, "/mavros/cmd/takeoff", callback_group=reentrant_cb
        )
        self._land_client = node.create_client(
            CommandTOL, "/mavros/cmd/land", callback_group=reentrant_cb
        )

    # ── UAV-specific tools ────────────────────────────────────────────────────

    @tool
    def up(self, dist: float = 0.5) -> ToolResult:
        """Move up dist metres."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        tz = state.position_z + dist
        return self._navigate_to_waypoint(state.position_x, state.position_y, tz, yaw_rad,
                                          tolerance=0.3, label=f"Moved up {dist}m")

    @tool
    def down(self, dist: float = 0.5) -> ToolResult:
        """Move down dist metres."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        tz = state.position_z - dist
        return self._navigate_to_waypoint(state.position_x, state.position_y, tz, yaw_rad,
                                          tolerance=0.3, label=f"Moved down {dist}m")

    @tool
    def arm(self) -> ToolResult:
        """Arm the drone motors."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if not self._set_arm(True):
            return ToolResult(ok=False, message="ERROR: Arming failed")
        return ToolResult(ok=True, message="Armed successfully")

    @tool
    def disarm(self) -> ToolResult:
        """Disarm the drone motors; succeed at once if they already are."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if not self._observation.get_robot_state().armed:
            return ToolResult(ok=True, message="Already disarmed")
        if not self._set_arm(False):
            return ToolResult(ok=False, message="ERROR: Disarming failed")
        return ToolResult(ok=True, message="Disarmed successfully")

    @tool
    def takeoff(self, height: float = 3.0) -> ToolResult:
        """Arm and climb to an Altitude of `height` m; hold and fail on timeout or failed arming."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        state = self._observation.get_robot_state()

        target_z, clamp_note = self._clamp_altitude(height)

        # PX4 sequence: stream setpoints first, then OFFBOARD, then arm
        self._start_position_stream(state.position_x, state.position_y, target_z,
                                    math.radians(state.orientation_yaw))
        self._wait(_OFFBOARD_PRESTREAM_DELAY)

        if not self._set_mode("OFFBOARD"):
            return ToolResult(
                ok=False, message="ERROR: Failed to switch to OFFBOARD mode for takeoff"
            )

        # Re-read armed state: PX4 auto-disarms on-ground drones after ~10s,
        # so the cached state.armed sampled before the OFFBOARD switch may be stale.
        state_pre_arm = self._observation.get_robot_state()
        if not state_pre_arm.armed:
            if not self._set_arm(True):
                self._hold_measured_position()
                return ToolResult(ok=False, message="ERROR: Arming failed before takeoff")

        arrived = self._wait_for_arrival(
            state.position_x, state.position_y, target_z,
            tolerance=0.5,
            timeout=self._settings.action_command_timeout,
        )
        if not arrived:
            self._hold_measured_position()
        alt = self._observation.get_robot_state().position_z
        if arrived:
            parts = ["Takeoff complete", clamp_note, f"Altitude={alt:.1f}m"]
        else:
            parts = [
                f"Takeoff timeout — current altitude={alt:.1f}m (target={target_z:.1f}m)",
                clamp_note,
            ]
        return ToolResult(ok=arrived, message=". ".join(filter(None, parts)))

    @tool
    def land(self, x: Optional[float] = None, y: Optional[float] = None) -> ToolResult:
        """Land at the given position (current position if omitted) and wait for touchdown.

        Fails without landing if the move to (x, y) fails or the landing check refuses.
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        land_x = x if x is not None else state.position_x
        land_y = y if y is not None else state.position_y

        # Use a horizontal tolerance to decide whether a re-position is needed —
        # exact float equality would force a redundant navigation step every time.
        horiz_err = math.hypot(land_x - state.position_x, land_y - state.position_y)
        if horiz_err > LANDING_SITE_TOLERANCE:
            moved = self._navigate_to_waypoint(
                land_x, land_y, state.position_z,
                math.radians(state.orientation_yaw),
                tolerance=0.5,
                label="Navigating to landing position",
            )
            if not moved.ok:
                return moved

        # Checked while the setpoint stream still holds the drone, so a refusal leaves it hovering.
        before_landing = self._observation.get_robot_state()
        try:
            self._constraint_svc.validate_landing(
                requested=None if x is None and y is None else (land_x, land_y),
                position=(before_landing.position_x, before_landing.position_y),
                objects=self._observation.get_world_model().objects,
            )
        except SafetyViolationError as e:
            return ToolResult(ok=False, message=f"ERROR: Safety violation — {e}")

        # Stop the OFFBOARD setpoint stream BEFORE switching to AUTO.LAND so PX4
        # does not see a fresh /mavros/setpoint_position/local message arrive
        # mid mode-switch and re-engage OFFBOARD.
        self._stop_stream()

        if not self._set_mode("AUTO.LAND"):
            return ToolResult(ok=False, message="ERROR: Failed to set AUTO.LAND mode")

        # Touchdown timeout scales with altitude: a 28 m hover needs ~40 s to touch down.
        state_at_land = self._observation.get_robot_state()
        descent_budget = max(
            self._settings.action_command_timeout,
            state_at_land.position_z / _LAND_DESCENT_RATE + _LAND_SLACK_S,
        )
        deadline = time.time() + descent_budget

        # Succeed at touchdown; PX4 auto-disarms a few seconds later on its own.
        while time.time() < deadline:
            state_now = self._observation.get_robot_state()
            if state_now.on_ground:
                return ToolResult(
                    ok=True,
                    message=(
                        f"Landed at ({land_x:.1f},{land_y:.1f}), "
                        f"altitude={state_now.position_z:.2f}m"
                    ),
                )
            self._wait(0.2)

        # AUTO.LAND keeps descending; a hold would need OFFBOARD and break off the landing.
        state_final = self._observation.get_robot_state()
        return ToolResult(
            ok=False,
            message=(
                f"Land timeout — alt={state_final.position_z:.2f}m, armed={state_final.armed} "
                f"at ({land_x:.1f},{land_y:.1f})"
            ),
        )

    # ── Abstract method implementations ──────────────────────────────────────

    def _navigate_to_waypoint(
        self,
        x: float,
        y: float,
        z: float,
        yaw_rad: float,
        tolerance: float,
        label: str,
    ) -> ToolResult:
        """Stream setpoints, engage OFFBOARD, wait for arrival (see `RobotTools`)."""
        z, clamp_note = self._clamp_altitude(z)
        try:
            self._constraint_svc.validate_position(x, y, z)
        except SafetyViolationError as e:
            return ToolResult(ok=False, message=f"ERROR: Safety violation — {e}")

        self._start_position_stream(x, y, z, yaw_rad)
        # PX4 requires setpoints to be streaming for ≥0.3s before switching to OFFBOARD
        self._wait(_OFFBOARD_PRESTREAM_DELAY)
        self._ensure_offboard_and_armed()
        arrived = self._wait_for_arrival(
            x, y, z, tolerance=tolerance, timeout=self._settings.action_command_timeout
        )
        if not arrived:
            self._hold_measured_position()
        state = self._observation.get_robot_state()
        pos_str = (
            f"Position: ({state.position_x:.1f},{state.position_y:.1f},{state.position_z:.1f})m, "
            f"yaw={state.orientation_yaw:.0f}°, alt={state.position_z:.1f}m"
        )
        outcome = label if arrived else f"{label} (arrival timeout)"
        return ToolResult(
            ok=arrived, message=". ".join(filter(None, [outcome, clamp_note, pos_str]))
        )

    def _motion_refusal(self) -> ToolResult | None:
        """Refuse movement while the drone is not airborne: disarmed or on the ground."""
        state = self._observation.get_robot_state()
        if not state.armed:
            reason = "disarmed"
        elif state.on_ground:
            reason = "on the ground"
        else:
            return None
        return ToolResult(ok=False, message=f"ERROR: Not airborne ({reason}) — take off first")

    def _hold_position(self, x: float, y: float, z: float, yaw_rad: float) -> None:
        """Command a hold setpoint. Idempotently engages OFFBOARD on first call."""
        self._start_position_stream(x, y, z, yaw_rad)
        if self._observation.get_robot_state().flight_mode != "OFFBOARD":
            self._wait(_OFFBOARD_PRESTREAM_DELAY)
            self._set_mode("OFFBOARD")

    def stop_safely(self) -> None:
        """Switch to AUTO.LOITER if in OFFBOARD, then stop setpoint stream."""
        if self._observation.get_robot_state().flight_mode == "OFFBOARD":
            self._node.get_logger().info("Switching to AUTO.LOITER before stopping setpoints")
            self._set_mode("AUTO.LOITER", timeout=5.0)
            time.sleep(0.5)
        self._stop_stream()

    # ── Internal navigation helpers ───────────────────────────────────────────

    def _ensure_offboard_and_armed(self) -> None:
        """Switch to OFFBOARD mode if not already there."""
        if self._observation.get_robot_state().flight_mode != "OFFBOARD":
            if not self._set_mode("OFFBOARD"):
                raise RobotError("Failed to switch to OFFBOARD mode")

    def _wait_for_arrival(
        self, x: float, y: float, z: float, tolerance: float, timeout: float
    ) -> bool:
        """Poll the Observation node until within tolerance and slowed down, or timeout.

        Returns True on arrival. The speed check keeps the next step from starting
        while the drone is still flying through the target: otherwise a following
        land() touches down past it. An unknown velocity counts as zero.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = self._observation.get_robot_state()
            dist = math.sqrt(
                (state.position_x - x) ** 2
                + (state.position_y - y) ** 2
                + (state.position_z - z) ** 2
            )
            speed = math.sqrt(
                (state.velocity_x or 0.0) ** 2
                + (state.velocity_y or 0.0) ** 2
                + (state.velocity_z or 0.0) ** 2
            )
            if dist <= tolerance and speed <= _ARRIVAL_MAX_SPEED:
                return True
            self._wait(0.2)
        return False

    # ── Setpoint streaming ────────────────────────────────────────────────────

    def _start_position_stream(self, x: float, y: float, z: float, yaw: float) -> None:
        """Stream PoseStamped setpoints toward (x, y, z, yaw) at 10 Hz.

        If the worker thread is already running, the new target is swapped in
        under the lock and picked up on the next tick — this avoids tearing
        down and rebuilding the thread on every yaw step inside rotate() /
        localize_object() loops.
        """
        with self._lock:
            self._stream_target = {"x": x, "y": y, "z": z, "yaw": yaw}
            already_running = (
                self._stream_thread is not None and self._stream_thread.is_alive()
            )
        if already_running:
            return
        self._stream_stop.clear()
        self._stream_thread = threading.Thread(target=self._stream_worker, daemon=True)
        self._stream_thread.start()
        self._node.get_logger().info(
            f"Setpoint stream started: ({x:.2f},{y:.2f},{z:.2f}), yaw={math.degrees(yaw):.1f}°"
        )

    def _stop_stream(self) -> None:
        """Signal the stream thread to stop and join it."""
        if self._stream_thread and self._stream_thread.is_alive():
            self._stream_stop.set()
            self._stream_thread.join(timeout=2.0)
            self._node.get_logger().info("Setpoint stream stopped")

    def _stream_worker(self) -> None:
        """Daemon thread: publish PoseStamped at action_setpoint_stream_rate Hz."""
        period = 1.0 / self._settings.action_setpoint_stream_rate
        while not self._stream_stop.is_set():
            tick = time.time()
            with self._lock:
                target = self._stream_target
            if target:
                self._publish_setpoint(target["x"], target["y"], target["z"], target["yaw"])
            elapsed = time.time() - tick
            remaining = period - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def _publish_setpoint(self, x: float, y: float, z: float, yaw: float) -> None:
        """Build and publish a single PoseStamped message to MAVROS."""
        msg = PoseStamped()
        msg.header = Header()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        # The LLM may emit integers; a non-float aborts the process in rclpy.
        msg.pose.position = Point(x=float(x), y=float(y), z=float(z))
        msg.pose.orientation = Quaternion(
            x=0.0,
            y=0.0,
            z=math.sin(yaw / 2.0),
            w=math.cos(yaw / 2.0),
        )
        self._position_pub.publish(msg)

    # ── MAVROS service helpers ────────────────────────────────────────────────

    def _set_mode(self, mode: str, timeout: float = 5.0) -> bool:
        """Call the MAVROS set_mode service and return True on success."""
        if not self._set_mode_client.wait_for_service(timeout_sec=timeout):
            self._node.get_logger().error("Set mode service unavailable")
            return False
        req = SetMode.Request()
        req.custom_mode = mode
        future = self._set_mode_client.call_async(req)
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                self._node.get_logger().error("Set mode request timed out")
                return False
            time.sleep(0.01)
        result = future.result()
        if result and result.mode_sent:
            return True
        self._node.get_logger().error(f"Failed to set mode to {mode}")
        return False

    def _set_arm(self, arm: bool, timeout: float = 5.0) -> bool:
        """Call the MAVROS arming service and return True on success."""
        if not self._arming_client.wait_for_service(timeout_sec=timeout):
            self._node.get_logger().error("Arming service unavailable")
            return False
        req = CommandBool.Request()
        req.value = arm
        future = self._arming_client.call_async(req)
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                self._node.get_logger().error("Arming request timed out")
                return False
            time.sleep(0.01)
        result = future.result()
        if result and result.success:
            self._node.get_logger().info("Armed" if arm else "Disarmed")
            return True
        self._node.get_logger().error("Arming command rejected")
        return False
