"""
UAVTools — UAV-specific tool set, MAVROS/PX4 actuation backend for the agent.

Inherits the generic motion primitives (forward/back/left/right/rotate/waypoint/
navigate_to_object/localize_object) from RobotTools and provides:
  - The actuation backend (_navigate_to_waypoint, _hold_position, stop_safely)
    over OFFBOARD setpoint streaming.
  - UAV-only tools registered via @tool: arm/disarm/takeoff/land/up/down.
  - PX4's speed caps held at the Speed limit while PEACE runs
    (apply_speed_caps / restore_speed_caps).
All MAVROS infrastructure (publisher, service clients, setpoint stream thread)
lives here; the Agent node injects the rclpy node, the Observation node and shared services.
"""

import math
import threading
import time
from typing import Literal, Optional

from geometry_msgs.msg import Point, PoseStamped, Quaternion
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.client import Client
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Header

from peace.exceptions import SafetyViolationError, RobotError
from peace.nodes.observation import ObservationNode
from peace.platforms.robot_tools import CONTROL_DISABLED, RobotTools, tool
from peace.schemas import RobotState, ToolOutcome, ToolResult
from peace.services.constraint_enforcement_service import LANDING_SITE_TOLERANCE

# Setpoint streaming constants (PX4-specific)
_STREAM_RATE: float = 10.0               # Hz
_OFFBOARD_PRESTREAM_DELAY: float = 0.3   # seconds (PX4 requirement before mode switch)
_ARRIVAL_MAX_SPEED: float = 0.5          # m/s; a target counts as reached only below this
_LAND_DESCENT_RATE: float = 0.7          # m/s; PX4's default AUTO.LAND descent rate
_LAND_SLACK_S: float = 10.0              # seconds added to the touchdown budget
_PACED_SLACK_S: float = 10.0             # seconds added to a paced move's arrival wait
_LIFTOFF_LEAD: float = 1.0               # m; takeoff setpoint above the drone until liftoff
_LIFTOFF_CLIMB: float = 0.2              # m; measured climb that counts as liftoff
_LIFTOFF_TIMEOUT_S: float = 15.0         # seconds; PX4's spool-up and takeoff ramp take 3-8 s
_LIFTOFF_POLL_S: float = 0.05            # seconds between Altitude reads while waiting for liftoff

# PX4's speed caps, each with the parameter that overwrites it while that one is >= 0.
_SPEED_CAPS: dict[str, str] = {
    "MPC_XY_VEL_MAX": "MPC_XY_VEL_ALL",
    "MPC_Z_VEL_MAX_UP": "MPC_Z_VEL_ALL",
    "MPC_Z_VEL_MAX_DN": "MPC_Z_VEL_ALL",
}
# Speeds PX4 lowers for good to a cap that drops below them (MulticopterPositionControl.cpp).
_CAPPED_SPEEDS: tuple[str, ...] = (
    "MPC_XY_CRUISE",
    "MPC_VEL_MANUAL",
    "MPC_VEL_MAN_BACK",
    "MPC_VEL_MAN_SIDE",
    "MPC_Z_V_AUTO_UP",
    "MPC_Z_V_AUTO_DN",
)
# Parameter access runs before the robot clock is sure to tick, so these are wall seconds.
_PARAM_TIMEOUT_S: float = 30.0          # MAVROS's time to serve the parameters
_PARAM_SETTLE_S: float = 1.0            # PX4's time to overwrite a written cap before read-back
_PARAM_POLL_S: float = 0.5              # interval between reads while MAVROS pulls the parameters
_PARAM_TOLERANCE: float = 1e-4          # m/s; PX4 stores the caps as float32


def _paced_step(
    current: tuple[float, float, float], target: tuple[float, float, float], max_step: float
) -> tuple[float, float, float]:
    """Return the point at most max_step metres from current along the straight line to target."""
    distance = math.dist(current, target)
    if distance <= max_step:
        return target
    fraction = max_step / distance
    return (
        current[0] + (target[0] - current[0]) * fraction,
        current[1] + (target[1] - current[1]) * fraction,
        current[2] + (target[2] - current[2]) * fraction,
    )


def _speed(state: RobotState) -> float:
    """Return the measured speed in m/s; an unknown velocity component counts as zero."""
    return math.sqrt(
        (state.velocity_x or 0.0) ** 2
        + (state.velocity_y or 0.0) ** 2
        + (state.velocity_z or 0.0) ** 2
    )


class UAVTools(RobotTools):
    """
    UAV tool set. Owns MAVROS infrastructure and exposes flight-specific tools
    on top of the generic RobotTools primitives.

    Each tool method returns a ToolResult (Tool outcome plus the message the agent reads).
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
        # The last published position; a paced stream advances from it.
        self._stream_setpoint: tuple[float, float, float] | None = None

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
        self._get_params_client = node.create_client(
            GetParameters, "/mavros/param/get_parameters", callback_group=reentrant_cb
        )
        self._set_params_client = node.create_client(
            SetParameters, "/mavros/param/set_parameters", callback_group=reentrant_cb
        )

        # PX4's speed parameters as read before apply_speed_caps wrote any; None until then.
        self._saved_speed_params: dict[str, float] | None = None

    # ── PX4 speed caps ────────────────────────────────────────────────────────

    def apply_speed_caps(self) -> None:
        """Lower PX4's speed caps to the Speed limit and confirm them by reading them back.

        Each cap becomes the lower of its current value and the limit. The caps and the speeds
        PX4 clamps to them are remembered first, for `restore_speed_caps`. Without a Speed
        limit, or with control disabled, no parameter is read or written. Call it while the
        node is spun: it waits for MAVROS service replies.

        Raises:
            RobotError: A parameter could not be read or written, or a cap read back other
                than written (e.g. MPC_XY_VEL_ALL >= 0 overwrites it).
        """
        limit = self._constraint_svc.max_speed
        if limit is None or not self._settings.action_enable_control:
            return
        self._saved_speed_params = self._read_params([*_SPEED_CAPS, *_CAPPED_SPEEDS])
        caps = {name: min(self._saved_speed_params[name], limit) for name in _SPEED_CAPS}
        self._write_params(caps)
        time.sleep(_PARAM_SETTLE_S)
        read_back = self._read_params(list(caps))
        for name, value in caps.items():
            if not math.isclose(read_back[name], value, abs_tol=_PARAM_TOLERANCE):
                raise RobotError(
                    f"PX4 speed cap {name} reads {read_back[name]:g} m/s after writing "
                    f"{value:g} m/s; PX4 changed it (e.g. {_SPEED_CAPS[name]} >= 0 overwrites it)"
                )
        self._node.get_logger().info(
            "PX4 speed caps set: " + ", ".join(f"{n}={v:g}" for n, v in caps.items())
        )

    def restore_speed_caps(self) -> None:
        """Write back the PX4 parameters as read before `apply_speed_caps`; no-op if never applied.

        The caps go first, so PX4 doesn't clamp the restored speeds to the lowered caps.

        Raises:
            RobotError: A parameter could not be written.
        """
        if self._saved_speed_params is None:
            return
        saved, self._saved_speed_params = self._saved_speed_params, None
        self._write_params({name: saved[name] for name in _SPEED_CAPS})
        self._write_params({name: saved[name] for name in _CAPPED_SPEEDS})
        self._node.get_logger().info("PX4 speed caps restored")

    # ── UAV-specific tools ────────────────────────────────────────────────────

    @tool
    def up(self, dist: float = 0.5, speed: float | None = None) -> ToolResult:
        """Move up dist metres.

        speed is in m/s (None = fastest allowed).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        tz = state.position_z + dist
        return self._navigate_to_waypoint(
            state.position_x,
            state.position_y,
            tz,
            yaw_rad,
            tolerance=0.3,
            label=f"Moved up {dist}m",
            speed=speed,
        )

    @tool
    def down(self, dist: float = 0.5, speed: float | None = None) -> ToolResult:
        """Move down dist metres.

        speed is in m/s (None = fastest allowed).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        tz = state.position_z - dist
        try:
            self._constraint_svc.require_height_above_ground(
                state.height_above_ground,
                f"descending from {state.position_z:.1f} m to {tz:.1f} m",
            )
        except SafetyViolationError as e:
            return ToolResult(outcome="failed", message=f"Safety violation — {e}")
        return self._navigate_to_waypoint(
            state.position_x,
            state.position_y,
            tz,
            yaw_rad,
            tolerance=0.3,
            label=f"Moved down {dist}m",
            speed=speed,
        )

    @tool
    def arm(self) -> ToolResult:
        """Arm the drone motors."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if not self._set_arm(True):
            return ToolResult(outcome="failed", message="Arming failed")
        return ToolResult(outcome="succeeded", message="Armed successfully")

    @tool
    def disarm(self) -> ToolResult:
        """Disarm the drone motors; succeed at once if they already are."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if self._observation.get_robot_state().armed is False:
            return ToolResult(outcome="succeeded", message="Already disarmed")
        if not self._set_arm(False):
            return ToolResult(outcome="failed", message="Disarming failed")
        return ToolResult(outcome="succeeded", message="Disarmed successfully")

    @tool
    def takeoff(self, height: float = 3.0) -> ToolResult:
        """Arm and climb to an Altitude of `height` m; hold and fail on timeout or failed arming.

        The setpoint holds the start position until PX4 reports OFFBOARD and accepts arming;
        from then on it is paced from the position measured at arming. With a Speed limit, a
        drone not known to be airborne first gets a setpoint at most _LIFTOFF_LEAD m above
        the start, and the takeoff fails if within _LIFTOFF_TIMEOUT_S PX4 neither reports it
        off the ground nor has it climbed _LIFTOFF_CLIMB m. A failed switch to OFFBOARD stops the setpoint stream and fails.
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        state = self._observation.get_robot_state()

        try:
            target_z, clamp_note = self._clamp_altitude(height)
        except SafetyViolationError as e:
            return ToolResult(outcome="failed", message=f"Safety violation — {e}")

        # PX4 sequence: stream setpoints first, then OFFBOARD, then arm; hold until armed.
        speed = self._constraint_svc.max_speed
        yaw = math.radians(state.orientation_yaw)
        self._start_position_stream(
            state.position_x, state.position_y, state.position_z, yaw, speed=None
        )
        self._wait(_OFFBOARD_PRESTREAM_DELAY)

        if not self._set_mode("OFFBOARD"):
            # A grounded drone outside OFFBOARD must not keep a live setpoint stream.
            self._stop_stream()
            return ToolResult(
                outcome="failed", message="Failed to switch to OFFBOARD mode for takeoff"
            )

        # Re-read armed state: PX4 auto-disarms on-ground drones after ~10s,
        # so the cached state.armed sampled before the OFFBOARD switch may be stale.
        state_pre_arm = self._observation.get_robot_state()
        if not state_pre_arm.armed:
            if not self._set_arm(True):
                self._hold_measured_position()
                return ToolResult(outcome="failed", message="Arming failed before takeoff")

        # PX4 ramps its climb up for seconds after arming: a paced setpoint must not run ahead.
        lifting = speed is not None and state.on_ground is not False
        if lifting:
            lift_z = min(state.position_z + _LIFTOFF_LEAD, target_z)
            self._start_position_stream(
                state.position_x, state.position_y, lift_z, yaw, speed, from_measured=True
            )
            liftoff_z = min(state.position_z + _LIFTOFF_CLIMB, (state.position_z + lift_z) / 2)
            if not self._wait_for_liftoff(liftoff_z, _LIFTOFF_TIMEOUT_S):
                self._hold_measured_position()
                alt = self._observation.get_robot_state().position_z
                parts = [
                    (
                        f"Takeoff timeout — no liftoff, current altitude={alt:.1f}m "
                        f"(target={target_z:.1f}m)"
                    ),
                    clamp_note,
                ]
                return ToolResult(outcome="failed", message=". ".join(filter(None, parts)))
        self._start_position_stream(
            state.position_x, state.position_y, target_z, yaw, speed, from_measured=not lifting
        )

        # No minimum-clearance monitor: a takeoff starts on the ground, below the minimum clearance.
        arrival, _ = self._wait_for_arrival(
            state.position_x, state.position_y, target_z,
            tolerance=0.5,
            timeout=self._arrival_timeout(abs(target_z - state.position_z), speed),
        )
        arrived = arrival == "arrived"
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
        return ToolResult(
            outcome="succeeded" if arrived else "failed", message=". ".join(filter(None, parts))
        )

    @tool
    def land(self, x: Optional[float] = None, y: Optional[float] = None) -> ToolResult:
        """Land at the given position (current position if omitted) and wait for touchdown.

        Lands through PX4's AUTO.LAND, also with the height above ground unknown, and succeeds
        once PX4 reports on-ground. The touchdown wait scales with the height above ground,
        or with the altitude when it is unknown. Fails without landing if a given (x, y)
        violates a Geofence, the landing spot (the drone's position without (x, y)) or the
        drone lies in a No-fly zone, or the landing check refuses. Holds the measured position and
        fails if PX4 doesn't switch to AUTO.LAND. Returns the move's result without landing if
        the move to (x, y) does not succeed (the minimum-clearance monitor watches it and
        aborts it on a breach).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        land_x = x if x is not None else state.position_x
        land_y = y if y is not None else state.position_y
        try:
            if x is not None or y is not None:
                # Checked here too, because a spot within LANDING_SITE_TOLERANCE skips the move.
                self._constraint_svc.validate_position(
                    land_x,
                    land_y,
                    state.position_z,
                    current=(state.position_x, state.position_y),
                )
        except SafetyViolationError as e:
            return ToolResult(outcome="failed", message=f"Safety violation — {e}")

        # Use a horizontal tolerance to decide whether a re-position is needed —
        # exact float equality would force a redundant navigation step every time.
        horiz_err = math.hypot(land_x - state.position_x, land_y - state.position_y)
        if horiz_err > LANDING_SITE_TOLERANCE:
            moved = self._navigate_to_waypoint(
                land_x, land_y, state.position_z,
                math.radians(state.orientation_yaw),
                tolerance=0.5,
                label="Navigating to landing position",
                speed=None,
            )
            if moved.outcome != "succeeded":
                return moved

        # Checked while the setpoint stream still holds the drone, so a refusal leaves it hovering.
        before_landing = self._observation.get_robot_state()
        try:
            self._constraint_svc.validate_landing(
                requested=None if x is None and y is None else (land_x, land_y),
                position=(before_landing.position_x, before_landing.position_y),
                objects=self._observation.get_scene().objects,
            )
        except SafetyViolationError as e:
            return ToolResult(outcome="failed", message=f"Safety violation — {e}")

        # The stream holds the drone until PX4 reports AUTO.LAND: stopped earlier, a refused
        # switch would leave OFFBOARD without setpoints and trip PX4's offboard-loss failsafe.
        if not self._set_mode("AUTO.LAND"):
            self._hold_measured_position()
            return ToolResult(outcome="failed", message="Failed to set AUTO.LAND mode")
        self._stop_stream()

        # The touchdown budget scales with the drop: a 28 m hover needs ~40 s to touch down.
        # Without a Height above ground the Altitude stands in for it (ADR-0004).
        drop = before_landing.height_above_ground
        if drop is None:
            drop = before_landing.position_z
        descent_budget = max(
            self._settings.action_command_timeout, drop / _LAND_DESCENT_RATE + _LAND_SLACK_S
        )
        deadline = self._now() + descent_budget

        # Succeed at touchdown; PX4 auto-disarms a few seconds later on its own.
        while self._now() < deadline:
            state_now = self._observation.get_robot_state()
            if state_now.on_ground:
                return ToolResult(
                    outcome="succeeded",
                    message=(
                        f"Landed at ({land_x:.1f},{land_y:.1f}), "
                        f"altitude={state_now.position_z:.2f}m"
                    ),
                )
            self._wait(0.2)

        # AUTO.LAND keeps descending; a hold would need OFFBOARD and break off the landing.
        state_final = self._observation.get_robot_state()
        armed = "unknown" if state_final.armed is None else state_final.armed
        return ToolResult(
            outcome="failed",
            message=(
                f"Land timeout — alt={state_final.position_z:.2f}m, armed={armed} "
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
        speed: float | None,
    ) -> ToolResult:
        """Stream setpoints, engage OFFBOARD, wait for arrival (see `RobotTools`)."""
        move_start = self._observation.get_robot_state()
        try:
            z, clamp_note = self._clamp_altitude(z)
            speed, speed_note = self._clamp_speed(speed)
            self._constraint_svc.validate_position(
                x, y, z, current=(move_start.position_x, move_start.position_y)
            )
        except SafetyViolationError as e:
            return ToolResult(outcome="failed", message=f"Safety violation — {e}")

        distance = math.dist(
            (move_start.position_x, move_start.position_y, move_start.position_z), (x, y, z)
        )
        self._start_position_stream(x, y, z, yaw_rad, speed)
        # PX4 requires setpoints to be streaming for ≥0.3s before switching to OFFBOARD
        self._wait(_OFFBOARD_PRESTREAM_DELAY)
        self._ensure_offboard_and_armed()
        arrival, reached = self._wait_for_arrival(
            x,
            y,
            z,
            tolerance=tolerance,
            timeout=self._arrival_timeout(distance, speed),
            move_start=move_start,
        )
        outcome: ToolOutcome
        if arrival == "arrived":
            outcome, summary = "succeeded", label
        elif arrival == "timeout":
            self._hold_measured_position()
            outcome, summary = "failed", f"{label} (arrival timeout)"
        else:
            # A minimum-clearance breach is a safety stop while the call runs.
            outcome = "aborted"
            summary = f"{label} ({self._climb_to_minimum_clearance(reached)})"
        state = self._observation.get_robot_state()
        pos_str = (
            f"Position: ({state.position_x:.1f},{state.position_y:.1f},{state.position_z:.1f})m, "
            f"yaw={state.orientation_yaw:.0f}°, alt={state.position_z:.1f}m"
        )
        return ToolResult(
            outcome=outcome,
            message=". ".join(filter(None, [summary, clamp_note, speed_note, pos_str])),
        )

    def _motion_refusal(self) -> ToolResult | None:
        """Refuse movement unless the drone is known to be armed and not on the ground."""
        state = self._observation.get_robot_state()
        if state.armed is None:
            reason = "armed state unknown"
        elif not state.armed:
            reason = "disarmed"
        elif state.on_ground:
            reason = "on the ground"
        else:
            return None
        return ToolResult(
            outcome="failed", message=f"Not airborne ({reason}) — take off first"
        )

    def _hold_position(self, x: float, y: float, z: float, yaw_rad: float) -> None:
        """Command a hold setpoint, paced at the Speed limit. Idempotently engages OFFBOARD.

        Raises:
            RobotError: PX4 doesn't switch to OFFBOARD.
        """
        self._start_position_stream(x, y, z, yaw_rad, self._constraint_svc.max_speed)
        if self._observation.get_robot_state().flight_mode != "OFFBOARD":
            self._wait(_OFFBOARD_PRESTREAM_DELAY)
            self._ensure_offboard_and_armed()

    def stop_safely(self) -> None:
        """Switch to AUTO.LOITER if in OFFBOARD, then stop setpoint stream.

        Returns within a moment of a Link loss, also when the simulator's clock has stopped.
        """
        if self._observation.get_robot_state().flight_mode == "OFFBOARD":
            self._node.get_logger().info("Switching to AUTO.LOITER before stopping setpoints")
            self._set_mode("AUTO.LOITER", timeout=5.0)
            self._sleep(0.5, until_link_lost=True)
        self._stop_stream()

    # ── Internal navigation helpers ───────────────────────────────────────────

    def _ensure_offboard_and_armed(self) -> None:
        """Switch to OFFBOARD mode if not already there."""
        if self._observation.get_robot_state().flight_mode != "OFFBOARD":
            if not self._set_mode("OFFBOARD"):
                raise RobotError("Failed to switch to OFFBOARD mode")

    def _arrival_timeout(self, distance: float, speed: float | None) -> float:
        """Return the arrival wait for a move of distance metres flown at speed (None = unpaced).

        A paced move waits its flight time plus _PACED_SLACK_S, and never less than the
        command timeout; an unpaced move waits the command timeout.
        """
        if speed is None:
            return self._settings.action_command_timeout
        return max(self._settings.action_command_timeout, distance / speed + _PACED_SLACK_S)

    def _wait_for_arrival(
        self,
        x: float,
        y: float,
        z: float,
        tolerance: float,
        timeout: float,
        move_start: RobotState | None = None,
    ) -> tuple[Literal["arrived", "timeout", "breach"], RobotState]:
        """Poll the Observation node until within tolerance and slowed down, or timeout.

        The speed check keeps the next step from starting while the drone is still
        flying through the target: otherwise a following land() touches down past it.
        An unknown velocity counts as zero.

        Args:
            x: Target x, in metres.
            y: Target y, in metres.
            z: Target altitude, in metres.
            tolerance: Arrival distance to the target, in metres.
            timeout: Seconds of the robot clock to wait before giving up.
            move_start: The robot state read before the move was commanded; given, the
                minimum-clearance monitor ends the wait as "breach" when the measured height
                above ground drops below the minimum clearance. The monitor arms once a reading
                (from move_start on) is at or above the minimum clearance, so a move that starts
                below it can climb.

        Returns:
            How the wait ended and the last robot state read.
        """
        deadline = self._now() + timeout
        state = self._observation.get_robot_state()
        monitor_armed = move_start is not None and (
            move_start.height_above_ground is not None
            and not self._constraint_svc.is_breach(move_start.height_above_ground)
        )
        while self._now() < deadline:
            state = self._observation.get_robot_state()
            if move_start is not None and state.height_above_ground is not None:
                if not self._constraint_svc.is_breach(state.height_above_ground):
                    monitor_armed = True
                elif monitor_armed:
                    return "breach", state
            dist = math.sqrt(
                (state.position_x - x) ** 2
                + (state.position_y - y) ** 2
                + (state.position_z - z) ** 2
            )
            if dist <= tolerance and _speed(state) <= _ARRIVAL_MAX_SPEED:
                return "arrived", state
            self._wait(0.2)
        return "timeout", state

    def _wait_for_liftoff(self, z: float, timeout: float) -> bool:
        """Return True once PX4 reports the drone off the ground or its Altitude reaches z.

        Returns False after timeout robot seconds.
        """
        deadline = self._now() + timeout
        while True:
            state = self._observation.get_robot_state()
            if state.on_ground is False or state.position_z >= z:
                return True
            if self._now() >= deadline:
                return False
            self._wait(_LIFTOFF_POLL_S)

    def _climb_to_minimum_clearance(self, breach: RobotState) -> str:
        """Climb above the minimum clearance at the breach's x/y and heading.

        The setpoint is the constraint service's recovery altitude (minimum clearance plus a
        margin over the ground at the breach). The climb counts as done once the measured
        height above ground is back at or above the minimum clearance and the drone has slowed
        down, so the next step doesn't start while it still coasts from the interrupted move.

        Args:
            breach: The robot state whose height above ground breached the minimum clearance.

        Returns:
            The note for the aborted tool result, naming the breach and the climb.
        """
        assert breach.height_above_ground is not None  # a breach is a measured reading
        climb_z = self._constraint_svc.recovery_altitude(
            breach.position_z, breach.height_above_ground
        )
        self._hold_position(
            breach.position_x, breach.position_y, climb_z, math.radians(breach.orientation_yaw)
        )
        breached = (
            f"minimum clearance breached: height above ground "
            f"{breach.height_above_ground:.1f} m, below {self._constraint_svc.min_clearance:g} m"
        )
        climb = abs(climb_z - breach.position_z)
        deadline = self._now() + self._arrival_timeout(climb, self._constraint_svc.max_speed)
        while self._now() < deadline:
            state = self._observation.get_robot_state()
            height = state.height_above_ground
            cleared = height is not None and not self._constraint_svc.is_breach(height)
            if cleared and _speed(state) <= _ARRIVAL_MAX_SPEED:
                return (
                    f"{breached}; climbed back at altitude {state.position_z:.1f} m, "
                    f"height above ground {height:.1f} m"
                )
            self._wait(0.2)
        return f"{breached}; climb to altitude {climb_z:.1f} m timed out"

    # ── Setpoint streaming ────────────────────────────────────────────────────

    def _start_position_stream(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        speed: float | None,
        from_measured: bool = False,
    ) -> None:
        """Stream PoseStamped setpoints toward (x, y, z, yaw) at the stream rate.

        With a speed (m/s), each tick advances the published position from the last one toward
        the target by at most speed / stream rate along the straight line; a fresh stream, or
        any stream with from_measured, starts from the measured position. Without one, every
        tick publishes the target. Yaw is never paced.

        If the worker thread is already running, the new target is swapped in
        under the lock and picked up on the next tick — this avoids tearing
        down and rebuilding the thread on every yaw step inside rotate() /
        localize_object() loops.
        """
        with self._lock:
            self._stream_target = {"x": x, "y": y, "z": z, "yaw": yaw, "speed": speed}
            already_running = (
                self._stream_thread is not None and self._stream_thread.is_alive()
            )
            if from_measured or not already_running:
                state = self._observation.get_robot_state()
                self._stream_setpoint = (state.position_x, state.position_y, state.position_z)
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
        """Daemon thread: publish PoseStamped at action_setpoint_stream_rate Hz of the robot clock."""
        period = 1.0 / self._settings.action_setpoint_stream_rate
        while not self._stream_stop.is_set():
            tick = self._now()
            setpoint = None
            with self._lock:
                target = self._stream_target
                if target:
                    position = (target["x"], target["y"], target["z"])
                    if target["speed"] is not None:
                        position = _paced_step(
                            self._stream_setpoint, position, target["speed"] * period
                        )
                    self._stream_setpoint = position
                    setpoint = (*position, target["yaw"])
            if setpoint:
                self._publish_setpoint(*setpoint)
            self._sleep(tick + period - self._now(), self._stream_stop)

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
        """Switch PX4 to mode through MAVROS and wait until the Robot state reports it.

        Returns:
            True once the reported flight mode equals mode, False if the request is refused,
            the mode isn't reported within timeout seconds of the robot clock, or the link is
            lost while waiting (at once, also when the simulator's clock has stopped).
        """
        if not self._set_mode_client.wait_for_service(timeout_sec=timeout):
            self._node.get_logger().error("Set mode service unavailable")
            return False
        req = SetMode.Request()
        req.custom_mode = mode
        future = self._set_mode_client.call_async(req)
        deadline = self._now() + timeout
        while not future.done():
            if self._link_lost_while(f"setting mode {mode}"):
                return False
            if self._now() > deadline:
                self._node.get_logger().error("Set mode request timed out")
                return False
            self._sleep(0.01, until_link_lost=True)
        result = future.result()
        if not (result and result.mode_sent):
            self._node.get_logger().error(f"Failed to set mode to {mode}")
            return False
        # mode_sent only means MAVROS sent the request; PX4 confirms through its heartbeat.
        while self._observation.get_robot_state().flight_mode != mode:
            if self._link_lost_while(f"waiting for mode {mode}"):
                return False
            if self._now() > deadline:
                self._node.get_logger().error(f"PX4 did not report mode {mode} in time")
                return False
            self._sleep(0.05, until_link_lost=True)
        return True

    def _link_lost_while(self, action: str) -> bool:
        """Return True and log the action given up on a Link loss, else False."""
        if not self.link_lost():
            return False
        self._node.get_logger().error(f"Link to the flight controller lost while {action}")
        return True

    def _set_arm(self, arm: bool, timeout: float = 5.0) -> bool:
        """Call the MAVROS arming service and return True on success.

        Returns False on a refusal, after timeout seconds of the robot clock, or at once on a
        Link loss.
        """
        if not self._arming_client.wait_for_service(timeout_sec=timeout):
            self._node.get_logger().error("Arming service unavailable")
            return False
        req = CommandBool.Request()
        req.value = arm
        future = self._arming_client.call_async(req)
        deadline = self._now() + timeout
        while not future.done():
            if self._link_lost_while("arming" if arm else "disarming"):
                return False
            if self._now() > deadline:
                self._node.get_logger().error("Arming request timed out")
                return False
            self._sleep(0.01, until_link_lost=True)
        result = future.result()
        if result and result.success:
            self._node.get_logger().info("Armed" if arm else "Disarmed")
            return True
        self._node.get_logger().error("Arming command rejected")
        return False

    def _read_params(self, names: list[str]) -> dict[str, float]:
        """Read PX4 parameters through MAVROS, waiting for MAVROS to have pulled them.

        Raises:
            RobotError: A parameter is still unknown to MAVROS after _PARAM_TIMEOUT_S.
        """
        deadline = time.monotonic() + _PARAM_TIMEOUT_S
        while True:
            request = GetParameters.Request()
            request.names = names
            response = self._call_param_service(self._get_params_client, request)
            values = {
                name: value.double_value
                for name, value in zip(names, response.values)
                if value.type == ParameterType.PARAMETER_DOUBLE
            }
            missing = [name for name in names if name not in values]
            if not missing:
                return values
            if time.monotonic() > deadline:
                raise RobotError(
                    f"PX4 parameter {missing[0]} not available from MAVROS "
                    f"after {_PARAM_TIMEOUT_S:g} s"
                )
            time.sleep(_PARAM_POLL_S)

    def _write_params(self, values: dict[str, float]) -> None:
        """Write PX4 parameters through MAVROS, in the given order.

        Raises:
            RobotError: MAVROS reports a write as failed.
        """
        request = SetParameters.Request()
        request.parameters = [
            Parameter(
                name=name,
                value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=value),
            )
            for name, value in values.items()
        ]
        response = self._call_param_service(self._set_params_client, request)
        for (name, value), result in zip(values.items(), response.results):
            if not result.successful:
                raise RobotError(f"Writing PX4 parameter {name}={value:g} failed: {result.reason}")

    def _call_param_service(
        self, client: Client, request: GetParameters.Request | SetParameters.Request
    ) -> GetParameters.Response | SetParameters.Response:
        """Call a MAVROS parameter service and return its response.

        Raises:
            RobotError: The service is unavailable or doesn't answer within _PARAM_TIMEOUT_S.
        """
        if not client.wait_for_service(timeout_sec=_PARAM_TIMEOUT_S):
            raise RobotError("MAVROS parameter service unavailable")
        future = client.call_async(request)
        deadline = time.monotonic() + _PARAM_TIMEOUT_S
        while not future.done():
            if time.monotonic() > deadline:
                raise RobotError("MAVROS parameter request timed out")
            time.sleep(0.01)
        return future.result()
