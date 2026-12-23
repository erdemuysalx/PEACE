"""Generic RobotTools abstraction — the base contract every platform-specific tool set extends.

Defines the platform-agnostic motion primitives an agent can call
(forward/back/left/right/rotate/waypoint/navigate_to_object/localize_object) plus
the @tool registry used by execute() to dispatch ToolCall steps. Every tool returns a
ToolResult: a Tool outcome plus the message the agent reads. Subclasses
(UAVTools, future MobileRobotTools, ...) implement the actuation backend by
providing _navigate_to_waypoint, _hold_position, and stop_safely.
"""

from __future__ import annotations

import inspect
import logging
import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

from peace.exceptions import LinkLost, SafetyViolationError, ToolInterrupted
from peace.nodes.observation import ObservationNode
from peace.perception.vocabulary import LABEL_VOCABULARY, normalize_label
from peace.schemas import ToolResult

logger = logging.getLogger(__name__)

# Default timing/step constants for the generic primitives.
# Subclasses may override these as class attributes if their actuation
# stack requires different pacing.
_SCAN_SETTLE_TIME: float = 1.5  # seconds to settle at each yaw step
_LOCALIZE_STEPS: int = 36  # 360° / 10° per step — fine scan for object localisation
_ROTATE_STEP_DEG: float = 30.0  # max yaw delta per intermediate setpoint during rotate()

_MAX_SCENE_AGE_S: float = 5.0  # oldest Scene (s since capture) navigate_to_object uses
_CLOCK_POLL_S: float = 0.01  # wall-time granularity of a sleep on the robot clock

# Below or at 0 these turn a move around (dist), fly past its object (stop_distance) or
# never arrive (tolerance).
_POSITIVE_ARGUMENTS: frozenset[str] = frozenset({"dist", "stop_distance", "tolerance"})

# Dry-run mode commands nothing; it reports success so a mission runs end to end.
CONTROL_DISABLED = ToolResult(
    outcome="succeeded", message="Control disabled (ACTION_ENABLE_CONTROL=False)"
)

# Without a flight-controller link no command reaches the robot, so replanning cannot help.
NO_LINK = ToolResult(
    outcome="aborted", message="No link to the flight controller — cannot command the robot"
)


def tool(fn: Callable) -> Callable:
    """Mark a method as callable by the language model.

    Tagged methods are merged into the owning class's ``_tools`` registry by
    ``RobotTools.__init_subclass__`` (and by the module-level collection pass for
    ``RobotTools`` itself), so subclasses inherit parent tools and add their own
    without manual bookkeeping.
    """
    fn._is_tool = True  # type: ignore[attr-defined]
    return fn


def _vocabulary_error(label: str) -> ToolResult | None:
    """Return the failed result for a normalised label outside the label vocabulary, else None."""
    if label in LABEL_VOCABULARY:
        return None
    return ToolResult(outcome="failed", message=f"'{label}' is not in the label vocabulary")


def _number_reason(name: str, value: object) -> str | None:
    """Return why a numeric argument is out of range, or None if it is fine or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # an int beyond the float range, as a JSON integer literal can be
        number = math.inf
    if not math.isfinite(number):
        return f"'{name}' must be a finite number, got {value}"
    if name in _POSITIVE_ARGUMENTS and value <= 0:
        return f"'{name}' must be above 0, got {value}"
    return None


def _collect_tools(cls: type) -> dict[str, Callable]:
    """Walk the MRO and collect every method tagged with ``@tool``.

    Subclass entries override parent entries with the same name (standard MRO
    semantics), so a platform can specialise a generic primitive if needed.
    """
    merged: dict[str, Callable] = {}
    for base in reversed(cls.__mro__):
        for name, attr in vars(base).items():
            if callable(attr) and getattr(attr, "_is_tool", False):
                merged[name] = attr
    return merged


class RobotTools(ABC):
    """Abstract base for platform-specific tool sets exposed to an agent.

    Concrete subclasses (e.g. ``UAVTools``) own the actuation backend and
    register additional ``@tool`` methods for capabilities unique to their
    platform (arming, takeoff, vertical motion, gripper, ...).
    """

    _tools: ClassVar[dict[str, Callable]] = {}

    # Defaults — subclasses can override as class attributes.
    SCAN_SETTLE_TIME: ClassVar[float] = _SCAN_SETTLE_TIME
    LOCALIZE_STEPS: ClassVar[int] = _LOCALIZE_STEPS
    ROTATE_STEP_DEG: ClassVar[float] = _ROTATE_STEP_DEG

    def __init__(
        self,
        node,
        observation: ObservationNode,
        constraint_svc,
        settings,
    ) -> None:
        """Inject the ROS node, the Observation node and services; subclasses add the backend."""
        self._node = node
        self._observation = observation
        self._constraint_svc = constraint_svc
        self._settings = settings
        self._interrupted = threading.Event()

    def __init_subclass__(cls, **kwargs) -> None:
        """Merge inherited and freshly-decorated @tool methods into cls._tools."""
        super().__init_subclass__(**kwargs)
        cls._tools = _collect_tools(cls)

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def execute(self, tool_name: str, arguments: dict) -> ToolResult:
        """Dispatch a language model ToolCall by name with the given keyword arguments.

        Returns:
            The tool's result; an interruption becomes an aborted result, and an unknown
            tool, bad arguments (see `check_call`) or an exception inside the tool a failed
            one. On a Link loss (see `link_lost`) the tool aborts with NO_LINK: before it
            starts, without commanding anything; at its next wait; or when it ends
            unsuccessfully with the link lost.
        """
        if error := self.check_call(tool_name, arguments):
            result = ToolResult(outcome="failed", message=error)
        elif self.link_lost():
            return NO_LINK
        else:
            try:
                result = self._tools[tool_name](self, **arguments)
            except ToolInterrupted:
                return ToolResult(
                    outcome="aborted",
                    message=f"Interrupted: '{tool_name}' stopped before completion",
                )
            except LinkLost:
                return NO_LINK
            except Exception as e:
                logger.exception(f"Tool '{tool_name}' raised")
                result = ToolResult(
                    outcome="failed",
                    message=f"'{tool_name}' raised {type(e).__name__}: {e}",
                )
        # A link lost before the tool's first wait shows up as a refused command (e.g. a mode
        # switch never confirmed), and whatever went wrong, no plan can be flown without it.
        if result.outcome != "succeeded" and self.link_lost():
            return NO_LINK
        return result

    @classmethod
    def check_call(cls, tool_name: str, arguments: dict) -> str | None:
        """Check a call against the tool set without running it.

        Returns:
            None when the tool exists, the arguments bind to its signature, every number is
            finite and `dist`, `stop_distance` and `tolerance` are above 0, else why not:
            `Unknown tool '<name>'` or `Bad arguments for '<name>': <reasons>`.
        """
        fn = cls._tools.get(tool_name)
        if fn is None:
            return f"Unknown tool '{tool_name}'"
        try:
            # None stands in for self: the registry holds unbound functions.
            inspect.signature(fn).bind(None, **arguments)
        except TypeError as e:
            return f"Bad arguments for '{tool_name}': {e}"
        reasons = [
            reason for name, value in arguments.items() if (reason := _number_reason(name, value))
        ]
        if reasons:
            return f"Bad arguments for '{tool_name}': {'; '.join(reasons)}"
        return None

    def link_lost(self) -> bool:
        """Return True on a Link loss while control is enabled; a dry run never loses it."""
        return (
            self._settings.action_enable_control
            and not self._observation.get_robot_state().connected
        )

    @classmethod
    def tool_names(cls) -> list[str]:
        """Names of every tool the language model can call on this robot (including inherited)."""
        return list(cls._tools.keys())

    # ── Interruption ──────────────────────────────────────────────────────────

    def interrupt(self) -> None:
        """Make the running tool, and every later one, return "Interrupted" at its next wait."""
        self._interrupted.set()

    def clear_interrupt(self) -> None:
        """Let tools run to completion again."""
        self._interrupted.clear()

    def _wait(self, seconds: float) -> None:
        """Sleep for seconds of the robot clock inside a tool.

        Raises:
            ToolInterrupted: As soon as `interrupt` is called, or at once if it already was.
            LinkLost: As soon as the link is lost, or at once if it already is.
        """
        if self._sleep(seconds, self._interrupted, until_link_lost=True):
            if self._interrupted.is_set():
                raise ToolInterrupted
            raise LinkLost

    # ── Robot clock ───────────────────────────────────────────────────────────

    def _now(self) -> float:
        """Return the robot clock in seconds: the node's ROS clock (sim time in SITL)."""
        return self._node.get_clock().now().nanoseconds / 1e9

    def _sleep(
        self,
        seconds: float,
        stop: threading.Event | None = None,
        until_link_lost: bool = False,
    ) -> bool:
        """Sleep for seconds of the robot clock, ending early once stop is set.

        With until_link_lost, it also ends early on a Link loss (see `link_lost`), which is
        how a frozen simulator, whose clock never reaches the deadline, ends the sleep.

        Returns:
            True if stop was set, or the link lost, before the time ran out (at once if it
            already was).
        """
        if stop is None:
            stop = threading.Event()
        deadline = self._now() + seconds
        while not stop.is_set():
            if until_link_lost and self.link_lost():
                return True
            remaining = deadline - self._now()
            if remaining <= 0.0:
                return False
            stop.wait(min(remaining, _CLOCK_POLL_S))
        return True

    # ── Shared helpers for tools ──────────────────────────────────────────────

    def _clamp_altitude(self, z: float) -> tuple[float, str]:
        """Clamp a target altitude to the minimum clearance and the ceiling, from the live state.

        Returns:
            The clamped altitude and a note naming the clamp and its limit for the tool's
            message, or an empty note when z was within the limits.

        Raises:
            SafetyViolationError: z is a descent while the height above ground is unknown.
        """
        state = self._observation.get_robot_state()
        clamped, limit = self._constraint_svc.clamp_altitude(
            z, state.position_z, state.height_above_ground
        )
        if not limit:
            return z, ""
        return clamped, f"Altitude clamped to {clamped:.1f} m (requested {z:.1f} m) by the {limit}"

    def _clamp_speed(self, speed: float | None) -> tuple[float | None, str]:
        """Cap a requested move speed by the Speed limit.

        Returns:
            The speed the move flies at in m/s (None = unpaced) and a note naming the clamp
            for the tool's message, or an empty note when the request was within the limit.

        Raises:
            SafetyViolationError: speed is 0 or less.
        """
        clamped, limit = self._constraint_svc.clamp_speed(speed)
        if not limit:
            return clamped, ""
        return clamped, (
            f"Speed clamped to {clamped:.1f} m/s (requested {speed:.1f} m/s) by the {limit}"
        )

    def _motion_refusal(self) -> ToolResult | None:
        """Return the failed result a movement tool gives when the robot can't move now, else None.

        The generic robot can always move; a platform overrides this (a UAV on the ground).
        """
        return None

    def _hold_measured_position(self) -> None:
        """Replace the setpoint with the measured position and heading, so the robot stops."""
        state = self._observation.get_robot_state()
        self._hold_position(
            state.position_x,
            state.position_y,
            state.position_z,
            math.radians(state.orientation_yaw),
        )

    # ── Generic motion primitives (concrete; expressed via abstract hooks) ────

    @tool
    def forward(self, dist: float = 0.5, speed: float | None = None) -> ToolResult:
        """Move forward dist metres relative to current body heading.

        speed is in m/s (None = fastest allowed).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        dx = math.cos(yaw_rad) * dist
        dy = math.sin(yaw_rad) * dist
        tx, ty, tz = state.position_x + dx, state.position_y + dy, state.position_z
        return self._navigate_to_waypoint(
            tx, ty, tz, yaw_rad, tolerance=0.3, label=f"Moved forward {dist}m", speed=speed
        )

    @tool
    def backward(self, dist: float = 0.5, speed: float | None = None) -> ToolResult:
        """Move backward dist metres relative to current body heading.

        speed is in m/s (None = fastest allowed).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        dx = math.cos(yaw_rad) * (-dist)
        dy = math.sin(yaw_rad) * (-dist)
        tx, ty, tz = state.position_x + dx, state.position_y + dy, state.position_z
        return self._navigate_to_waypoint(
            tx, ty, tz, yaw_rad, tolerance=0.3, label=f"Moved backward {dist}m", speed=speed
        )

    @tool
    def left(self, dist: float = 0.5, speed: float | None = None) -> ToolResult:
        """Move left dist metres relative to current body heading.

        speed is in m/s (None = fastest allowed).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        dx = -math.sin(yaw_rad) * dist
        dy = math.cos(yaw_rad) * dist
        tx, ty, tz = state.position_x + dx, state.position_y + dy, state.position_z
        return self._navigate_to_waypoint(
            tx, ty, tz, yaw_rad, tolerance=0.3, label=f"Moved left {dist}m", speed=speed
        )

    @tool
    def right(self, dist: float = 0.5, speed: float | None = None) -> ToolResult:
        """Move right dist metres relative to current body heading.

        speed is in m/s (None = fastest allowed).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        yaw_rad = math.radians(state.orientation_yaw)
        dx = math.sin(yaw_rad) * dist
        dy = -math.cos(yaw_rad) * dist
        tx, ty, tz = state.position_x + dx, state.position_y + dy, state.position_z
        return self._navigate_to_waypoint(
            tx, ty, tz, yaw_rad, tolerance=0.3, label=f"Moved right {dist}m", speed=speed
        )

    @tool
    def rotate(self, degrees: float) -> ToolResult:
        """Rotate by degrees relative to current heading (positive = counter-clockwise in ENU)."""
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        start_yaw_deg = state.orientation_yaw
        pos_x, pos_y, pos_z = state.position_x, state.position_y, state.position_z

        # Slice the rotation into intermediate setpoints no larger than ROTATE_STEP_DEG
        # so the low-level controller tracks smoothly instead of slewing in one jump.
        self._hold_position(pos_x, pos_y, pos_z, math.radians(start_yaw_deg))
        num_steps = max(1, math.ceil(abs(degrees) / self.ROTATE_STEP_DEG))
        step_deg = degrees / num_steps
        for i in range(1, num_steps + 1):
            yaw_deg = start_yaw_deg + i * step_deg
            self._hold_position(pos_x, pos_y, pos_z, math.radians(yaw_deg))
            self._wait(self.SCAN_SETTLE_TIME)

        state_after = self._observation.get_robot_state()
        return ToolResult(
            outcome="succeeded",
            message=f"Rotated {degrees:+.0f}°. Yaw={state_after.orientation_yaw:.0f}°",
        )

    @tool
    def waypoint(
        self,
        x: float,
        y: float,
        z: float | None = None,
        yaw: float | None = None,
        tolerance: float = 0.5,
        speed: float | None = None,
    ) -> ToolResult:
        """Fly/drive to an absolute ENU position (z=None keeps the current altitude).

        speed is in m/s (None = fastest allowed).
        """
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        if z is None:
            z = state.position_z
        yaw_rad = math.radians(yaw) if yaw is not None else math.radians(state.orientation_yaw)
        return self._navigate_to_waypoint(
            x,
            y,
            z,
            yaw_rad,
            tolerance=tolerance,
            label=f"Moved to waypoint ({x:.1f},{y:.1f},{z:.1f})m",
            speed=speed,
        )

    @tool
    def navigate_to_object(
        self,
        label: str,
        stop_distance: float = 2.0,
        z: float | None = None,
        tolerance: float = 0.5,
        speed: float | None = None,
    ) -> ToolResult:
        """Move toward a detected object and stop stop_distance metres short.

        speed is in m/s (None = fastest allowed).
        """
        label = normalize_label(label)
        if error := _vocabulary_error(label):
            return error
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        scene = self._observation.get_scene()
        target = next((o for o in scene.objects if o.label == label and o.depth_valid), None)
        if target is None:
            return ToolResult(
                outcome="failed", message=f"Object '{label}' not found or depth invalid"
            )
        age = self._now() - scene.timestamp
        if age > _MAX_SCENE_AGE_S:
            return ToolResult(
                outcome="failed",
                message=(
                    f"Object '{label}' was last seen {age:.1f} s ago (limit {_MAX_SCENE_AGE_S:g} s)"
                ),
            )

        obj_x, obj_y = target.position_x, target.position_y
        alt = z if z is not None else state.position_z
        dx, dy = obj_x - state.position_x, obj_y - state.position_y
        dist = math.sqrt(dx * dx + dy * dy)

        if dist <= stop_distance:
            self._node.get_logger().info(
                f"Already within {stop_distance}m of '{label}', skipping approach"
            )
            return ToolResult(
                outcome="succeeded", message=f"Already within {stop_distance}m of '{label}'"
            )

        scale = (dist - stop_distance) / dist
        ap_x = state.position_x + dx * scale
        ap_y = state.position_y + dy * scale
        approach_yaw = math.atan2(dy, dx)

        self._node.get_logger().info(
            f"Approaching '{label}': stopping {stop_distance}m short at ({ap_x:.1f},{ap_y:.1f})"
        )
        result = self._navigate_to_waypoint(
            ap_x,
            ap_y,
            alt,
            approach_yaw,
            tolerance=tolerance,
            label=f"Approached '{label}' to {stop_distance}m",
            speed=speed,
        )

        objects_after = self._observation.get_scene().objects
        still_visible = any(o.label == label for o in objects_after)
        if still_visible:
            self._node.get_logger().info(f"'{label}' confirmed visible at approach position")
        else:
            self._node.get_logger().warning(f"'{label}' no longer visible after approach")
        return result

    @tool
    def localize_object(
        self,
        label: str,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
    ) -> ToolResult:
        """Rotate in fine yaw steps until an object with this label appears in the latest Scene.

        A given x, y or z is first flown to like a waypoint (checks, arrival wait, timeout,
        Minimum clearance monitor); the scan starts only once there, and a move that doesn't
        succeed is returned as the result.
        """
        label = normalize_label(label)
        if error := _vocabulary_error(label):
            return error
        if not self._settings.action_enable_control:
            return CONTROL_DISABLED
        if refusal := self._motion_refusal():
            return refusal
        state = self._observation.get_robot_state()
        hold_x = x if x is not None else state.position_x
        hold_y = y if y is not None else state.position_y
        hold_z = z if z is not None else state.position_z
        start_yaw_deg = state.orientation_yaw
        clamp_note = ""
        if x is not None or y is not None or z is not None:
            try:
                hold_z, clamp_note = self._clamp_altitude(hold_z)
            except SafetyViolationError as e:
                return ToolResult(outcome="failed", message=f"Safety violation — {e}")
            moved = self._navigate_to_waypoint(
                hold_x,
                hold_y,
                hold_z,
                math.radians(start_yaw_deg),
                tolerance=0.5,
                label=f"Moved to scan position ({hold_x:.1f},{hold_y:.1f},{hold_z:.1f})m",
                speed=None,
            )
            if moved.outcome != "succeeded":
                return moved
        step_deg = 360.0 / self.LOCALIZE_STEPS

        self._node.get_logger().info(
            f"Localising '{label}' ({self.LOCALIZE_STEPS} steps, {step_deg:.1f}° each)"
        )

        # Prime the stream at start_yaw so OFFBOARD engages before the first
        # rotation step; the loop then yaws away from start_yaw on every tick.
        self._hold_position(hold_x, hold_y, hold_z, math.radians(start_yaw_deg))

        for i in range(1, self.LOCALIZE_STEPS + 1):
            yaw_deg = start_yaw_deg + i * step_deg
            yaw_rad = math.radians(yaw_deg)
            self._hold_position(hold_x, hold_y, hold_z, yaw_rad)
            self._wait(self.SCAN_SETTLE_TIME)

            objects = self._observation.get_scene().objects
            self._node.get_logger().info(
                f"Localise step {i}/{self.LOCALIZE_STEPS}: yaw={yaw_deg:.1f}°, "
                f"objects: {[o.label for o in objects]}"
            )
            matches = [o for o in objects if o.label == label]
            found = next((o for o in matches if o.depth_valid), matches[0] if matches else None)
            if found is None:
                continue
            if not found.depth_valid:
                # In view but without a position: keep facing it at this scan heading.
                self._node.get_logger().info(
                    f"Found '{label}' without a position at scan yaw={yaw_deg:.1f}°"
                )
                message = f"Found '{label}' (position uncertain)"
            else:
                bearing_rad = math.atan2(found.position_y - hold_y, found.position_x - hold_x)
                bearing_deg = math.degrees(bearing_rad)
                self._node.get_logger().info(
                    f"Found '{label}' at scan yaw={yaw_deg:.1f}°, "
                    f"position=({found.position_x:.1f},{found.position_y:.1f}), "
                    f"rotating to bearing={bearing_deg:.1f}°"
                )
                self._hold_position(hold_x, hold_y, hold_z, bearing_rad)
                self._wait(self.SCAN_SETTLE_TIME)
                message = f"Found '{label}' at yaw={bearing_deg:.1f}°"
            return ToolResult(
                outcome="succeeded", message=". ".join(filter(None, [message, clamp_note]))
            )

        self._node.get_logger().warning(f"'{label}' not found after full 360° scan")
        self._hold_measured_position()
        return ToolResult(outcome="failed", message=f"'{label}' not found after full 360° scan")

    # ── Abstract — actuation backend; subclass implements ────────────────────

    @abstractmethod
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
        """Drive the platform to (x, y, z, yaw) and block until arrival or timeout.

        The altitude is clamped to the minimum clearance and the ceiling, and the speed (m/s,
        None = fastest allowed) to the Speed limit, each clamp named in the message; then the
        position is checked against the geofence. A descent while the height above ground is
        unknown, or a speed of 0 or less, fails without moving. With a speed or a Speed limit
        the commanded position advances toward the target at that speed, and the arrival wait
        grows with the move's distance divided by its speed. On a timeout the platform holds
        at its measured position and heading, and the result is failed. A measured height
        above ground below the minimum clearance during the move stops it, climbs back to
        the minimum clearance at the current x/y, and the result is aborted.
        """

    @abstractmethod
    def _hold_position(self, x: float, y: float, z: float, yaw_rad: float) -> None:
        """Command the platform to maintain (x, y, z, yaw), moving there at most at the Speed limit.

        Idempotent.

        Raises:
            RobotError: The platform can't be put under position control.
        """

    @abstractmethod
    def stop_safely(self) -> None:
        """Bring the platform to a safe halt (loiter, brake, etc.) and stop control output."""


# Ensure RobotTools itself has its own decorated methods registered, even though
# __init_subclass__ only fires for subclasses.
RobotTools._tools = _collect_tools(RobotTools)
