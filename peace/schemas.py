"""
Pydantic data models for PEACE inter-node communication.

All models are serialized to JSON via model_dump_json() / model_validate_json()
"""

import time
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field, FiniteFloat, model_validator


class Object(BaseModel):
    """One object a detector found in a frame: label, confidence and pixel bounding box."""

    id: int = Field(..., description="Index of the object within its frame")
    label: str = Field(..., description="Label from the label vocabulary")
    bbox: list[int] = Field(
        ..., min_length=4, max_length=4, description="Bounding box [x1, y1, x2, y2] in pixels"
    )
    confidence: float = Field(..., description="Confidence in [0, 1]")


class LocalizedObject(Object):
    """An Object with its depth and position in the Local frame; both are None without depth."""

    depth_meters: Optional[float] = Field(
        default=None, description="Distance to object in metres (None if invalid)"
    )
    position_x: float | None = Field(
        default=None, description="Position x in the Local frame (metres); None without depth"
    )
    position_y: float | None = Field(
        default=None, description="Position y in the Local frame (metres); None without depth"
    )
    position_z: float | None = Field(
        default=None, description="Position z in the Local frame (metres); None without depth"
    )
    depth_valid: bool = Field(default=False, description="True when depth measurement is reliable")

    @model_validator(mode="after")
    def _depth_and_position_agree_with_depth_valid(self) -> "LocalizedObject":
        """Reject an object whose depth and position are not all set exactly when depth is valid."""
        values = (self.depth_meters, self.position_x, self.position_y, self.position_z)
        if any((value is None) == self.depth_valid for value in values):
            raise ValueError(
                "depth_valid=True needs depth_meters and position_x/y/z all set; "
                "depth_valid=False needs them all None"
            )
        return self


class Pose(BaseModel):
    """Drone pose used to localize a frame: position in the local ENU frame and orientation.

    The ZYX orientation rotates the forward-left-up body frame into ENU: heading about up,
    then pitch about the body's left axis (positive = nose down), then roll about its forward
    axis (positive = right side down).
    """

    x: float = Field(..., description="Position x in the local ENU frame (metres)")
    y: float = Field(..., description="Position y in the local ENU frame (metres)")
    z: float = Field(..., description="Position z in the local ENU frame (metres)")
    roll: float = Field(..., description="Roll in radians")
    pitch: float = Field(..., description="Pitch in radians")
    heading: float = Field(..., description="Yaw in radians")


class Scene(BaseModel):
    """What the Perception node perceived in one frame; the latest one is the Agent's live view."""

    timestamp: float = Field(..., description="Wall-clock time the frame was captured (seconds)")
    summary: str = Field(..., description="One-line summary, e.g. '2 object(s) with valid depth'")
    objects: list[LocalizedObject] = Field(..., description="Localized objects in the frame")
    camera_position_x: float | None = Field(
        default=None, description="Camera position x in the Local frame (metres)"
    )
    camera_position_y: float | None = Field(
        default=None, description="Camera position y in the Local frame (metres)"
    )
    camera_position_z: float | None = Field(
        default=None, description="Camera position z in the Local frame (metres)"
    )
    img_res: Optional[list[int]] = Field(
        default=None, description="Image resolution [width, height] in pixels"
    )


class RobotState(BaseModel):
    """Robot state — odometry, orientation, and operational status."""

    timestamp: float = Field(
        default=0.0, description="Wall-clock time the latest telemetry was received (seconds)"
    )
    position_x: float = Field(default=0.0, description="Position X in local ENU frame (metres)")
    position_y: float = Field(default=0.0, description="Position Y in local ENU frame (metres)")
    position_z: float = Field(default=0.0, description="Position Z in local ENU frame (metres)")

    velocity_x: Optional[float] = Field(default=None, description="Velocity X in local ENU frame (m/s)")
    velocity_y: Optional[float] = Field(default=None, description="Velocity Y in local ENU frame (m/s)")
    velocity_z: Optional[float] = Field(default=None, description="Velocity Z in local ENU frame (m/s)")

    orientation_roll: float = Field(default=0.0, description="Roll angle in degrees")
    orientation_pitch: float = Field(default=0.0, description="Pitch angle in degrees")
    orientation_yaw: float = Field(default=0.0, description="Yaw angle in degrees")

    flight_mode: Optional[str] = Field(default=None, description="Current flight/operational mode")
    armed: bool = Field(default=False, description="True when vehicle is armed")
    connected: bool = Field(default=False, description="True when vehicle is connected")
    on_ground: bool | None = Field(
        default=None,
        description="True when the flight controller reports the vehicle on the ground; "
        "None until it reports",
    )
    height_above_ground: float | None = Field(
        default=None,
        description="Distance straight down to the surface below (metres), from the downward "
        "rangefinder corrected by the tilt; None without a valid reading",
    )


class NoFlyZone(BaseModel):
    """A named, axis-aligned No-fly zone in the Local frame; it applies at every Altitude."""

    name: str = Field(..., min_length=1, description="Why the zone exists, e.g. 'private garden'")
    x: tuple[FiniteFloat, FiniteFloat] = Field(..., description="Lower and upper x bound (metres)")
    y: tuple[FiniteFloat, FiniteFloat] = Field(..., description="Lower and upper y bound (metres)")

    @model_validator(mode="after")
    def _lower_bounds_below_upper(self) -> "NoFlyZone":
        """Reject a zone whose lower bound is not below its upper bound on either axis."""
        for axis, (lower, upper) in (("x", self.x), ("y", self.y)):
            if lower >= upper:
                raise ValueError(
                    f"{axis} lower bound must be below the upper bound, got [{lower:g}, {upper:g}]"
                )
        return self

    def contains(self, x: float, y: float) -> bool:
        """Return True if (x, y) lies inside the zone or on its boundary."""
        return self.x[0] <= x <= self.x[1] and self.y[0] <= y <= self.y[1]

    def intersects(self, start: tuple[float, float], end: tuple[float, float]) -> bool:
        """Return True if the segment from start to end touches the zone (boundary included)."""
        # Liang-Barsky: clip the segment parameter t in [0, 1] against each axis slab.
        t_enter, t_exit = 0.0, 1.0
        for p0, p1, (lower, upper) in ((start[0], end[0], self.x), (start[1], end[1], self.y)):
            delta = p1 - p0
            if delta == 0.0:
                if not lower <= p0 <= upper:
                    return False
                continue
            t_lower, t_upper = sorted(((lower - p0) / delta, (upper - p0) / delta))
            t_enter, t_exit = max(t_enter, t_lower), min(t_exit, t_upper)
            if t_enter > t_exit:
                return False
        return True

    def describe(self) -> str:
        """Return the quoted name and the x/y bounds in metres, as refusals show them."""
        return (
            f"'{self.name}' (x {self.x[0]:g} to {self.x[1]:g} m, "
            f"y {self.y[0]:g} to {self.y[1]:g} m)"
        )


class ToolCall(BaseModel):
    """A single tool invocation in a mission plan."""

    tool: str
    args: dict = Field(default_factory=dict)
    reasoning: str = ""


class MissionPlan(BaseModel):
    """Mission plan generated by the agent."""

    timestamp: float = Field(
        default_factory=time.time, description="Plan creation timestamp (seconds)"
    )
    plan_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()), description="Unique plan identifier"
    )
    steps: list[ToolCall] = Field(..., description="Ordered tool calls to execute")
    reasoning: str = Field(..., description="Step-by-step thinking that led to this plan")
    user_query: Optional[str] = Field(default=None, description="Original user query")
    safety_checks: list[str] = Field(..., description="Safety constraints to enforce")


ToolOutcome = Literal["succeeded", "failed", "aborted"]


class ToolResult(BaseModel):
    """How one tool call ended, and the message the agent reads."""

    outcome: ToolOutcome = Field(
        ...,
        description=(
            "succeeded; failed (could not do it, or refused before commanding anything); "
            "aborted (stopped by a safety rule or the operator while it ran)"
        ),
    )
    message: str = Field(..., description="What happened, in words the language model reads")


MissionState = Literal["planning", "executing", "completed", "failed", "aborted"]
TERMINAL_MISSION_STATES: frozenset[MissionState] = frozenset({"completed", "failed", "aborted"})


class ExecutedStep(BaseModel):
    """One tool call the agent executed, with its result and the plan it came from."""

    tool: str
    args: dict = Field(default_factory=dict)
    outcome: ToolOutcome = Field(..., description="The tool result's outcome")
    result: str = Field(..., description="The tool result's message")
    reasoning: str = ""
    plan_id: str


class Mission(BaseModel):
    """One mission query from acceptance to a terminal state, across every replan."""

    mission_id: str = Field(..., description="Fixed when the mission starts; kept across replans")
    query: str
    state: MissionState
    message: str = ""
    reasoning: str = Field(default="", description="Reasoning of the current plan")
    plan_id: str = Field(default="", description="Id of the current plan")
    planned_steps: list[str] = Field(
        default_factory=list, description="Human-readable summaries of the current plan's steps"
    )
    current_step: int = Field(default=0, description="1-based index of the running step, 0 before")
    total_steps: int = Field(default=0, description="Number of steps in the current plan")
    executed_steps: list[ExecutedStep] = Field(
        default_factory=list, description="Every executed step, across all plans"
    )
    replan_count: int = 0
    started_at: float = Field(..., description="Wall-clock start time (seconds)")
    ended_at: float | None = Field(
        default=None, description="Wall-clock time the mission reached a terminal state"
    )


class ExecutionStatus(BaseModel):
    """Execution status of a mission plan."""

    timestamp: float
    mission_id: str
    current_waypoint_index: int
    total_waypoints: int
    position_error: float = Field(..., description="Current distance from target (metres)")
    message: str
    state: str = Field(
        ...,
        description="One of: idle, executing, paused, completed, aborted, failed",
    )
    reasoning: str = Field(default="", description="Planner reasoning for the current mission")
    steps: list[str] = Field(
        default_factory=list,
        description="Human-readable summaries of the current plan's steps",
    )
