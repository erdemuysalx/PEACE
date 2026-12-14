"""Constraint enforcement service — validates positions, altitude limits and landings.

Currently enforces safety constraints (geofence, altitude bounds, landing site and
keep-out). Designed as
the central entry point for additional constraint classes (mission, regulatory,
operational) as PEACE evolves.
"""

import math

from peace.exceptions import SafetyViolationError

LANDING_SITE_TOLERANCE: float = 0.5  # m, horizontal distance to the requested landing spot
LANDING_KEEP_OUT: float = 3.0  # m, horizontal distance from the landing spot to any object


class ConstraintEnforcementService:
    """
    Validates and clamps positions against configurable constraint limits.

    Raises SafetyViolationError for hard violations (position out of geofence).
    Provides clamp_altitude() for soft violations (altitude adjustments).
    """

    def __init__(
        self,
        min_altitude: float,
        max_altitude: float,
        horizontal_limit: float,
    ) -> None:
        """Store altitude and horizontal geofence constraint bounds from settings."""
        self.min_altitude = min_altitude
        self.max_altitude = max_altitude
        self.horizontal_limit = horizontal_limit

    def validate_position(self, x: float, y: float, z: float) -> None:
        """
        Raise SafetyViolationError if (x, y) violates the horizontal geofence.

        Altitude is treated as a soft constraint: callers must run the value
        through clamp_altitude() before validate_position(), so the altitude
        bounds are not re-checked here.
        """
        if abs(x) > self.horizontal_limit or abs(y) > self.horizontal_limit:
            raise SafetyViolationError(
                f"Position ({x:.1f}, {y:.1f}) exceeds "
                f"±{self.horizontal_limit}m geofence limit"
            )

    def clamp_altitude(self, z: float) -> float:
        """Return altitude clamped to the safe range."""
        return max(self.min_altitude, min(self.max_altitude, z))

    def validate_landing(
        self,
        requested: tuple[float, float] | None,
        position: tuple[float, float],
        objects: list[dict],
    ) -> None:
        """Check a landing that would start now.

        The landing spot is the requested spot, or the drone's position without one.

        Args:
            requested: The (x, y) the landing was asked for, or None for "here".
            position: The drone's current (x, y).
            objects: World-model objects (`world_x`, `world_y`, `depth_valid`); objects
                without valid depth have no position and are ignored.

        Raises:
            SafetyViolationError: The drone is more than LANDING_SITE_TOLERANCE from the
                requested spot, or an object is closer than LANDING_KEEP_OUT to the landing spot.
        """
        if requested is not None:
            off = math.hypot(position[0] - requested[0], position[1] - requested[1])
            if off > LANDING_SITE_TOLERANCE:
                raise SafetyViolationError(
                    f"Landing site tolerance violated: the drone is {off:.1f} m from the "
                    f"requested spot ({requested[0]:.1f}, {requested[1]:.1f}); "
                    f"at most {LANDING_SITE_TOLERANCE:g} m allowed"
                )
        x, y = requested if requested is not None else position
        positioned = [o for o in objects if o.get("depth_valid")]
        if not positioned:
            return
        nearest = min(positioned, key=lambda o: math.hypot(o["world_x"] - x, o["world_y"] - y))
        distance = math.hypot(nearest["world_x"] - x, nearest["world_y"] - y)
        if distance < LANDING_KEEP_OUT:
            raise SafetyViolationError(
                f"Landing keep-out violated: '{nearest['label']}' at "
                f"({nearest['world_x']:.1f}, {nearest['world_y']:.1f}) is {distance:.1f} m from "
                f"the landing spot ({x:.1f}, {y:.1f}); at least {LANDING_KEEP_OUT:g} m required"
            )
