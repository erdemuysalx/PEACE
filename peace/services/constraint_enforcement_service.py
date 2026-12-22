"""Constraint enforcement service — validates positions, altitude, speed and landings.

Currently enforces safety constraints (geofences: horizontal limit and No-fly zones;
minimum clearance and ceiling; Speed limit; landing site and keep-out). Designed as
the central entry point for additional constraint classes (mission, regulatory,
operational) as PEACE evolves.
"""

import math
from collections.abc import Sequence

from peace.exceptions import SafetyViolationError
from peace.schemas import LocalizedObject, NoFlyZone

LANDING_SITE_TOLERANCE: float = 0.5  # m, horizontal distance to the requested landing spot
LANDING_KEEP_OUT: float = 3.0  # m, horizontal distance from the landing spot to any object
DESCENT_TOLERANCE: float = 0.1  # m; a target this little below the altitude counts as level
CLEARANCE_MARGIN: float = 0.2  # m above the minimum clearance for raised targets and climbs


class ConstraintEnforcementService:
    """
    Validates and clamps positions against configurable constraint limits.

    Raises SafetyViolationError for hard violations (position out of geofence, a descent
    without a height above ground). Provides clamp_altitude() and clamp_speed() for soft
    violations (altitude and speed adjustments). The minimum clearance applies to the height
    above ground, the ceiling to both the altitude and the height above ground.
    """

    def __init__(
        self,
        min_clearance: float,
        max_altitude: float,
        horizontal_limit: float,
        no_fly_zones: Sequence[NoFlyZone],
        max_speed: float | None,
    ) -> None:
        """Store the minimum clearance, the ceiling, the Geofences and the Speed limit."""
        self.min_clearance = min_clearance
        self.max_altitude = max_altitude
        self.horizontal_limit = horizontal_limit
        self.no_fly_zones = list(no_fly_zones)
        self.max_speed = max_speed

    def validate_position(self, x: float, y: float, z: float, current: tuple[float, float]) -> None:
        """
        Raise SafetyViolationError if the target (x, y) or the path to it violates a Geofence.

        The Geofences are the horizontal limit and every No-fly zone. A target on a zone's
        boundary counts as inside, and so does a straight path from `current` to the target
        that touches the zone, at every altitude. A path that starts inside a zone is checked
        on its target only, so the drone can leave a zone it was placed in.

        Altitude is treated as a soft constraint: callers must run the value
        through clamp_altitude() before validate_position(), so the minimum
        clearance and the ceiling are not re-checked here.

        Args:
            x: Target x in the Local frame, in metres.
            y: Target y in the Local frame, in metres.
            z: Target altitude, in metres (already clamped).
            current: The drone's current horizontal position (x, y), where the path starts.

        Raises:
            SafetyViolationError: The target is outside the horizontal limit or inside a
                No-fly zone, or the path crosses a No-fly zone.
        """
        if abs(x) > self.horizontal_limit or abs(y) > self.horizontal_limit:
            raise SafetyViolationError(
                f"Position ({x:.1f}, {y:.1f}) exceeds "
                f"±{self.horizontal_limit}m geofence limit"
            )
        if zone := self._zone_containing(x, y):
            raise SafetyViolationError(
                f"No-fly zone violated: target ({x:.1f}, {y:.1f}) is inside {zone.describe()}"
            )
        # A second pass, so a target inside any zone is reported before a path through another.
        for zone in self.no_fly_zones:
            if not zone.contains(*current) and zone.intersects(current, (x, y)):
                raise SafetyViolationError(
                    f"No-fly zone violated: path from ({current[0]:.1f}, {current[1]:.1f}) "
                    f"to ({x:.1f}, {y:.1f}) crosses {zone.describe()}"
                )

    def _zone_containing(self, x: float, y: float) -> NoFlyZone | None:
        """Return the first No-fly zone that contains (x, y), boundary included, or None."""
        return next((zone for zone in self.no_fly_zones if zone.contains(x, y)), None)

    def require_height_above_ground(self, height_above_ground: float | None, action: str) -> None:
        """Refuse a descent while the height above ground is unknown.

        Args:
            height_above_ground: The drone's current height above ground, None if unknown.
            action: The refused action, for the message (e.g. "descending from 5.0 m to 3.0 m").

        Raises:
            SafetyViolationError: height_above_ground is None.
        """
        if height_above_ground is None:
            raise SafetyViolationError(f"Height above ground unknown: {action} is refused")

    def clamp_altitude(
        self, z: float, altitude: float, height_above_ground: float | None
    ) -> tuple[float, str]:
        """Clamp a target altitude to the minimum clearance and the stricter ceiling.

        The ground under the target is assumed as high as the ground under the drone now
        (altitude minus height above ground). Targets less than CLEARANCE_MARGIN above the
        minimum clearance are raised to that margin, so they don't end on the limit.

        Args:
            z: Target altitude, in metres above the Origin.
            altitude: The drone's current altitude.
            height_above_ground: The drone's current height above ground, None if unknown.
                Without it only the ceiling above the Origin applies.

        Returns:
            The clamped altitude and the limit that clamped it, or "" if none did.

        Raises:
            SafetyViolationError: The height above ground is unknown and z is a descent
                (more than DESCENT_TOLERANCE below the current altitude), or the minimum
                clearance above the ground lies above the ceiling.
        """
        if height_above_ground is None:
            if z < altitude - DESCENT_TOLERANCE:
                self.require_height_above_ground(
                    None, f"descending from {altitude:.1f} m to {z:.1f} m"
                )
            if z > self.max_altitude:
                return self.max_altitude, f"ceiling of {self.max_altitude:g} m above the Origin"
            return z, ""
        ground = altitude - height_above_ground
        if ground >= 0.0:
            ceiling, reference = self.max_altitude, "the Origin"
        else:
            ceiling, reference = ground + self.max_altitude, "the ground"
        if ground + self.min_clearance > ceiling:
            raise SafetyViolationError(
                f"Minimum clearance and ceiling conflict: {self.min_clearance:g} m above the "
                f"ground at {ground:.1f} m is above the ceiling of {self.max_altitude:g} m "
                f"above {reference}"
            )
        floor = min(self.recovery_altitude(altitude, height_above_ground), ceiling)
        if z < floor:
            return floor, (
                f"minimum clearance of {self.min_clearance:g} m above the ground "
                f"plus a {CLEARANCE_MARGIN:g} m margin"
            )
        if z > ceiling:
            return ceiling, f"ceiling of {self.max_altitude:g} m above {reference}"
        return z, ""

    def clamp_speed(self, requested: float | None) -> tuple[float | None, str]:
        """Return the speed a move flies at: the requested speed capped by the Speed limit.

        Args:
            requested: The speed asked for the move, in m/s, or None for the fastest allowed.

        Returns:
            The speed in m/s, or None when neither a Speed limit nor a request bounds it (the
            flight controller picks), and "speed limit" if the limit lowered the request, else "".

        Raises:
            SafetyViolationError: The requested speed is 0 or less, or NaN.
        """
        if requested is not None and not requested > 0.0:
            raise SafetyViolationError(f"Speed must be above 0 m/s (requested {requested:g} m/s)")
        if self.max_speed is None:
            return requested, ""
        if requested is None:
            return self.max_speed, ""
        if requested > self.max_speed:
            return self.max_speed, "speed limit"
        return requested, ""

    def is_breach(self, height_above_ground: float | None) -> bool:
        """Return True if a measured height above ground is below the minimum clearance."""
        return height_above_ground is not None and height_above_ground < self.min_clearance

    def recovery_altitude(self, altitude: float, height_above_ground: float) -> float:
        """Return the altitude CLEARANCE_MARGIN above the minimum clearance over the ground below.

        Args:
            altitude: The drone's current altitude.
            height_above_ground: The drone's measured height above ground.
        """
        return altitude - height_above_ground + self.min_clearance + CLEARANCE_MARGIN

    def validate_landing(
        self,
        requested: tuple[float, float] | None,
        position: tuple[float, float],
        objects: list[LocalizedObject],
    ) -> None:
        """Check a landing that would start now.

        The landing spot is the requested spot, or the drone's position without one.

        Args:
            requested: The (x, y) the landing was asked for, or None for "here".
            position: The drone's current (x, y).
            objects: Localized objects of the latest Scene; objects without valid depth have
                no position and are ignored.

        Raises:
            SafetyViolationError: The drone is more than LANDING_SITE_TOLERANCE from the
                requested spot, the landing spot or the drone is inside a No-fly zone, or an
                object is closer than LANDING_KEEP_OUT to the landing spot.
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
        if zone := self._zone_containing(x, y):
            raise SafetyViolationError(
                f"No-fly zone violated: landing spot ({x:.1f}, {y:.1f}) is inside {zone.describe()}"
            )
        # Within the site tolerance the drone lands where it hovers, which may be in a zone.
        if zone := self._zone_containing(*position):
            raise SafetyViolationError(
                f"No-fly zone violated: the drone at ({position[0]:.1f}, {position[1]:.1f}) "
                f"is inside {zone.describe()}"
            )
        positioned = [o for o in objects if o.depth_valid]
        if not positioned:
            return
        nearest = min(positioned, key=lambda o: math.hypot(o.position_x - x, o.position_y - y))
        distance = math.hypot(nearest.position_x - x, nearest.position_y - y)
        if distance < LANDING_KEEP_OUT:
            raise SafetyViolationError(
                f"Landing keep-out violated: '{nearest.label}' at "
                f"({nearest.position_x:.1f}, {nearest.position_y:.1f}) is {distance:.1f} m from "
                f"the landing spot ({x:.1f}, {y:.1f}); at least {LANDING_KEEP_OUT:g} m required"
            )
