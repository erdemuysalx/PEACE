"""Depth projection: localizes Objects in the local ENU frame from a depth frame and the Pose."""

import math

import numpy as np

from peace.schemas import LocalizedObject, Object, Pose


class DepthProjectionService:
    """
    Localizes Objects from image space in the local ENU frame.

    Uses the pinhole camera model and a depth image to calculate the distance
    to each detected object, then transforms to the world (ENU) frame using
    the drone's current pose.
    """

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
        min_depth: float = 0.1,
        max_depth: float = 100.0,
    ) -> None:
        """Store camera intrinsics and depth filtering parameters."""
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.min_depth = min_depth
        self.max_depth = max_depth

    def update_intrinsics(
        self, fx: float, fy: float, cx: float, cy: float, width: int, height: int
    ) -> None:
        """Update camera intrinsics (called when CameraInfo arrives)."""
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height

    def localize_objects(
        self, objects: list[Object], depth_img: np.ndarray, pose: Pose
    ) -> list[LocalizedObject]:
        """Calculate depth and world position for each Object.

        Args:
            objects: Objects whose boxes are already clipped to the frame and non-degenerate,
                as every detector guarantees via `clip_and_filter_boxes`.
            depth_img: Depth image in metres (float32).
            pose: Drone pose at which the frame was captured.

        Returns:
            One LocalizedObject per input Object, in the same order; `depth_valid` is False
            when no valid depth was found behind the box.
        """
        result: list[LocalizedObject] = []

        for obj in objects:
            base = obj.model_dump()
            x1, y1, x2, y2 = obj.bbox
            cx_px = (x1 + x2) // 2
            cy_px = (y1 + y2) // 2

            # Sample a small patch around the bbox centre for robustness
            patch = depth_img[
                max(0, cy_px - 5) : min(self.height, cy_px + 20),
                max(0, cx_px - 5) : min(self.width, cx_px + 20),
            ]
            valid = patch[(patch > self.min_depth) & (patch < self.max_depth)]

            if len(valid) == 0:
                result.append(
                    LocalizedObject(
                        **base, depth_meters=None, world_pos=[0.0, 0.0, 0.0], depth_valid=False
                    )
                )
                continue

            obj_depth = float(np.median(valid))
            angle = self._pixel_to_angle(cx_px)
            world_x, world_y = self._to_world(obj_depth, angle, pose)

            result.append(
                LocalizedObject(
                    **base,
                    depth_meters=obj_depth,
                    world_pos=[world_x, world_y, pose.z],
                    depth_valid=True,
                )
            )

        return result

    # ── Internal geometry helpers ────────────────────────────────────────────

    def _pixel_to_angle(self, pixel_x: int) -> float:
        """Convert pixel x-coordinate to horizontal angle using pinhole model."""
        return math.atan2(pixel_x - self.cx, self.fx)

    def _to_world(self, depth: float, angle: float, pose: Pose) -> tuple[float, float]:
        """Transform camera-frame depth + angle to world ENU coordinates."""
        rel_x = depth * math.cos(angle)
        rel_y = depth * math.sin(angle)
        world_x = pose.x + rel_x * math.cos(pose.heading) - rel_y * math.sin(pose.heading)
        world_y = pose.y + rel_x * math.sin(pose.heading) + rel_y * math.cos(pose.heading)
        return world_x, world_y
