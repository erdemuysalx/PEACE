"""Depth projection: localizes Objects in the local ENU frame from a depth frame and the Pose."""

import math

import numpy as np
from pydantic import BaseModel

from peace.schemas import LocalizedObject, Object, Pose

# Half the side of the square depth window sampled around a box centre (25x25 px).
_DEPTH_WINDOW_HALF = 12


class CameraIntrinsics(BaseModel):
    """Pinhole intrinsics of a camera, in pixels, and its image size."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def register_depth(
    depth_img: np.ndarray, depth_camera: CameraIntrinsics, color_camera: CameraIntrinsics
) -> np.ndarray:
    """Resample a depth frame into the colour camera's geometry.

    Each colour pixel gets the depth pixel (nearest neighbour) on the same viewing ray. Assumes
    co-located cameras with parallel optical axes, so planar depth values carry over unchanged.

    Args:
        depth_img: Depth frame in the depth camera's geometry, shape (depth height, depth width).
        depth_camera: Intrinsics of the depth camera.
        color_camera: Intrinsics of the colour camera.

    Returns:
        A float32 depth frame of shape (colour height, colour width); NaN where the colour
        pixel's ray falls outside the depth frame.

    Raises:
        ValueError: If the depth frame's size differs from `depth_camera`'s.
    """
    if depth_img.shape[:2] != (depth_camera.height, depth_camera.width):
        raise ValueError(
            f"Depth frame is {depth_img.shape[1]}x{depth_img.shape[0]}, "
            f"expected {depth_camera.width}x{depth_camera.height}"
        )
    cols = np.arange(color_camera.width)
    rows = np.arange(color_camera.height)
    depth_cols = np.floor(
        (cols - color_camera.cx) / color_camera.fx * depth_camera.fx + depth_camera.cx + 0.5
    ).astype(int)
    depth_rows = np.floor(
        (rows - color_camera.cy) / color_camera.fy * depth_camera.fy + depth_camera.cy + 0.5
    ).astype(int)
    in_cols = (depth_cols >= 0) & (depth_cols < depth_img.shape[1])
    in_rows = (depth_rows >= 0) & (depth_rows < depth_img.shape[0])

    registered = np.full((color_camera.height, color_camera.width), np.nan, dtype=np.float32)
    registered[np.ix_(in_rows, in_cols)] = depth_img[
        np.ix_(depth_rows[in_rows], depth_cols[in_cols])
    ]
    return registered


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

            # Median over a window centred on the box centre, for robustness to single pixels.
            top, bottom = cy_px - _DEPTH_WINDOW_HALF, cy_px + _DEPTH_WINDOW_HALF + 1
            left, right = cx_px - _DEPTH_WINDOW_HALF, cx_px + _DEPTH_WINDOW_HALF + 1
            patch = depth_img[
                max(0, top) : min(self.height, bottom), max(0, left) : min(self.width, right)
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
            world_x, world_y = self._to_world(obj_depth, cx_px, pose)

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

    def _to_world(self, depth: float, pixel_x: int, pose: Pose) -> tuple[float, float]:
        """Transform a depth (along the optical axis) at a pixel column to world ENU coordinates."""
        rel_x = depth
        # Body frame y points left, image x grows to the right.
        rel_y = -depth * (pixel_x - self.cx) / self.fx
        world_x = pose.x + rel_x * math.cos(pose.heading) - rel_y * math.sin(pose.heading)
        world_y = pose.y + rel_x * math.sin(pose.heading) + rel_y * math.cos(pose.heading)
        return world_x, world_y
