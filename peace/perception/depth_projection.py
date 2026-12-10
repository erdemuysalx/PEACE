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


def _body_point_to_enu(point: np.ndarray, pose: Pose) -> list[float]:
    """Map a forward-left-up body-frame point to the local ENU frame at `pose`.

    The body frame is rotated by heading, then pitch, then roll, and offset by the position.
    """
    cr, sr = math.cos(pose.roll), math.sin(pose.roll)
    cp, sp = math.cos(pose.pitch), math.sin(pose.pitch)
    ch, sh = math.cos(pose.heading), math.sin(pose.heading)
    rotation = np.array(
        [
            [ch * cp, ch * sp * sr - sh * cr, ch * sp * cr + sh * sr],
            [sh * cp, sh * sp * sr + ch * cr, sh * sp * cr - ch * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    return (np.array([pose.x, pose.y, pose.z]) + rotation @ point).tolist()


class DepthProjectionService:
    """
    Localizes Objects from image space in the local ENU frame.

    Uses the pinhole camera model and a depth image to find the 3D point behind each box
    centre, then transforms it to the world (ENU) frame using the camera's mount offset and
    the drone's pose (position and full orientation).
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
        camera_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Store camera intrinsics, depth filtering parameters and the camera mount offset.

        Args:
            fx: Focal length along image x, in pixels.
            fy: Focal length along image y, in pixels.
            cx: Principal point x, in pixels.
            cy: Principal point y, in pixels.
            width: Image width, in pixels.
            height: Image height, in pixels.
            min_depth: Depths at or below this (metres) are ignored.
            max_depth: Depths at or above this (metres) are ignored.
            camera_offset: Camera optical centre relative to the body origin, in metres
                (forward, left, up).
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.camera_offset = np.array(camera_offset, dtype=float)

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
            result.append(
                LocalizedObject(
                    **base,
                    depth_meters=obj_depth,
                    world_pos=self._to_world(obj_depth, cx_px, cy_px, pose),
                    depth_valid=True,
                )
            )

        return result

    def camera_position(self, pose: Pose) -> list[float]:
        """Return the camera's optical centre [x, y, z] in the local ENU frame at `pose`."""
        return _body_point_to_enu(self.camera_offset, pose)

    # ── Internal geometry helpers ────────────────────────────────────────────

    def _to_world(self, depth: float, pixel_x: int, pixel_y: int, pose: Pose) -> list[float]:
        """Transform a depth (along the optical axis) at a pixel to world ENU coordinates."""
        # Body left and up point against image x (right) and image y (down).
        ray = np.array(
            [
                depth,
                -depth * (pixel_x - self.cx) / self.fx,
                -depth * (pixel_y - self.cy) / self.fy,
            ]
        )
        return _body_point_to_enu(self.camera_offset + ray, pose)
