"""A synthetic frame pair, Pose and detector output with hand-computed expected positions."""

import math

import numpy as np

from peace.perception.depth_projection import CameraIntrinsics
from peace.schemas import Object, Pose

WIDTH, HEIGHT = 640, 480
FOCAL = 200.0
CAMERA = CameraIntrinsics(
    fx=FOCAL, fy=FOCAL, cx=WIDTH / 2, cy=HEIGHT / 2, width=WIDTH, height=HEIGHT
)
DEPTH_M = 10.0
POSE = Pose(x=1.0, y=2.0, z=5.0, roll=0.0, pitch=0.0, heading=math.pi / 2)
CAPTURE_TIME = 1_700_000_000.0

# The dog is below the default 0.5 threshold and sits mid-list so dropping it renumbers ids.
OBJECTS = [
    Object(id=0, label="person", bbox=[300, 220, 340, 260], confidence=0.9),
    Object(id=1, label="dog", bbox=[300, 100, 340, 140], confidence=0.4),
    Object(id=2, label="car", bbox=[500, 220, 540, 260], confidence=0.8),
    Object(id=3, label="bench", bbox=[50, 300, 150, 400], confidence=0.75),
]


def frames() -> tuple[np.ndarray, np.ndarray]:
    """Return a black BGR frame and a depth frame at DEPTH_M with no return behind the bench."""
    color = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    depth = np.full((HEIGHT, WIDTH), DEPTH_M, dtype=np.float32)
    depth[300:400, 50:150] = 0.0
    return color, depth
