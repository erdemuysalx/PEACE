"""A synthetic frame pair, pose and detector output with hand-computed expected positions."""

import math

import numpy as np

from peace.schemas import Object

WIDTH, HEIGHT = 640, 480
FOCAL = 200.0
DEPTH_M = 10.0
POSE = {"pos_x": 1.0, "pos_y": 2.0, "pos_z": 5.0, "heading": math.pi / 2}

# Confidence is on the current 0-100 scale; the threshold is 0-1.
DETECTIONS = [
    Object(id=0, label="person", bbox=[300, 220, 340, 260], confidence=90.0),
    Object(id=1, label="car", bbox=[500, 220, 540, 260], confidence=80.0),
    Object(id=2, label="bench", bbox=[50, 300, 150, 400], confidence=75.0),
    Object(id=3, label="dog", bbox=[300, 100, 340, 140], confidence=40.0),
]


def frames() -> tuple[np.ndarray, np.ndarray]:
    """Return a black BGR frame and a depth frame at DEPTH_M with no return behind the bench."""
    color = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    depth = np.full((HEIGHT, WIDTH), DEPTH_M, dtype=np.float32)
    depth[300:400, 50:150] = 0.0
    return color, depth
