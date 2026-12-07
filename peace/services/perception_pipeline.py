"""Perception pipeline: turns one camera frame pair and drone pose into a SceneDescription."""

import numpy as np

from peace.backends.detector import ObjectDetector
from peace.schemas import ObjectWithDepth, SceneDescription
from peace.services.depth_service import DepthProjectionService


class PerceptionPipeline:
    """ROS-free frame-to-scene path: detect, apply the confidence threshold, project to 3D.

    Detections below the confidence threshold are kept but marked depth-invalid
    (no depth, world position at the origin).
    """

    def __init__(
        self,
        detector: ObjectDetector,
        depth_service: DepthProjectionService,
        confidence_threshold: float,
    ) -> None:
        """Store the detector backend, depth projection service and confidence threshold.

        Args:
            detector: Detector backend that turns a frame into detections.
            depth_service: Projects detections into the world frame; its intrinsics may be
                updated by the caller between calls.
            confidence_threshold: Minimum confidence in [0, 1]; detector confidences are on
                a 0-100 scale.
        """
        self._detector = detector
        self._depth_service = depth_service
        self._confidence_threshold = confidence_threshold

    def describe_scene(
        self,
        color_img: np.ndarray,
        depth_img: np.ndarray,
        pos_x: float,
        pos_y: float,
        pos_z: float,
        heading: float,
    ) -> SceneDescription:
        """Detect objects in a frame and locate them in the local ENU frame.

        Args:
            color_img: BGR color frame passed to the detector.
            depth_img: Depth frame in metres (float32), aligned with the color frame.
            pos_x: Drone x position in the local ENU frame (metres).
            pos_y: Drone y position in the local ENU frame (metres).
            pos_z: Drone z position in the local ENU frame (metres).
            heading: Drone yaw in radians.

        Returns:
            One ObjectWithDepth per detection, in detector order, plus camera position
            and image resolution.

        Raises:
            InferenceError: If the detector backend fails.
        """
        detections = self._detector.detect(color_img)
        projected = self._depth_service.project_detections(
            detections, depth_img, pos_x, pos_y, pos_z, heading
        )
        objects = [self._apply_threshold(obj) for obj in projected]
        num_valid = sum(obj.depth_valid for obj in objects)
        return SceneDescription(
            summary=f"{num_valid} object(s) with valid depth",
            objects=objects,
            camera_pos=[pos_x, pos_y, pos_z],
            img_res=[color_img.shape[1], color_img.shape[0]],
        )

    def _apply_threshold(self, obj: ObjectWithDepth) -> ObjectWithDepth:
        if obj.confidence / 100.0 >= self._confidence_threshold:
            return obj
        return obj.model_copy(
            update={"depth_meters": None, "world_pos": [0.0, 0.0, 0.0], "depth_valid": False}
        )
