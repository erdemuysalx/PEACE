"""Perception pipeline: turns one camera frame pair and drone pose into a SceneDescription."""

import numpy as np

from peace.backends.detector import ObjectDetector
from peace.schemas import SceneDescription
from peace.services.depth_service import DepthProjectionService


class PerceptionPipeline:
    """ROS-free frame-to-scene path: detect, apply the confidence threshold, project to 3D.

    Detections below the confidence threshold are dropped; the survivors are renumbered
    0..n-1 in detector order before depth projection.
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
            confidence_threshold: Minimum confidence in [0, 1]; detections below it are
                dropped.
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
            One ObjectWithDepth per detection at or above the confidence threshold, in
            detector order with ids 0..n-1, plus camera position and image resolution.

        Raises:
            InferenceError: If the detector backend fails.
        """
        kept = [
            d
            for d in self._detector.detect(color_img)
            if d.confidence >= self._confidence_threshold
        ]
        detections = [obj.model_copy(update={"id": i}) for i, obj in enumerate(kept)]
        objects = self._depth_service.project_detections(
            detections, depth_img, pos_x, pos_y, pos_z, heading
        )
        num_valid = sum(obj.depth_valid for obj in objects)
        return SceneDescription(
            summary=f"{num_valid} object(s) with valid depth",
            objects=objects,
            camera_pos=[pos_x, pos_y, pos_z],
            img_res=[color_img.shape[1], color_img.shape[0]],
        )
