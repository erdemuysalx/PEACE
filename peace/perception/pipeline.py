"""Perception pipeline: turns one camera frame pair and drone pose into a Scene."""

import numpy as np

from peace.perception.depth_projection import DepthProjectionService
from peace.perception.detectors import Detector
from peace.schemas import Pose, Scene


class PerceptionPipeline:
    """ROS-free frame-to-scene path: detect, apply the confidence threshold, localize.

    Objects below the confidence threshold are dropped; the survivors are renumbered
    0..n-1 in detector order before localization.
    """

    def __init__(
        self,
        detector: Detector,
        depth_service: DepthProjectionService,
        confidence_threshold: float,
    ) -> None:
        """Store the detector, depth projection service and confidence threshold.

        Args:
            detector: Detector that turns a frame into Objects.
            depth_service: Localizes Objects in the Local frame; its intrinsics may be
                updated by the caller between calls.
            confidence_threshold: Minimum confidence in [0, 1]; Objects below it are dropped.
        """
        self._detector = detector
        self._depth_service = depth_service
        self._confidence_threshold = confidence_threshold

    def describe_scene(
        self, color_img: np.ndarray, depth_img: np.ndarray, pose: Pose, captured_at: float
    ) -> Scene:
        """Detect Objects in a frame and localize them in the local ENU frame.

        Args:
            color_img: BGR color frame passed to the detector.
            depth_img: Depth frame in metres (float32), aligned with the color frame.
            pose: Drone pose at which the frames were captured.
            captured_at: ROS-clock time (seconds, sim time in SITL) the frames were captured.

        Returns:
            One LocalizedObject per Object at or above the confidence threshold, in
            detector order with ids 0..n-1, plus capture time, camera position and image
            resolution.

        Raises:
            InferenceError: If the detector fails.
        """
        kept = [
            obj
            for obj in self._detector.detect(color_img)
            if obj.confidence >= self._confidence_threshold
        ]
        renumbered = [obj.model_copy(update={"id": i}) for i, obj in enumerate(kept)]
        localized = self._depth_service.localize_objects(renumbered, depth_img, pose)
        num_valid = sum(obj.depth_valid for obj in localized)
        camera_x, camera_y, camera_z = self._depth_service.camera_position(pose)
        return Scene(
            timestamp=captured_at,
            summary=f"{num_valid} object(s) with valid depth",
            objects=localized,
            camera_position_x=camera_x,
            camera_position_y=camera_y,
            camera_position_z=camera_z,
            img_res=[color_img.shape[1], color_img.shape[0]],
        )
