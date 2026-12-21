"""Perception node — thin ROS 2 wrapper around PerceptionPipeline."""

import concurrent.futures
import math
import threading
import time
from collections import deque
from typing import Generic, TypeVar

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from peace.core.config import get_settings
from peace.large_model import LargeModel, make_openai_client
from peace.perception.depth_projection import (
    CameraIntrinsics,
    DepthProjectionService,
    register_depth,
)
from peace.perception.detectors import Detector, VlmDetector, YoloDetector
from peace.perception.pipeline import PerceptionPipeline
from peace.schemas import LocalizedObject, Pose
from peace.system_prompts import get_vlm_detector_prompt

# Colour camera defaults, replaced from /camera/color/camera_info.
_DEFAULT_COLOR_CAMERA = CameraIntrinsics(
    fx=1397.2236, fy=1397.2236, cx=960.0, cy=540.0, width=1920, height=1080
)

# x500_depth OakD-Lite SDF depth camera (no camera_info): 640x480, hfov 1.274 rad, square pixels.
_DEPTH_WIDTH = 640
_DEPTH_HEIGHT = 480
_DEPTH_HFOV = 1.274
_DEPTH_FOCAL = (_DEPTH_WIDTH / 2) / math.tan(_DEPTH_HFOV / 2)
_DEPTH_CAMERA = CameraIntrinsics(
    fx=_DEPTH_FOCAL,
    fy=_DEPTH_FOCAL,
    cx=_DEPTH_WIDTH / 2,
    cy=_DEPTH_HEIGHT / 2,
    width=_DEPTH_WIDTH,
    height=_DEPTH_HEIGHT,
)

# Optical centre of both x500_depth sensors (camera_link + sensor pose), body FLU in metres.
_CAMERA_OFFSET = (0.132, 0.0, 0.261)

# Largest gap (ROS-clock seconds) allowed between a colour frame's capture and the depth frame or
# Pose paired with it for the frame to produce a Scene; beyond it Objects would be misplaced.
_MAX_PAIRING_OFFSET_S = 0.5

# How far back (ROS-clock seconds, from the newest entry) depth frames and Poses are kept for pairing.
_HISTORY_S = 2.0

_T = TypeVar("_T")


class _TimedHistory(Generic[_T]):
    """Items received within _HISTORY_S of the newest, each tagged with its ROS-clock receipt time."""

    def __init__(self) -> None:
        self._entries: deque[tuple[float, _T]] = deque()

    def add(self, received_at: float, item: _T) -> None:
        """Record an item and drop the ones older than _HISTORY_S before it.

        A receipt time earlier than the newest entry means the ROS clock went back (a simulator
        restart), so every earlier entry is dropped.
        """
        if self._entries and received_at < self._entries[-1][0]:
            self._entries.clear()
        self._entries.append((received_at, item))
        while self._entries[0][0] < received_at - _HISTORY_S:
            self._entries.popleft()

    def closest(self, at: float) -> tuple[float, _T] | None:
        """Return the (receipt time, item) received closest to `at`, or None if empty."""
        return min(self._entries, key=lambda entry: abs(entry[0] - at), default=None)


class PerceptionNode(Node):
    """
    Perception node that converts camera frames into localized objects.

    Subscribes to:
      - TOPIC_CAMERA_COLOR_IMAGE — color frames, converted to BGR for detection
      - TOPIC_CAMERA_DEPTH_IMAGE — depth frames for range estimation
      - TOPIC_CAMERA_INFO        — intrinsics for the pinhole projection model
      - TOPIC_ODOM               — drone pose for projection into the Local frame

    Publishes:
      - TOPIC_SCENE             — JSON-serialised Scene with Local-frame positions
      - TOPIC_ANNOTATED_IMAGE   — BGR image with bounding-box overlays

    A periodic timer fires at perception_inference_rate Hz and submits one inference
    job at a time to a single-worker thread pool, so slow detectors (VLM) never
    block ROS callbacks. Each job runs the PerceptionPipeline; the detector is
    chosen by settings.detector ("yolo" or "vlm") and must satisfy the Detector protocol.
    Each scene is stamped with the capture time of its colour frame. Frame and Pose times are
    taken at receipt on the node's ROS clock (sim time in SITL). Each tick pairs the newest
    colour frame with the depth frame and the Pose received closest to its capture, from the last
    _HISTORY_S of each; if either is more than _MAX_PAIRING_OFFSET_S away, the tick publishes no
    Scene.
    """

    def __init__(self, detector: Detector | None = None) -> None:
        """Set up the perception pipeline, camera/odometry subscribers, and publishers."""
        super().__init__("perception_node")
        self.settings = get_settings()

        # ── Image states ─────────────────────────────────────────────────────
        self._color_img: np.ndarray | None = None
        self._color_captured_at: float = 0.0
        # Depth frames already registered to the colour frame's geometry.
        self._depth_imgs: _TimedHistory[np.ndarray] = _TimedHistory()
        self._img_lock = threading.Lock()

        # ── Pose state ───────────────────────────────────────────────────────
        self._poses: _TimedHistory[Pose] = _TimedHistory()
        self._pose_lock = threading.Lock()

        # ── Single-slot thread pool (one inference running at a time) ────────
        self._worker_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._busy = False

        # ── Detector ─────────────────────────────────────────────────────────
        if detector is None:
            detector = self._build_detector()
        self._detector = detector

        # ── Services ─────────────────────────────────────────────────────────
        self._depth_svc = DepthProjectionService(
            camera=_DEFAULT_COLOR_CAMERA,
            min_depth=self.settings.min_depth,
            max_depth=self.settings.max_depth,
            camera_offset=_CAMERA_OFFSET,
        )
        self._pipeline = PerceptionPipeline(
            self._detector, self._depth_svc, self.settings.detector_confidence_threshold
        )

        self._bridge = CvBridge()

        # ── QoS profiles ─────────────────────────────────────────────────────
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        # Best-effort drops most large image messages under load: any lost fragment loses the frame.
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ── Callback groups ──────────────────────────────────────────────────
        reentrant_cb = ReentrantCallbackGroup()
        mutex_cb = MutuallyExclusiveCallbackGroup()

        # ── Subscribers ───────────────────────────────────────────────────────
        self.create_subscription(
            CameraInfo,
            self.settings.topic_camera_info,
            self._camera_info_cb,
            reliable_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            Image,
            self.settings.topic_camera_color_image,
            self._color_img_cb,
            image_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            Image,
            self.settings.topic_camera_depth_image,
            self._depth_img_cb,
            image_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            Odometry,
            self.settings.topic_odom,
            self._odom_cb,
            best_effort_qos,
            callback_group=reentrant_cb,
        )

        # ── Publishers ────────────────────────────────────────────────────────
        self._scene_pub = self.create_publisher(String, self.settings.topic_scene, reliable_qos)
        self._annotated_pub = self.create_publisher(
            Image, self.settings.topic_annotated_image, best_effort_qos
        )

        # Periodic inference timer
        inference_period = 1.0 / self.settings.perception_inference_rate
        self.create_timer(inference_period, self._submit_inference, callback_group=mutex_cb)

        self.get_logger().info(
            f"Perception Node ready | detector={self.settings.detector} | "
            f"rate={self.settings.perception_inference_rate}Hz | "
            f"confidence_threshold={self.settings.detector_confidence_threshold}"
        )

    # ── Detector factory ─────────────────────────────────────────────────────

    def _build_detector(self) -> Detector:
        """Instantiate and return the detector selected by settings.detector."""
        if self.settings.detector == "yolo":
            det = YoloDetector(
                model_path=self.settings.yolo_model,
                confidence_threshold=self.settings.detector_confidence_threshold,
                device=self.settings.yolo_device,
            )
            if not det.is_ready:
                self.get_logger().error(f"YOLO init failed: {det.error_message}")
            return det
        else:
            large_model = LargeModel(
                make_openai_client(
                    self.settings.vlm_base_url, self.settings.vlm_api_key, self.settings.vlm_timeout
                ),
                model=self.settings.vlm_model,
                temperature=self.settings.vlm_temperature,
                max_tokens=self.settings.vlm_max_tokens,
                reasoning_effort=self.settings.vlm_reasoning_effort,
            )
            det = VlmDetector(large_model=large_model, system_prompt=get_vlm_detector_prompt())
            if not det.is_ready:
                available = ", ".join(large_model.available_models) or "none"
                self.get_logger().error(
                    f"VLM_MODEL '{self.settings.vlm_model}' not listed at VLM_BASE_URL "
                    f"{self.settings.vlm_base_url}. Available: {available}"
                )
            return det

    # ── Camera and odometry callbacks ─────────────────────────────────────────────────

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        """Update depth service with camera intrinsics from CameraInfo."""
        K = msg.k
        self._depth_svc.update_intrinsics(
            CameraIntrinsics(fx=K[0], fy=K[4], cx=K[2], cy=K[5], width=msg.width, height=msg.height)
        )

    def _color_img_cb(self, msg: Image) -> None:
        """Store the latest colour frame as BGR at intrinsic resolution, with its capture time."""
        captured_at = self._now()
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            w, h = self._depth_svc.camera.width, self._depth_svc.camera.height
            if img.shape[1] != w or img.shape[0] != h:
                img = cv2.resize(img, (w, h))
            with self._img_lock:
                self._color_img = img
                self._color_captured_at = captured_at
        except Exception as e:
            self.get_logger().error(f"Color image error: {e}")

    def _depth_img_cb(self, msg: Image) -> None:
        """Convert the latest depth image to metres and register it to the colour frame."""
        try:
            if msg.encoding == "32FC1":
                img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
                scale = 1.0
            elif msg.encoding == "16UC1":
                img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="16UC1")
                scale = 0.001
            else:
                img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                scale = 0.001

            registered = register_depth(
                img.astype(np.float32) * scale, _DEPTH_CAMERA, self._depth_svc.camera
            )

            received_at = self._now()
            with self._img_lock:
                self._depth_imgs.add(received_at, registered)
        except Exception as e:
            self.get_logger().error(f"Depth image error: {e}")

    def _odom_cb(self, msg: Odometry) -> None:
        """Cache the current drone pose (position and ZYX orientation) for localizing objects."""
        q = msg.pose.pose.orientation
        roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
        # Clamped so rounding at +-90 deg pitch can't leave asin's domain.
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
        heading = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        position = msg.pose.pose.position
        pose = Pose(
            x=position.x, y=position.y, z=position.z, roll=roll, pitch=pitch, heading=heading
        )
        measured_at = self._now()
        with self._pose_lock:
            self._poses.add(measured_at, pose)

    def _now(self) -> float:
        """Return the node's ROS clock in seconds (sim time in SITL)."""
        return self.get_clock().now().nanoseconds / 1e9

    # ── Periodic inference timer ───────────────────────────────────────────────────────

    def _submit_inference(self) -> None:
        """Submit an inference job if images are available and none is running."""
        if self._busy:
            return
        if not self._detector.is_ready:
            self.get_logger().warn("Detector not ready", throttle_duration_sec=10.0)
            return

        with self._img_lock:
            if self._color_img is None:
                self.get_logger().warn("Images not available", throttle_duration_sec=5.0)
                return
            color_img = self._color_img.copy()
            captured_at = self._color_captured_at
            closest_depth = self._depth_imgs.closest(captured_at)
            if closest_depth is not None:
                closest_depth = (closest_depth[0], closest_depth[1].copy())

        with self._pose_lock:
            closest_pose = self._poses.closest(captured_at)

        # ROS time 0 means use_sim_time is on and /clock hasn't arrived: every stamp would be 0.
        if captured_at == 0.0:
            self._log_no_scene("ROS clock not started")
            return
        if closest_depth is None:
            self._log_no_scene("no depth frame received")
            return
        if closest_pose is None:
            self._log_no_scene("no Pose received")
            return
        depth_received_at, depth_img = closest_depth
        pose_measured_at, pose = closest_pose
        limit = f"(limit {_MAX_PAIRING_OFFSET_S:g} s)"
        if abs(depth_received_at - captured_at) > _MAX_PAIRING_OFFSET_S:
            offset = depth_received_at - captured_at
            self._log_no_scene(f"closest depth frame {offset:+.2f} s from the frame {limit}")
            return
        if abs(pose_measured_at - captured_at) > _MAX_PAIRING_OFFSET_S:
            offset = pose_measured_at - captured_at
            self._log_no_scene(f"closest Pose measured {offset:+.2f} s from the frame {limit}")
            return

        self._busy = True
        self._worker_pool.submit(self._run_inference, color_img, depth_img, pose, captured_at)

    def _log_no_scene(self, reason: str) -> None:
        """Log why this tick publishes no Scene."""
        self.get_logger().warn(f"No Scene: {reason}", throttle_duration_sec=5.0)

    # ── Inference handling ────────────────────────────────────────────────────────

    def _run_inference(
        self, color_img: np.ndarray, depth_img: np.ndarray, pose: Pose, captured_at: float
    ) -> None:
        """Run the perception pipeline and publish the scene and annotated image."""
        try:
            start = time.time()
            scene = self._pipeline.describe_scene(color_img, depth_img, pose, captured_at)
            objects = scene.objects
            valid = [o for o in objects if o.depth_valid]

            scene_msg = String()
            scene_msg.data = scene.model_dump_json()
            self._scene_pub.publish(scene_msg)

            if not valid:
                self.get_logger().debug(f"No objects with valid depth ({time.time() - start:.2f}s)")
                return

            annotated = self._annotate(color_img, objects)
            self._annotated_pub.publish(self._bridge.cv2_to_imgmsg(annotated, encoding="bgr8"))

            if self.settings.debug_save_images:
                self._save_debug_image(annotated)

            elapsed = time.time() - start
            if len(valid) == 1:
                obj = valid[0]
                self.get_logger().info(
                    f"{obj.label} @ ({obj.position_x:.1f}, {obj.position_y:.1f})m "
                    f"conf={obj.confidence:.0%} ({elapsed:.2f}s)"
                )
            else:
                summary = ", ".join(
                    f"{o.label}@({o.position_x:.1f},{o.position_y:.1f})" for o in valid
                )
                self.get_logger().info(
                    f"{len(valid)}/{len(objects)} objects: {summary} ({elapsed:.2f}s)"
                )

        except Exception as e:
            self.get_logger().error(f"Inference error: {type(e).__name__}: {e}")
        finally:
            self._busy = False

    # ── Image annotation ─────────────────────────────────────────────────────

    def _annotate(self, img: np.ndarray, objects: list[LocalizedObject]) -> np.ndarray:
        """Draw bounding boxes and depth labels onto a copy of the image."""
        out = img.copy()
        for obj in objects:
            conf = obj.confidence
            color = (0, 255, 0) if conf > 0.7 else (0, 255, 255) if conf > 0.5 else (0, 165, 255)
            x1, y1, x2, y2 = obj.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            if obj.depth_valid and obj.depth_meters is not None:
                label = f"{obj.label}: {obj.depth_meters:.1f}m ({conf:.0%})"
            else:
                label = f"{obj.label} (no depth)"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return out

    def _save_debug_image(self, img: np.ndarray) -> None:
        """Write the annotated image to the debug output directory with a timestamp filename."""
        import os

        self.get_logger().debug("Saving debug image")
        out_dir = self.settings.debug_output_dir
        os.makedirs(out_dir, exist_ok=True)
        filename = os.path.join(out_dir, f"{time.time():.3f}.jpg")
        cv2.imwrite(filename, img)


def main(args=None) -> None:
    """Initialise ROS2, spin the PerceptionNode, and shut down on exit."""
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        # rclpy's own Ctrl+C/SIGTERM handlers may already have shut the context down.
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
