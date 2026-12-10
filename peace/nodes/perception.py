"""Perception node — thin ROS 2 wrapper around PerceptionPipeline."""

import concurrent.futures
import math
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from peace.core.config import get_settings
from peace.llm import make_ollama_client
from peace.perception.depth_projection import (
    CameraIntrinsics,
    DepthProjectionService,
    register_depth,
)
from peace.perception.detectors import Detector, VlmDetector, YoloDetector
from peace.perception.pipeline import PerceptionPipeline
from peace.schemas import LocalizedObject, Pose
from peace.system_prompts import get_vlm_detector_prompt

# Default camera intrinsics — overridden from /camera/color/camera_info
_DEFAULT_FX = 1397.2236
_DEFAULT_FY = 1397.2236
_DEFAULT_CX = 960.0
_DEFAULT_CY = 540.0
_DEFAULT_WIDTH = 1920
_DEFAULT_HEIGHT = 1080

# Depth camera (x500_depth OakD-Lite SDF: 640x480, hfov 1.274 rad, square pixels); no
# camera_info is published for it.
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

# Optical centre of both x500_depth camera sensors relative to the body origin, in metres
# (forward, left, up): camera_link (0.12, 0.03, 0.242) plus the sensor pose inside it.
_CAMERA_OFFSET = (0.132, 0.0, 0.261)


class PerceptionNode(Node):
    """
    Perception node that converts camera frames into localized objects.

    Subscribes to:
      - TOPIC_CAMERA_COLOR_IMAGE — color frames, converted to BGR for detection
      - TOPIC_CAMERA_DEPTH_IMAGE — depth frames for range estimation
      - TOPIC_CAMERA_INFO        — intrinsics for the pinhole projection model
      - TOPIC_ODOM               — drone pose for ENU world-frame projection

    Publishes:
      - TOPIC_SCENE_DESCRIPTION — JSON-serialised SceneDescription with world positions
      - TOPIC_ANNOTATED_IMAGE   — BGR image with bounding-box overlays

    A periodic timer fires at perception_inference_rate Hz and submits one inference
    job at a time to a single-worker thread pool, so slow detectors (VLM) never
    block ROS callbacks. Each job runs the PerceptionPipeline; the detector is
    chosen by settings.detector ("yolo" or "vlm") and must satisfy the Detector protocol.
    """

    def __init__(self, detector: Detector | None = None) -> None:
        """Set up the perception pipeline, camera/odometry subscribers, and publishers."""
        super().__init__("perception_node")
        self.settings = get_settings()

        # ── Image states ─────────────────────────────────────────────────────
        self._color_img: np.ndarray | None = None
        self._depth_img: np.ndarray | None = None
        self._img_lock = threading.Lock()

        # ── Pose state ───────────────────────────────────────────────────────
        self._pose = Pose(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, heading=0.0)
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
            fx=_DEFAULT_FX,
            fy=_DEFAULT_FY,
            cx=_DEFAULT_CX,
            cy=_DEFAULT_CY,
            width=_DEFAULT_WIDTH,
            height=_DEFAULT_HEIGHT,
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
            best_effort_qos,
            callback_group=reentrant_cb,
        )
        self.create_subscription(
            Image,
            self.settings.topic_camera_depth_image,
            self._depth_img_cb,
            best_effort_qos,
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
        self._scene_pub = self.create_publisher(
            String, self.settings.topic_scene_description, reliable_qos
        )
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
            client = make_ollama_client(
                self.settings.ollama_endpoint,
                self.settings.ollama_api_key,
                self.settings.vlm_timeout,
            )
            det = VlmDetector(
                client=client,
                model=self.settings.vlm_model,
                system_prompt=get_vlm_detector_prompt(),
                temperature=self.settings.vlm_temperature,
                num_predict=self.settings.vlm_num_predict,
            )
            if not det.is_ready:
                self.get_logger().error(
                    f"VLM '{self.settings.vlm_model}' not available at "
                    f"{self.settings.ollama_endpoint}. "
                    f"Run: ollama pull {self.settings.vlm_model}"
                )
            return det

    # ── Camera and odometry callbacks ─────────────────────────────────────────────────

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        """Update depth service with camera intrinsics from CameraInfo."""
        K = msg.k
        self._depth_svc.update_intrinsics(
            fx=K[0],
            fy=K[4],
            cx=K[2],
            cy=K[5],
            width=msg.width,
            height=msg.height,
        )

    def _color_img_cb(self, msg: Image) -> None:
        """Convert and store the latest BGR color image, resizing to intrinsic resolution."""
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            w, h = self._depth_svc.width, self._depth_svc.height
            if img.shape[1] != w or img.shape[0] != h:
                img = cv2.resize(img, (w, h))
            with self._img_lock:
                self._color_img = img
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

            svc = self._depth_svc
            color_camera = CameraIntrinsics(
                fx=svc.fx, fy=svc.fy, cx=svc.cx, cy=svc.cy, width=svc.width, height=svc.height
            )
            registered = register_depth(img.astype(np.float32) * scale, _DEPTH_CAMERA, color_camera)

            with self._img_lock:
                self._depth_img = registered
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
        with self._pose_lock:
            self._pose = pose

    # ── Periodic inference timer ───────────────────────────────────────────────────────

    def _submit_inference(self) -> None:
        """Submit an inference job if images are available and none is running."""
        if self._busy:
            return
        if not self._detector.is_ready:
            self.get_logger().warn("Detector not ready", throttle_duration_sec=10.0)
            return

        with self._img_lock:
            if self._color_img is None or self._depth_img is None:
                self.get_logger().warn("Images not available", throttle_duration_sec=5.0)
                return
            color_img, depth_img = self._color_img.copy(), self._depth_img.copy()

        with self._pose_lock:
            pose = self._pose
        captured_at = time.time()

        self._busy = True
        self._worker_pool.submit(self._run_inference, color_img, depth_img, pose, captured_at)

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
                    f"{obj.label} @ ({obj.world_pos[0]:.1f}, {obj.world_pos[1]:.1f})m "
                    f"conf={obj.confidence:.0%} ({elapsed:.2f}s)"
                )
            else:
                summary = ", ".join(
                    f"{o.label}@({o.world_pos[0]:.1f},{o.world_pos[1]:.1f})" for o in valid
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
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
