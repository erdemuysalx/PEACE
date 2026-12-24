"""PerceptionNode delegates inference to PerceptionPipeline and publishes its result."""

import math
import re
import sys
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import MagicMock

import numpy as np
import pytest

from peace.core.config import PeaceSettings
from peace.exceptions import ReplyCutOffError
from peace.schemas import Object, Scene
from tests.fake_openai import FakeOpenAI
from tests.synthetic_scene import (
    CAPTURE_TIME,
    DEPTH_M,
    FOCAL,
    HEIGHT,
    OBJECTS,
    POSE,
    WIDTH,
    frames,
)


def _perception_node(monkeypatch, detector, **settings):
    from peace.nodes import perception

    monkeypatch.setattr(
        perception, "get_settings", lambda: PeaceSettings(_env_file=None, **settings)
    )
    node = perception.PerceptionNode(detector=detector)
    node.clock.seconds = CAPTURE_TIME
    camera_info = SimpleNamespace(
        k=[FOCAL, 0.0, WIDTH / 2, 0.0, FOCAL, HEIGHT / 2, 0.0, 0.0, 1.0],
        width=WIDTH,
        height=HEIGHT,
    )
    node._camera_info_cb(camera_info)
    return node


def test_publishes_pipeline_scene_and_annotated_image(ros_stubs, monkeypatch, fake_detector):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    color, depth = frames()

    node._run_inference(color, depth, POSE, CAPTURE_TIME)

    assert node.node_name == "perception_node"
    published = node.publishers["/agent/perception/scene"].publish.call_args.args[0]
    scene = Scene.model_validate_json(published.data)
    assert [(o.id, o.label, o.depth_valid) for o in scene.objects] == [
        (0, "person", True),
        (1, "car", True),
        (2, "bench", False),
    ]
    assert scene.summary == "2 object(s) with valid depth"
    assert scene.timestamp == CAPTURE_TIME

    node.publishers["/agent/perception/annotated_img"].publish.assert_called_once()
    annotated = node._bridge.cv2_to_imgmsg.call_args.args[0]
    assert annotated.shape == color.shape
    assert not np.array_equal(annotated, color)


def test_publishes_on_the_configured_scene_and_annotated_image_topics(
    ros_stubs, monkeypatch, fake_detector
):
    node = _perception_node(
        monkeypatch,
        fake_detector(OBJECTS),
        topic_scene="/x/scene",
        topic_annotated_image="/x/image",
    )
    color, depth = frames()

    node._run_inference(color, depth, POSE, CAPTURE_TIME)

    assert set(node.publishers) == {"/x/scene", "/x/image"}
    node.publishers["/x/scene"].publish.assert_called_once()
    node.publishers["/x/image"].publish.assert_called_once()


def test_detector_failure_publishes_nothing(ros_stubs, monkeypatch, fake_detector):
    node = _perception_node(monkeypatch, fake_detector([], error=RuntimeError("boom")))
    color, depth = frames()

    node._run_inference(color, depth, POSE, CAPTURE_TIME)

    node.publishers["/agent/perception/scene"].publish.assert_not_called()
    node.publishers["/agent/perception/annotated_img"].publish.assert_not_called()


def test_a_cut_off_detector_reply_publishes_nothing_and_logs_the_cut_off(
    ros_stubs, monkeypatch, fake_detector
):
    node = _perception_node(monkeypatch, fake_detector([], error=ReplyCutOffError(800, "")))
    color, depth = frames()

    node._run_inference(color, depth, POSE, CAPTURE_TIME)

    node.publishers["/agent/perception/scene"].publish.assert_not_called()
    node.get_logger().error.assert_called_once_with(
        "Inference error: ReplyCutOffError: The answer was cut off at the token limit (800 tokens)"
    )


def test_an_unexpected_detector_error_logs_its_traceback(ros_stubs, monkeypatch, fake_detector):
    node = _perception_node(monkeypatch, fake_detector([], error=RuntimeError("boom")))
    color, depth = frames()

    node._run_inference(color, depth, POSE, CAPTURE_TIME)

    node.publishers["/agent/perception/scene"].publish.assert_not_called()
    (line,), _ = node.get_logger().error.call_args
    assert line.startswith(
        "Inference error: RuntimeError: boom\nTraceback (most recent call last):\n"
    )


def _inference_log_lines(node) -> list[str]:
    """Run one inference tick on the synthetic frames and return the info lines it logged."""
    node.get_logger().info.reset_mock()
    color, depth = frames()
    node._run_inference(color, depth, POSE, CAPTURE_TIME)
    return [c.args[0] for c in node.get_logger().info.call_args_list]


# Person 10 m ahead (north) of the x500_depth optical centre, 0.132 m ahead of the drone at
# (1, 2): (1.0, 12.1); car 45 deg right: (11.0, 12.1); the bench has no depth behind it.
def test_a_tick_with_mixed_objects_logs_every_object_and_marks_those_without_depth(
    ros_stubs, monkeypatch, fake_detector
):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))

    (line,) = _inference_log_lines(node)

    assert re.fullmatch(
        r"3 objects \(2 with depth\): person@\(1\.0,12\.1\), car@\(11\.0,12\.1\), "
        r"bench\(no depth\) \(\d+\.\d\ds\)",
        line,
    )


def test_a_tick_whose_only_object_has_no_depth_logs_it_and_publishes_the_annotated_image(
    ros_stubs, monkeypatch, fake_detector
):
    bench = [o for o in OBJECTS if o.label == "bench"]
    node = _perception_node(monkeypatch, fake_detector(bench))

    (line,) = _inference_log_lines(node)

    assert re.fullmatch(r"bench \(no depth\) conf=75% \(\d+\.\d\ds\)", line)
    node.publishers["/agent/perception/scene"].publish.assert_called_once()
    node.publishers["/agent/perception/annotated_img"].publish.assert_called_once()


def test_a_tick_with_one_placed_object_logs_its_position(ros_stubs, monkeypatch, fake_detector):
    person = [o for o in OBJECTS if o.label == "person"]
    node = _perception_node(monkeypatch, fake_detector(person))

    (line,) = _inference_log_lines(node)

    assert re.fullmatch(r"person @ \(1\.0, 12\.1\)m conf=90% \(\d+\.\d\ds\)", line)


def test_a_tick_with_no_objects_publishes_the_scene_but_logs_and_annotates_nothing(
    ros_stubs, monkeypatch, fake_detector
):
    node = _perception_node(monkeypatch, fake_detector([]))

    assert _inference_log_lines(node) == []
    node.publishers["/agent/perception/scene"].publish.assert_called_once()
    node.publishers["/agent/perception/annotated_img"].publish.assert_not_called()


class _DeferredWorkerPool:
    """Stand-in for the inference worker pool that holds the submitted job until run()."""

    def submit(self, fn, *args) -> None:
        self.job = (fn, args)

    def run(self) -> None:
        fn, args = self.job
        fn(*args)


def _odometry(
    x: float, y: float, z: float, heading: float, roll: float = 0.0, pitch: float = 0.0
) -> SimpleNamespace:
    """An odometry message at (x, y, z) with the given ZYX orientation (heading about up)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(heading / 2), math.sin(heading / 2)
    return SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=z),
                orientation=SimpleNamespace(
                    x=sr * cp * cy - cr * sp * sy,
                    y=cr * sp * cy + sr * cp * sy,
                    z=cr * cp * sy - sr * sp * cy,
                    w=cr * cp * cy + sr * sp * sy,
                ),
            )
        )
    )


def _record_color(node, at: float) -> None:
    """Receive a colour frame at ROS-clock time `at`."""
    node._bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding: msg.img
    node.clock.seconds = at
    node._color_img_cb(SimpleNamespace(img=frames()[0]))


def _record_depth(node, at: float, metres: float = DEPTH_M) -> None:
    """Receive a depth frame of uniform `metres` at ROS-clock time `at`."""
    node._bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding: msg.img
    node.clock.seconds = at
    node._depth_img_cb(
        SimpleNamespace(img=np.full((480, 640), metres, dtype=np.float32), encoding="32FC1")
    )


def _record_pose(node, at: float, x: float = POSE.x) -> None:
    """Receive odometry at ROS-clock time `at`, with `x` tagging which Pose it is."""
    node.clock.seconds = at
    node._odom_cb(_odometry(x, POSE.y, POSE.z, POSE.heading))


def _tick(node, at: float) -> _DeferredWorkerPool:
    """Run one inference tick at ROS-clock time `at`; returns the pool holding the job if any."""
    node.clock.seconds = at
    node._worker_pool = deferred = _DeferredWorkerPool()
    node._submit_inference()
    return deferred


def test_depth_frame_of_another_size_is_rejected_not_misregistered(
    ros_stubs, monkeypatch, fake_detector
):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    _record_color(node, CAPTURE_TIME)
    _record_pose(node, CAPTURE_TIME)

    node._depth_img_cb(
        SimpleNamespace(img=np.full((240, 320), DEPTH_M, dtype=np.float32), encoding="32FC1")
    )
    deferred = _tick(node, CAPTURE_TIME + 1.0)

    error = node.get_logger().error.call_args.args[0]
    assert "Depth frame is 320x240, expected 640x480" in error
    assert not hasattr(deferred, "job")
    assert node.get_logger().warn.call_args.args[0] == "No Scene: no depth frame received"


def test_depth_is_read_along_the_viewing_ray_of_each_colour_pixel(
    ros_stubs, monkeypatch, fake_detector
):
    """Depth is sampled where the depth camera sees the colour pixel's ray, not at its indices.

    Colour camera (camera_info): 640x480, f=200. Box centre (420, 300) looks along the
    normalized ray (0.5, 0.3), which the depth camera sees at pixel (320 + 0.5 f_d,
    240 + 0.3 f_d) = (536.3, 369.8). Only that region holds the object's 6 m; the same pixel
    indices (420, 300) hold the 10 m background, so reading depth without registration gives
    10 m. Camera ray (6, -3, -1.8) forward/left/up (row 300 is 60 px below the axis:
    6 * 60 / 200) plus the x500_depth optical centre (0.132, 0, 0.261) = (6.132, -3, -1.539);
    heading north puts it 3 m east, 6.132 m north and 1.539 m below the drone at (1, 2, 5).
    """
    from peace.nodes.perception import _DEPTH_CAMERA

    off_axis = Object(id=0, label="person", bbox=[400, 280, 440, 320], confidence=0.9)
    # Box centre (520, 240) looks along (1.0, 0.0), i.e. depth column 752, outside the depth frame.
    out_of_view = Object(id=1, label="car", bbox=[500, 220, 540, 260], confidence=0.9)
    node = _perception_node(monkeypatch, fake_detector([off_axis, out_of_view]))
    node._bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding: msg.img
    color, _ = frames()
    depth = np.full((480, 640), DEPTH_M, dtype=np.float32)
    depth[340:400, 500:580] = 6.0
    assert 340 <= 240 + 0.3 * _DEPTH_CAMERA.fy < 400 and 500 <= 320 + 0.5 * _DEPTH_CAMERA.fx < 580

    node._color_img_cb(SimpleNamespace(img=color))
    node._depth_img_cb(SimpleNamespace(img=depth, encoding="32FC1"))
    node._odom_cb(_odometry(POSE.x, POSE.y, POSE.z, POSE.heading))
    node._worker_pool = deferred = _DeferredWorkerPool()
    node._submit_inference()
    deferred.run()

    published = node.publishers["/agent/perception/scene"].publish.call_args.args[0]
    scene = Scene.model_validate_json(published.data)
    person, car = scene.objects
    assert person.depth_valid
    assert person.depth_meters == pytest.approx(6.0)
    assert [person.position_x, person.position_y, person.position_z] == pytest.approx(
        [4.0, 8.132, 3.461]
    )
    assert not car.depth_valid
    assert car.depth_meters is None
    assert car.position_x is None


@pytest.mark.parametrize(
    ("roll", "pitch", "expected", "expected_camera"),
    [
        # Nose down: person (8.905, -4.840), camera (0.245, 0.160) via (f c + u s, -f s + u c).
        (0.0, 30.0, [1.0, 10.905, 0.160], [1.0, 2.245, 5.160]),
        # Right side down: (l, u) -> (l c - u s, l s + u c) = (-0.1305, 0.226) for both.
        (30.0, 0.0, [1.1305, 12.132, 5.226], [1.1305, 2.132, 5.226]),
    ],
)
def test_odometry_orientation_is_used_to_localize_objects(
    ros_stubs, monkeypatch, fake_detector, roll, pitch, expected, expected_camera
):
    """Roll and pitch from odometry rotate the object and camera positions.

    The x500_depth optical centre (0.132, 0, 0.261) forward/left/up plus the person's 10 m on
    the optical axis gives the body point (10.132, 0, 0.261); heading north maps (f, l, u) to
    (-l, f, u) before adding the drone position (1, 2, 5). c = cos 30 = 0.8660, s = sin 30 = 0.5.
    """
    person = Object(id=0, label="person", bbox=[300, 220, 340, 260], confidence=0.9)
    node = _perception_node(monkeypatch, fake_detector([person]))
    node._bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding: msg.img
    color, _ = frames()
    depth = np.full((480, 640), DEPTH_M, dtype=np.float32)

    node._color_img_cb(SimpleNamespace(img=color))
    node._depth_img_cb(SimpleNamespace(img=depth, encoding="32FC1"))
    node._odom_cb(
        _odometry(
            POSE.x, POSE.y, POSE.z, POSE.heading, roll=math.radians(roll), pitch=math.radians(pitch)
        )
    )
    node._worker_pool = deferred = _DeferredWorkerPool()
    node._submit_inference()
    deferred.run()

    published = node.publishers["/agent/perception/scene"].publish.call_args.args[0]
    scene = Scene.model_validate_json(published.data)
    (localized,) = scene.objects
    assert localized.depth_meters == pytest.approx(DEPTH_M)
    assert [localized.position_x, localized.position_y, localized.position_z] == pytest.approx(
        expected, abs=1e-3
    )
    assert [
        scene.camera_position_x,
        scene.camera_position_y,
        scene.camera_position_z,
    ] == pytest.approx(expected_camera, abs=1e-3)


def test_scene_timestamp_is_the_frame_capture_time_not_the_publish_time(
    ros_stubs, monkeypatch, fake_detector
):
    detector = fake_detector(OBJECTS)
    detect = detector.detect
    node = _perception_node(monkeypatch, detector)

    def slow_detect(image: np.ndarray):
        node.clock.seconds += 30.0
        return detect(image)

    detector.detect = slow_detect
    node.clock.seconds = CAPTURE_TIME
    color, depth = frames()
    node._bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding: msg.img
    node._color_img_cb(SimpleNamespace(img=color))
    node._depth_img_cb(SimpleNamespace(img=depth, encoding="32FC1"))
    node._odom_cb(
        SimpleNamespace(
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=POSE.x, y=POSE.y, z=POSE.z),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )
        )
    )

    node._worker_pool = deferred = _DeferredWorkerPool()
    node._submit_inference()
    node.clock.seconds += 5.0
    deferred.run()

    published = node.publishers["/agent/perception/scene"].publish.call_args.args[0]
    scene = Scene.model_validate_json(published.data)
    assert node.clock.seconds == CAPTURE_TIME + 35.0
    assert scene.timestamp == CAPTURE_TIME


def test_scene_timestamp_is_the_capture_time_of_its_colour_frame_not_the_inference_tick(
    ros_stubs, monkeypatch, fake_detector
):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    node.clock.seconds = CAPTURE_TIME
    color, depth = frames()
    node._bridge.imgmsg_to_cv2.side_effect = lambda msg, desired_encoding: msg.img

    node._color_img_cb(SimpleNamespace(img=color))
    node.clock.seconds += 0.3
    node._odom_cb(_odometry(POSE.x, POSE.y, POSE.z, POSE.heading))
    node.clock.seconds += 0.1
    node._depth_img_cb(SimpleNamespace(img=depth, encoding="32FC1"))
    node.clock.seconds += 2.0
    node._worker_pool = deferred = _DeferredWorkerPool()
    node._submit_inference()
    deferred.run()

    published = node.publishers["/agent/perception/scene"].publish.call_args.args[0]
    scene = Scene.model_validate_json(published.data)
    assert scene.timestamp == CAPTURE_TIME


def _frame_with_pose(node, pose_offset: float | None) -> _DeferredWorkerPool:
    """Feed a frame captured at CAPTURE_TIME and a Pose measured pose_offset s from it, then tick.

    A pose_offset of None sends no odometry. Returns the worker pool, holding the job if any.
    """
    return _frame_and_pose_at(node, CAPTURE_TIME, pose_offset)


def _frame_and_pose_at(node, capture_time: float, pose_offset: float | None) -> _DeferredWorkerPool:
    """Like _frame_with_pose, with the frame captured at capture_time on the ROS clock."""
    if pose_offset is not None:
        _record_pose(node, capture_time + pose_offset)
    _record_color(node, capture_time)
    _record_depth(node, capture_time)
    return _tick(node, capture_time + 1.0)


@pytest.mark.parametrize(
    ("pose_offset", "reason"),
    [
        (-0.6, "closest Pose measured -0.60 s from the frame (limit 0.5 s)"),
        (0.6, "closest Pose measured +0.60 s from the frame (limit 0.5 s)"),
        (-30.0, "closest Pose measured -30.00 s from the frame (limit 0.5 s)"),
    ],
)
def test_a_frame_whose_pose_was_measured_over_half_a_second_away_publishes_no_scene(
    ros_stubs, monkeypatch, fake_detector, pose_offset, reason
):
    detector = fake_detector(OBJECTS)
    node = _perception_node(monkeypatch, detector)

    deferred = _frame_with_pose(node, pose_offset)

    assert not hasattr(deferred, "job")
    assert detector.frames == []
    node.publishers["/agent/perception/scene"].publish.assert_not_called()
    node.publishers["/agent/perception/annotated_img"].publish.assert_not_called()
    assert node.get_logger().warn.call_args.args[0] == f"No Scene: {reason}"
    assert not node._busy


def test_a_frame_before_any_pose_publishes_no_scene(ros_stubs, monkeypatch, fake_detector):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))

    deferred = _frame_with_pose(node, None)

    assert not hasattr(deferred, "job")
    assert node.get_logger().warn.call_args.args[0] == "No Scene: no Pose received"


def test_a_frame_received_before_the_ros_clock_started_publishes_no_scene(
    ros_stubs, monkeypatch, fake_detector
):
    # With use_sim_time and no /clock yet, every receipt time is 0, so the Pose looks fresh.
    detector = fake_detector(OBJECTS)
    node = _perception_node(monkeypatch, detector)

    deferred = _frame_and_pose_at(node, 0.0, 0.0)

    assert not hasattr(deferred, "job")
    assert detector.frames == []
    node.publishers["/agent/perception/scene"].publish.assert_not_called()
    assert "ROS clock" in node.get_logger().warn.call_args.args[0]


@pytest.mark.parametrize("pose_offset", [-0.4, 0.0, 0.4])
def test_a_frame_whose_pose_was_measured_within_half_a_second_publishes_its_scene(
    ros_stubs, monkeypatch, fake_detector, pose_offset
):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))

    _frame_with_pose(node, pose_offset).run()

    published = node.publishers["/agent/perception/scene"].publish.call_args.args[0]
    scene = Scene.model_validate_json(published.data)
    assert scene.timestamp == CAPTURE_TIME
    assert [o.label for o in scene.objects] == ["person", "car", "bench"]
    node.publishers["/agent/perception/annotated_img"].publish.assert_called_once()


@pytest.mark.parametrize(
    ("pose_offsets", "expected_x"),
    [
        # The closest Pose came after the frame and is not the newest.
        ((-0.3, 0.1, 0.9), 0.1),
        # The closest Pose came before the frame; a newer one is further away.
        ((-0.05, 0.4), -0.05),
        # The SITL case: the newest Pose is 0.8 s past the frame, an older one matches it.
        ((0.0, 0.8), 0.0),
    ],
)
def test_a_frame_is_localized_with_the_pose_recorded_closest_to_its_capture(
    ros_stubs, monkeypatch, fake_detector, pose_offsets, expected_x
):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    _record_color(node, CAPTURE_TIME)
    _record_depth(node, CAPTURE_TIME)
    for offset in pose_offsets:
        _record_pose(node, CAPTURE_TIME + offset, x=offset)

    deferred = _tick(node, CAPTURE_TIME + 1.0)

    _, _, pose, captured_at = deferred.job[1]
    assert pose.x == expected_x
    assert captured_at == CAPTURE_TIME


def test_poses_older_than_the_history_are_not_used(ros_stubs, monkeypatch, fake_detector):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    _record_color(node, CAPTURE_TIME)
    _record_depth(node, CAPTURE_TIME)
    _record_pose(node, CAPTURE_TIME)
    _record_pose(node, CAPTURE_TIME + 2.5)

    deferred = _tick(node, CAPTURE_TIME + 3.0)

    assert not hasattr(deferred, "job")
    assert node.get_logger().warn.call_args.args[0] == (
        "No Scene: closest Pose measured +2.50 s from the frame (limit 0.5 s)"
    )


@pytest.mark.parametrize(
    ("depth_offsets", "expected_offset"),
    [
        # The closest depth frame came after the colour frame and is not the newest.
        ((-0.3, 0.1, 0.9), 0.1),
        # The closest depth frame came before the colour frame; a newer one is further away.
        ((-0.05, 0.4), -0.05),
    ],
)
def test_a_frame_is_read_with_the_depth_frame_recorded_closest_to_its_capture(
    ros_stubs, monkeypatch, fake_detector, depth_offsets, expected_offset
):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    _record_color(node, CAPTURE_TIME)
    _record_pose(node, CAPTURE_TIME)
    for offset in depth_offsets:
        _record_depth(node, CAPTURE_TIME + offset, metres=DEPTH_M + offset)

    deferred = _tick(node, CAPTURE_TIME + 1.0)

    _, depth, _, _ = deferred.job[1]
    assert depth[HEIGHT // 2, WIDTH // 2] == pytest.approx(DEPTH_M + expected_offset)


@pytest.mark.parametrize("depth_offset", [-0.6, 0.6])
def test_a_frame_without_a_depth_frame_within_half_a_second_publishes_no_scene(
    ros_stubs, monkeypatch, fake_detector, depth_offset
):
    detector = fake_detector(OBJECTS)
    node = _perception_node(monkeypatch, detector)
    _record_color(node, CAPTURE_TIME)
    _record_pose(node, CAPTURE_TIME)
    _record_depth(node, CAPTURE_TIME + depth_offset)

    deferred = _tick(node, CAPTURE_TIME + 1.0)

    assert not hasattr(deferred, "job")
    assert detector.frames == []
    node.publishers["/agent/perception/scene"].publish.assert_not_called()
    assert node.get_logger().warn.call_args.args[0] == (
        f"No Scene: closest depth frame {depth_offset:+.2f} s from the frame (limit 0.5 s)"
    )


def test_a_frame_before_any_depth_frame_publishes_no_scene(ros_stubs, monkeypatch, fake_detector):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    _record_color(node, CAPTURE_TIME)
    _record_pose(node, CAPTURE_TIME)

    deferred = _tick(node, CAPTURE_TIME + 1.0)

    assert not hasattr(deferred, "job")
    assert node.get_logger().warn.call_args.args[0] == "No Scene: no depth frame received"


def test_depth_frames_older_than_the_history_are_not_used(ros_stubs, monkeypatch, fake_detector):
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    _record_color(node, CAPTURE_TIME)
    _record_pose(node, CAPTURE_TIME)
    _record_depth(node, CAPTURE_TIME)
    _record_depth(node, CAPTURE_TIME + 2.5)

    deferred = _tick(node, CAPTURE_TIME + 3.0)

    assert not hasattr(deferred, "job")
    assert node.get_logger().warn.call_args.args[0] == (
        "No Scene: closest depth frame +2.50 s from the frame (limit 0.5 s)"
    )


def test_poses_received_before_the_ros_clock_went_back_are_not_used(
    ros_stubs, monkeypatch, fake_detector
):
    # A simulator restart sends sim time back to near 0 while the node keeps running.
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))
    _record_pose(node, CAPTURE_TIME, x=1.0)
    _record_pose(node, CAPTURE_TIME - 60.0, x=2.0)
    _record_color(node, CAPTURE_TIME)
    _record_depth(node, CAPTURE_TIME)

    deferred = _tick(node, CAPTURE_TIME + 1.0)

    assert not hasattr(deferred, "job")
    assert node.get_logger().warn.call_args.args[0] == (
        "No Scene: closest Pose measured -60.00 s from the frame (limit 0.5 s)"
    )


def test_camera_frames_are_received_reliably_and_odometry_best_effort(
    ros_stubs, monkeypatch, fake_detector
):
    qos = ros_stubs["rclpy.qos"]
    monkeypatch.setattr(qos, "QoSProfile", lambda **kwargs: SimpleNamespace(**kwargs))
    node = _perception_node(monkeypatch, fake_detector(OBJECTS))

    subscribed = node.subscription_qos
    for image_topic in ("/camera/color/image", "/camera/depth/image"):
        assert subscribed[image_topic].reliability is qos.ReliabilityPolicy.RELIABLE
        assert subscribed[image_topic].depth == 1
    assert (
        subscribed["/mavros/local_position/odom"].reliability is qos.ReliabilityPolicy.BEST_EFFORT
    )


class _RecordingDetector:
    """Stand-in for YoloDetector / VlmDetector that records its constructor arguments."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    is_ready = True
    error_message = None


@pytest.mark.parametrize(
    ("detector", "detector_attr"), [("yolo", "YoloDetector"), ("vlm", "VlmDetector")]
)
def test_builds_and_logs_the_configured_detector(ros_stubs, monkeypatch, detector, detector_attr):
    from peace.nodes import perception

    built: dict[str, type] = {}
    for attr in ("YoloDetector", "VlmDetector"):
        built[attr] = type(attr, (_RecordingDetector,), {})
        monkeypatch.setattr(perception, attr, built[attr])
    monkeypatch.setattr(perception, "LargeModel", MagicMock(name="LargeModel"))
    settings = PeaceSettings(_env_file=None, detector=detector)
    monkeypatch.setattr(perception, "get_settings", lambda: settings)

    node = perception.PerceptionNode()

    assert type(node._detector) is built[detector_attr]
    ready_log = node.get_logger().info.call_args.args[0]
    assert f"detector={detector}" in ready_log


def test_yolo_native_threshold_is_the_configured_confidence_threshold(ros_stubs, monkeypatch):
    from peace.nodes import perception

    monkeypatch.setattr(perception, "YoloDetector", type("YoloDetector", (_RecordingDetector,), {}))
    settings = PeaceSettings(_env_file=None, detector="yolo", detector_confidence_threshold=0.3)
    monkeypatch.setattr(perception, "get_settings", lambda: settings)

    node = perception.PerceptionNode()

    assert node._detector.kwargs["confidence_threshold"] == 0.3


@pytest.mark.parametrize(("api_key", "sent_key"), [("sk-test", "sk-test"), ("", "EMPTY")])
def test_vlm_detector_reaches_the_vlm_on_the_vlm_settings(
    ros_stubs, monkeypatch, api_key, sent_key
):
    from peace.nodes import perception

    monkeypatch.setattr(perception, "VlmDetector", type("VlmDetector", (_RecordingDetector,), {}))
    large_model = MagicMock(name="LargeModel")
    monkeypatch.setattr(perception, "LargeModel", large_model)
    settings = PeaceSettings(
        _env_file=None,
        detector="vlm",
        vlm_base_url="http://llama:8080/v1",
        vlm_api_key=api_key,
        vlm_model="gemma-3-4b",
        vlm_temperature=0.2,
        vlm_max_tokens=900,
        vlm_timeout=7,
        vlm_reasoning_effort="low",
        llm_base_url="https://openrouter.ai/api/v1",
        llm_api_key="sk-llm",
    )
    monkeypatch.setattr(perception, "get_settings", lambda: settings)

    node = perception.PerceptionNode()

    ((client,), kwargs) = large_model.call_args
    assert (str(client.base_url), client.api_key, client.timeout) == (
        "http://llama:8080/v1/",
        sent_key,
        7,
    )
    assert kwargs == {
        "model": "gemma-3-4b",
        "temperature": 0.2,
        "max_tokens": 900,
        "reasoning_effort": "low",
    }
    assert node._detector.kwargs["large_model"] is large_model.return_value


def test_a_vlm_the_server_does_not_list_is_logged_with_the_available_ids(ros_stubs, monkeypatch):
    from peace.nodes import perception

    monkeypatch.setattr(
        perception,
        "make_openai_client",
        lambda base_url, api_key, timeout: FakeOpenAI(
            ids=["gemma3:4b", "qwen3:8b"], base_url=base_url + "/"
        ),
    )
    settings = PeaceSettings(
        _env_file=None, detector="vlm", vlm_base_url="http://llama:8080/v1", vlm_model="gemma3:4"
    )
    monkeypatch.setattr(perception, "get_settings", lambda: settings)

    node = perception.PerceptionNode()

    expected = (
        "VLM_MODEL 'gemma3:4' not listed at VLM_BASE_URL http://llama:8080/v1. "
        "Available: gemma3:4b, qwen3:8b"
    )
    assert node._detector.error_message == expected
    node.get_logger().error.assert_called_once_with(expected)


def test_a_yolo_model_that_fails_to_load_is_logged_with_the_load_error(ros_stubs, monkeypatch):
    from peace.nodes import perception

    def missing_weights(model_path: str) -> NoReturn:
        raise FileNotFoundError(f"{model_path} does not exist")

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=missing_weights))
    settings = PeaceSettings(_env_file=None, detector="yolo", yolo_model="missing.pt")
    monkeypatch.setattr(perception, "get_settings", lambda: settings)

    node = perception.PerceptionNode()

    node.get_logger().error.assert_called_once_with("YOLO init failed: missing.pt does not exist")


class _ExternalShutdown(Exception):
    """Stand-in for rclpy.executors.ExternalShutdownException."""


def test_a_signal_that_shut_rclpy_down_mid_spin_ends_main_cleanly(ros_stubs, monkeypatch):
    rclpy = ros_stubs["rclpy"]
    ros_stubs["rclpy.executors"].ExternalShutdownException = _ExternalShutdown
    from peace.nodes import perception

    monkeypatch.setattr(perception, "PerceptionNode", MagicMock(name="PerceptionNode"))
    context = {"ok": True}

    def signal_mid_spin(node) -> None:
        # rclpy's own signal handler shuts the context down, then the spin raises.
        context["ok"] = False
        raise _ExternalShutdown

    def shutdown(*args, **kwargs) -> None:
        if not context["ok"]:
            raise RuntimeError("rcl_shutdown already called on the given context")
        context["ok"] = False

    def try_shutdown(*args, **kwargs) -> None:
        context["ok"] = False

    rclpy.spin.side_effect = signal_mid_spin
    rclpy.shutdown.side_effect = shutdown
    rclpy.try_shutdown.side_effect = try_shutdown
    rclpy.ok.side_effect = lambda *args, **kwargs: context["ok"]

    perception.main()

    perception.PerceptionNode.return_value.destroy_node.assert_called_once_with()
