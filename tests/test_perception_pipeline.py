"""PerceptionPipeline: (color frame, depth frame, pose) -> SceneDescription, without ROS."""

import math
import subprocess
import sys

import pytest

from peace.exceptions import InferenceError
from peace.services.depth_service import DepthProjectionService
from peace.services.perception_pipeline import PerceptionPipeline
from tests.synthetic_scene import DEPTH_M, DETECTIONS, FOCAL, HEIGHT, POSE, WIDTH, frames


def _pipeline(detector, threshold: float = 0.5) -> PerceptionPipeline:
    depth_service = DepthProjectionService(
        fx=FOCAL, fy=FOCAL, cx=WIDTH / 2, cy=HEIGHT / 2, width=WIDTH, height=HEIGHT
    )
    return PerceptionPipeline(detector, depth_service, confidence_threshold=threshold)


def test_scene_has_world_positions_and_depth_flags(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(DETECTIONS)).describe_scene(color, depth, **POSE)

    by_label = {o.label: o for o in scene.objects}
    assert [o.label for o in scene.objects] == ["person", "car", "bench", "dog"]
    assert [o.id for o in scene.objects] == [0, 1, 2, 3]

    # Person at the optical axis: 10 m straight ahead, heading north (+y).
    person = by_label["person"]
    assert person.depth_valid
    assert person.depth_meters == pytest.approx(DEPTH_M)
    assert person.world_pos == pytest.approx([1.0, 12.0, 5.0])

    # Car 45 degrees right of the axis (pixel offset == focal length).
    car = by_label["car"]
    offset = DEPTH_M / math.sqrt(2)
    assert car.depth_valid
    assert car.world_pos == pytest.approx([1.0 - offset, 2.0 + offset, 5.0])

    for label in ("bench", "dog"):  # no depth return / below confidence threshold
        obj = by_label[label]
        assert not obj.depth_valid
        assert obj.depth_meters is None
        assert obj.world_pos == [0.0, 0.0, 0.0]

    assert scene.summary == "2 object(s) with valid depth"
    assert scene.camera_pos == [1.0, 2.0, 5.0]
    assert scene.img_res == [WIDTH, HEIGHT]


def test_detections_keep_detector_fields(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(DETECTIONS)).describe_scene(color, depth, **POSE)

    assert [(o.id, o.label, o.bbox, o.confidence) for o in scene.objects] == [
        (o.id, o.label, o.bbox, o.confidence) for o in DETECTIONS
    ]


def test_detector_receives_color_frame(fake_detector):
    color, depth = frames()
    detector = fake_detector(DETECTIONS)

    _pipeline(detector).describe_scene(color, depth, **POSE)

    assert len(detector.frames) == 1
    assert detector.frames[0] is color


def test_threshold_is_configurable(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(DETECTIONS), threshold=0.85).describe_scene(
        color, depth, **POSE
    )

    assert [o.label for o in scene.objects if o.depth_valid] == ["person"]


def test_inference_error_propagates(fake_detector):
    color, depth = frames()
    detector = fake_detector([], error=InferenceError("model unavailable"))

    with pytest.raises(InferenceError):
        _pipeline(detector).describe_scene(color, depth, **POSE)


def test_pipeline_imports_without_ros():
    probe = (
        "import sys\n"
        "import peace.services.perception_pipeline\n"
        "roots = {'rclpy', 'cv_bridge', 'geometry_msgs', 'mavros_msgs', 'nav_msgs',"
        " 'sensor_msgs', 'std_msgs'}\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in roots))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"
