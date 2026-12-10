"""PerceptionPipeline: (color frame, depth frame, pose) -> SceneDescription, without ROS."""

import subprocess
import sys

import pytest

from peace.exceptions import InferenceError
from peace.perception.depth_projection import DepthProjectionService
from peace.perception.pipeline import PerceptionPipeline
from peace.schemas import Object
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

DEFAULT_THRESHOLD = 0.5


def _pipeline(detector, threshold: float = DEFAULT_THRESHOLD) -> PerceptionPipeline:
    depth_service = DepthProjectionService(
        fx=FOCAL, fy=FOCAL, cx=WIDTH / 2, cy=HEIGHT / 2, width=WIDTH, height=HEIGHT
    )
    return PerceptionPipeline(detector, depth_service, confidence_threshold=threshold)


def test_scene_has_world_positions_and_depth_flags(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(OBJECTS)).describe_scene(color, depth, POSE, CAPTURE_TIME)

    by_label = {o.label: o for o in scene.objects}
    assert [o.label for o in scene.objects] == ["person", "car", "bench"]

    # Person at the optical axis: 10 m straight ahead, heading north (+y).
    person = by_label["person"]
    assert person.depth_valid
    assert person.depth_meters == pytest.approx(DEPTH_M)
    assert person.world_pos == pytest.approx([1.0, 12.0, 5.0])

    # Car 45 degrees right of the axis (pixel offset == focal length): depth is along the
    # optical axis, so 10 m ahead (north) and 10 m to the right (east).
    car = by_label["car"]
    assert car.depth_valid
    assert car.world_pos == pytest.approx([11.0, 12.0, 5.0])

    # Bench: no depth return behind it.
    bench = by_label["bench"]
    assert not bench.depth_valid
    assert bench.depth_meters is None
    assert bench.world_pos == [0.0, 0.0, 0.0]

    assert scene.timestamp == CAPTURE_TIME
    assert scene.summary == "2 object(s) with valid depth"
    assert scene.camera_pos == [1.0, 2.0, 5.0]
    assert scene.img_res == [WIDTH, HEIGHT]


def test_depth_is_sampled_symmetrically_around_the_box_centre(fake_detector):
    color, depth = frames()
    # Background 5 m further away, only below and right of the person's box centre (320, 240),
    # inside the region a down-right-biased patch (rows/cols centre-5..centre+20) would cover.
    depth[240:260, 320:340] = DEPTH_M + 5.0
    person = Object(id=0, label="person", bbox=[300, 220, 340, 260], confidence=0.9)

    (localized,) = (
        _pipeline(fake_detector([person])).describe_scene(color, depth, POSE, CAPTURE_TIME).objects
    )

    assert localized.depth_meters == pytest.approx(DEPTH_M)
    assert localized.world_pos == pytest.approx([1.0, 12.0, 5.0])


def test_sub_threshold_objects_are_dropped_and_ids_renumbered(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(OBJECTS)).describe_scene(color, depth, POSE, CAPTURE_TIME)

    assert "dog" not in [o.label for o in scene.objects]
    assert [o.id for o in scene.objects] == [0, 1, 2]
    assert all(0.0 <= o.confidence <= 1.0 for o in scene.objects)


def test_object_at_threshold_is_kept(fake_detector):
    color, depth = frames()
    at_threshold = Object(id=5, label="person", bbox=[300, 220, 340, 260], confidence=0.5)

    scene = _pipeline(fake_detector([at_threshold])).describe_scene(
        color, depth, POSE, CAPTURE_TIME
    )

    assert [(o.id, o.label, o.depth_valid) for o in scene.objects] == [(0, "person", True)]


def test_objects_keep_detector_fields(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(OBJECTS)).describe_scene(color, depth, POSE, CAPTURE_TIME)

    assert [(o.label, o.bbox, o.confidence) for o in scene.objects] == [
        (o.label, o.bbox, o.confidence) for o in OBJECTS if o.confidence >= DEFAULT_THRESHOLD
    ]


def test_detector_receives_color_frame(fake_detector):
    color, depth = frames()
    detector = fake_detector(OBJECTS)

    _pipeline(detector).describe_scene(color, depth, POSE, CAPTURE_TIME)

    assert len(detector.frames) == 1
    assert detector.frames[0] is color


def test_threshold_is_configurable(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(OBJECTS), threshold=0.85).describe_scene(
        color, depth, POSE, CAPTURE_TIME
    )

    assert [o.label for o in scene.objects] == ["person"]


def test_depth_service_localizes_regardless_of_confidence():
    _, depth = frames()
    service = DepthProjectionService(
        fx=FOCAL, fy=FOCAL, cx=WIDTH / 2, cy=HEIGHT / 2, width=WIDTH, height=HEIGHT
    )
    faint = Object(id=0, label="person", bbox=[300, 220, 340, 260], confidence=0.01)

    (localized,) = service.localize_objects([faint], depth, POSE)

    assert localized.depth_valid
    assert localized.confidence == 0.01


def test_inference_error_propagates(fake_detector):
    color, depth = frames()
    detector = fake_detector([], error=InferenceError("model unavailable"))

    with pytest.raises(InferenceError):
        _pipeline(detector).describe_scene(color, depth, POSE, CAPTURE_TIME)


def test_pipeline_imports_without_ros():
    probe = (
        "import sys\n"
        "import peace.perception.pipeline\n"
        "roots = {'rclpy', 'cv_bridge', 'geometry_msgs', 'mavros_msgs', 'nav_msgs',"
        " 'sensor_msgs', 'std_msgs'}\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in roots))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"
