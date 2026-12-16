"""PerceptionPipeline: (color frame, depth frame, pose) -> Scene, without ROS."""

import math
import subprocess
import sys

import pytest

from peace.exceptions import InferenceError
from peace.perception.depth_projection import DepthProjectionService
from peace.perception.pipeline import PerceptionPipeline
from peace.schemas import Object
from tests.synthetic_scene import (
    CAMERA,
    CAPTURE_TIME,
    DEPTH_M,
    HEIGHT,
    OBJECTS,
    POSE,
    WIDTH,
    frames,
)

DEFAULT_THRESHOLD = 0.5


def _pipeline(detector, threshold: float = DEFAULT_THRESHOLD) -> PerceptionPipeline:
    depth_service = DepthProjectionService(CAMERA)
    return PerceptionPipeline(detector, depth_service, confidence_threshold=threshold)


def test_scene_has_local_frame_positions_and_depth_flags(fake_detector):
    color, depth = frames()

    scene = _pipeline(fake_detector(OBJECTS)).describe_scene(color, depth, POSE, CAPTURE_TIME)

    by_label = {o.label: o for o in scene.objects}
    assert [o.label for o in scene.objects] == ["person", "car", "bench"]

    # Person at the optical axis: 10 m straight ahead, heading north (+y).
    person = by_label["person"]
    assert person.depth_valid
    assert person.depth_meters == pytest.approx(DEPTH_M)
    assert [person.position_x, person.position_y, person.position_z] == pytest.approx(
        [1.0, 12.0, 5.0]
    )

    # Car 45 degrees right of the axis (pixel offset == focal length): depth is along the
    # optical axis, so 10 m ahead (north) and 10 m to the right (east).
    car = by_label["car"]
    assert car.depth_valid
    assert [car.position_x, car.position_y, car.position_z] == pytest.approx([11.0, 12.0, 5.0])

    # Bench: no depth return behind it.
    bench = by_label["bench"]
    assert not bench.depth_valid
    assert bench.depth_meters is None
    assert bench.position_x is None

    assert scene.timestamp == CAPTURE_TIME
    assert scene.summary == "2 object(s) with valid depth"
    assert [scene.camera_position_x, scene.camera_position_y, scene.camera_position_z] == [
        1.0,
        2.0,
        5.0,
    ]
    assert scene.img_res == [WIDTH, HEIGHT]


def test_depth_is_sampled_symmetrically_around_the_box_centre(fake_detector):
    color, depth = frames()
    # Background 5 m behind, only in the lower-right quarter around the box centre (320, 240).
    depth[240:260, 320:340] = DEPTH_M + 5.0
    person = Object(id=0, label="person", bbox=[300, 220, 340, 260], confidence=0.9)

    (localized,) = (
        _pipeline(fake_detector([person])).describe_scene(color, depth, POSE, CAPTURE_TIME).objects
    )

    assert localized.depth_meters == pytest.approx(DEPTH_M)
    assert [localized.position_x, localized.position_y, localized.position_z] == pytest.approx(
        [1.0, 12.0, 5.0]
    )


def test_object_elevation_comes_from_its_pixel_row(fake_detector):
    color, depth = frames()
    # Centres 100 px above/below cy at 10 m, focal 200: 10 * 100 / 200 = 5 m off z 5.
    above = Object(id=0, label="person", bbox=[300, 120, 340, 160], confidence=0.9)
    below = Object(id=1, label="car", bbox=[300, 320, 340, 360], confidence=0.9)

    scene = _pipeline(fake_detector([above, below])).describe_scene(
        color, depth, POSE, CAPTURE_TIME
    )

    person, car = scene.objects
    assert [person.position_x, person.position_y, person.position_z] == pytest.approx(
        [1.0, 12.0, 10.0]
    )
    assert [car.position_x, car.position_y, car.position_z] == pytest.approx([1.0, 12.0, 0.0])


def test_camera_offset_moves_objects_and_the_camera_position(fake_detector):
    color, depth = frames()
    # Offset (0.5, 0.2, 0.3) FLU, heading north (forward +y, left -x): camera (0.8, 2.5, 5.3).
    depth_service = DepthProjectionService(CAMERA, camera_offset=(0.5, 0.2, 0.3))
    pipeline = PerceptionPipeline(
        fake_detector(OBJECTS), depth_service, confidence_threshold=DEFAULT_THRESHOLD
    )

    scene = pipeline.describe_scene(color, depth, POSE, CAPTURE_TIME)

    assert [
        scene.camera_position_x,
        scene.camera_position_y,
        scene.camera_position_z,
    ] == pytest.approx([0.8, 2.5, 5.3])
    person = scene.objects[0]
    assert [person.position_x, person.position_y, person.position_z] == pytest.approx(
        [0.8, 12.5, 5.3]
    )


@pytest.mark.parametrize(
    ("roll", "pitch", "person_pos", "car_pos"),
    [
        # Pitch: (f, u) -> (f c + u s, -f s + u c). Person (8.660, 0, -5); car (8.660, -10, -5).
        (0.0, 30.0, [1.0, 10.660, 0.0], [11.0, 10.660, 0.0]),
        # Roll: (l, u) -> (l c - u s, l s + u c). Person unchanged; car (10, -8.660, -5).
        (30.0, 0.0, [1.0, 12.0, 5.0], [9.660, 12.0, 0.0]),
        # Roll then pitch. Car: (10, -8.660, -5) -> (8.660 - 2.5, -8.660, -5 - 4.330).
        (30.0, 30.0, [1.0, 10.660, 0.0], [9.660, 8.160, -4.330]),
    ],
)
def test_objects_are_localized_with_the_full_orientation(
    fake_detector, roll, pitch, person_pos, car_pos
):
    """Expected positions are hand-computed from the body points of person and car.

    Person (on the axis) is (10, 0, 0) and car (45 deg right) is (10, -10, 0), forward/left/up.
    Body to ENU is heading(pitch(roll(p))); heading north maps (f, l, u) to (-l, f, u) before
    adding the drone position (1, 2, 5). Positive pitch is nose down, positive roll is right
    side down. c = cos 30 = 0.8660, s = sin 30 = 0.5.
    """
    color, depth = frames()
    pose = POSE.model_copy(update={"roll": math.radians(roll), "pitch": math.radians(pitch)})

    scene = _pipeline(fake_detector(OBJECTS)).describe_scene(color, depth, pose, CAPTURE_TIME)

    person, car, bench = scene.objects
    assert person.depth_meters == pytest.approx(DEPTH_M)
    assert [person.position_x, person.position_y, person.position_z] == pytest.approx(
        person_pos, abs=1e-3
    )
    assert [car.position_x, car.position_y, car.position_z] == pytest.approx(car_pos, abs=1e-3)
    assert not bench.depth_valid
    assert bench.depth_meters is None
    assert bench.position_x is None
    assert [
        scene.camera_position_x,
        scene.camera_position_y,
        scene.camera_position_z,
    ] == pytest.approx([1.0, 2.0, 5.0])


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
    service = DepthProjectionService(CAMERA)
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
