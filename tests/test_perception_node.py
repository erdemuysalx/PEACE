"""PerceptionNode delegates inference to PerceptionPipeline and publishes its result."""

from types import SimpleNamespace

import numpy as np
import pytest

from peace.core.config import PeaceSettings
from peace.schemas import SceneDescription
from tests.synthetic_scene import CAPTURE_TIME, FOCAL, HEIGHT, OBJECTS, POSE, WIDTH, frames


def _perception_node(monkeypatch, detector, **settings):
    from peace.nodes import perception

    monkeypatch.setattr(
        perception, "get_settings", lambda: PeaceSettings(_env_file=None, **settings)
    )
    node = perception.PerceptionNode(detector=detector)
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
    scene = SceneDescription.model_validate_json(published.data)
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
        topic_scene_description="/x/scene",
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


class _Clock:
    """Stand-in for the time module whose wall clock only moves when told to."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now


class _DeferredWorkerPool:
    """Stand-in for the inference worker pool that holds the submitted job until run()."""

    def submit(self, fn, *args) -> None:
        self.job = (fn, args)

    def run(self) -> None:
        fn, args = self.job
        fn(*args)


def test_scene_timestamp_is_the_frame_capture_time_not_the_publish_time(
    ros_stubs, monkeypatch, fake_detector
):
    from peace.nodes import perception

    clock = _Clock(CAPTURE_TIME)
    detector = fake_detector(OBJECTS)
    detect = detector.detect

    def slow_detect(image: np.ndarray):
        clock.now += 30.0
        return detect(image)

    detector.detect = slow_detect
    node = _perception_node(monkeypatch, detector)
    monkeypatch.setattr(perception, "time", clock)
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
    clock.now += 5.0
    deferred.run()

    published = node.publishers["/agent/perception/scene"].publish.call_args.args[0]
    scene = SceneDescription.model_validate_json(published.data)
    assert clock.now == CAPTURE_TIME + 35.0
    assert scene.timestamp == CAPTURE_TIME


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


@pytest.mark.parametrize(
    ("api_key", "headers"), [("", {}), ("secret", {"Authorization": "Bearer secret"})]
)
def test_vlm_client_uses_configured_timeout_and_auth_only_with_api_key(
    ros_stubs, monkeypatch, api_key, headers
):
    from peace import llm
    from peace.nodes import perception

    clients: list[dict] = []
    monkeypatch.setattr(llm, "Client", lambda **kwargs: clients.append(kwargs) or kwargs)
    monkeypatch.setattr(perception, "VlmDetector", type("VlmDetector", (_RecordingDetector,), {}))
    settings = PeaceSettings(_env_file=None, detector="vlm", vlm_timeout=7, ollama_api_key=api_key)
    monkeypatch.setattr(perception, "get_settings", lambda: settings)

    node = perception.PerceptionNode()

    assert clients == [{"host": settings.ollama_endpoint, "headers": headers, "timeout": 7}]
    assert node._detector.kwargs["client"] is clients[0]
