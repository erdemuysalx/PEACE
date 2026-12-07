"""VisionNode delegates inference to PerceptionPipeline and publishes its result."""

from types import SimpleNamespace

import numpy as np
import pytest

from peace.core.config import PeaceSettings
from peace.schemas import SceneDescription
from tests.synthetic_scene import DETECTIONS, FOCAL, HEIGHT, POSE, WIDTH, frames


def _vision_node(monkeypatch, detector):
    from peace.nodes import vision

    monkeypatch.setattr(vision, "get_settings", lambda: PeaceSettings(_env_file=None))
    node = vision.VisionNode(detector=detector)
    camera_info = SimpleNamespace(
        k=[FOCAL, 0.0, WIDTH / 2, 0.0, FOCAL, HEIGHT / 2, 0.0, 0.0, 1.0],
        width=WIDTH,
        height=HEIGHT,
    )
    node._camera_info_cb(camera_info)
    return node


def test_publishes_pipeline_scene_and_annotated_image(ros_stubs, monkeypatch, fake_detector):
    node = _vision_node(monkeypatch, fake_detector(DETECTIONS))
    color, depth = frames()

    node._run_inference(color, depth, *POSE.values())

    published = node.publishers["/agent/vision/detections"].publish.call_args.args[0]
    scene = SceneDescription.model_validate_json(published.data)
    assert [(o.id, o.label, o.depth_valid) for o in scene.objects] == [
        (0, "person", True),
        (1, "car", True),
        (2, "bench", False),
    ]
    assert scene.summary == "2 object(s) with valid depth"

    node.publishers["/agent/vision/annotated_img"].publish.assert_called_once()
    annotated = node._bridge.cv2_to_imgmsg.call_args.args[0]
    assert annotated.shape == color.shape
    assert not np.array_equal(annotated, color)


def test_detector_failure_publishes_nothing(ros_stubs, monkeypatch, fake_detector):
    node = _vision_node(monkeypatch, fake_detector([], error=RuntimeError("boom")))
    color, depth = frames()

    node._run_inference(color, depth, *POSE.values())

    node.publishers["/agent/vision/detections"].publish.assert_not_called()
    node.publishers["/agent/vision/annotated_img"].publish.assert_not_called()


class _RecordingBackend:
    """Stand-in for YoloDetector / VlmDetector that records its constructor arguments."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    is_ready = True
    error_message = None


@pytest.mark.parametrize(
    ("backend", "detector_attr"), [("yolo", "YoloDetector"), ("vlm", "VlmDetector")]
)
def test_builds_and_logs_the_configured_backend(ros_stubs, monkeypatch, backend, detector_attr):
    from peace.nodes import vision

    built: dict[str, type] = {}
    for attr in ("YoloDetector", "VlmDetector"):
        built[attr] = type(attr, (_RecordingBackend,), {})
        monkeypatch.setattr(vision, attr, built[attr])
    settings = PeaceSettings(_env_file=None, vision_backend=backend)
    monkeypatch.setattr(vision, "get_settings", lambda: settings)

    node = vision.VisionNode()

    assert type(node._detector) is built[detector_attr]
    ready_log = node.get_logger().info.call_args.args[0]
    assert f"backend={backend}" in ready_log


def test_yolo_native_cutoff_is_the_shared_threshold(ros_stubs, monkeypatch):
    from peace.nodes import vision

    monkeypatch.setattr(vision, "YoloDetector", type("YoloDetector", (_RecordingBackend,), {}))
    settings = PeaceSettings(_env_file=None, vision_backend="yolo", vision_confidence_threshold=0.3)
    monkeypatch.setattr(vision, "get_settings", lambda: settings)

    node = vision.VisionNode()

    assert node._detector.kwargs["confidence_threshold"] == 0.3


@pytest.mark.parametrize(
    ("api_key", "headers"), [("", {}), ("secret", {"Authorization": "Bearer secret"})]
)
def test_vlm_client_uses_configured_timeout_and_auth_only_with_api_key(
    ros_stubs, monkeypatch, api_key, headers
):
    from peace.backends import llm
    from peace.nodes import vision

    clients: list[dict] = []
    monkeypatch.setattr(llm, "Client", lambda **kwargs: clients.append(kwargs) or kwargs)
    monkeypatch.setattr(vision, "VlmDetector", type("VlmDetector", (_RecordingBackend,), {}))
    settings = PeaceSettings(
        _env_file=None, vision_backend="vlm", vision_model_timeout=7, ollama_api_key=api_key
    )
    monkeypatch.setattr(vision, "get_settings", lambda: settings)

    node = vision.VisionNode()

    assert clients == [{"host": settings.ollama_endpoint, "headers": headers, "timeout": 7}]
    assert node._detector.kwargs["client"] is clients[0]
