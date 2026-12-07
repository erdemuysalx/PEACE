"""VisionNode delegates inference to PerceptionPipeline and publishes its result."""

from types import SimpleNamespace

import numpy as np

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
    assert [(o.label, o.depth_valid) for o in scene.objects] == [
        ("person", True),
        ("car", True),
        ("bench", False),
        ("dog", False),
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
