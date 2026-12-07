"""Detection contract: every detector backend yields the same kind of Detections via the pipeline.

The contract tests are parametrised over BACKENDS. Each entry builds a real backend whose
external boundary (model library or client) is faked to emit given raw candidates in pixel
coordinates of the frame; adding a backend means adding one factory.
"""

import math
import sys
import types
from collections.abc import Callable

import numpy as np
import pytest
from pydantic import BaseModel

from peace.backends.detector import ObjectDetector, YoloDetector
from peace.exceptions import InferenceError
from peace.schemas import SceneDescription
from peace.services.depth_service import DepthProjectionService
from peace.services.perception_pipeline import PerceptionPipeline
from peace.vocabulary import LABEL_VOCABULARY
from tests.synthetic_scene import DEPTH_M, FOCAL, HEIGHT, POSE, WIDTH, frames

THRESHOLD = 0.5


class RawDetection(BaseModel):
    """One candidate as a backend's model would emit it, with the box in frame pixels."""

    label: str
    box: tuple[float, float, float, float]
    confidence: float


# Raw candidates on the 640x480 synthetic frame. Only person, car, bench and bus survive.
CONTRACT_SCENE = [
    RawDetection(label="person", box=(300, 220, 340, 260), confidence=0.9),
    RawDetection(label="dog", box=(300, 100, 340, 140), confidence=0.4),
    RawDetection(label="car", box=(500, 220, 540, 260), confidence=0.8),
    RawDetection(label="bench", box=(50, 300, 150, 400), confidence=0.75),
    RawDetection(label="bus", box=(560, 50, 640, 120), confidence=0.7),
    RawDetection(label="bicycle", box=(200, 200, 200, 240), confidence=0.9),
    RawDetection(label="truck", box=(0, 0, 640, 480), confidence=0.95),
]


# ── YOLO boundary fake: a stub `ultralytics` module ──────────────────────────────────────


class _FakeBox:
    """One Ultralytics box: tensors of shape (1, 4) and (1,), here numpy arrays."""

    def __init__(self, raw: RawDetection, cls: int) -> None:
        self.xyxy = np.array([raw.box], dtype=np.float32)
        self.cls = np.array([cls], dtype=np.float32)
        self.conf = np.array([raw.confidence], dtype=np.float32)


class FakeYoloModel:
    """Stand-in for ultralytics.YOLO: fixed class names, canned boxes or a raised error.

    Ignores `conf` (records it instead), so the pipeline's threshold is what drops candidates.
    """

    def __init__(
        self,
        raw: list[RawDetection],
        error: Exception | None = None,
        names: dict[int, str] | None = None,
    ) -> None:
        self.names = dict(enumerate(LABEL_VOCABULARY)) if names is None else names
        self._raw = raw
        self._error = error
        self.predict_kwargs: list[dict] = []

    def predict(self, image: np.ndarray, **kwargs) -> list[types.SimpleNamespace]:
        self.predict_kwargs.append(kwargs)
        if self._error is not None:
            raise self._error
        index = {name: i for i, name in self.names.items()}
        boxes = [_FakeBox(r, index[r.label]) for r in self._raw]
        return [types.SimpleNamespace(boxes=boxes, names=self.names)]


def install_ultralytics(monkeypatch: pytest.MonkeyPatch, model: FakeYoloModel) -> None:
    """Install a stub `ultralytics` module whose YOLO(...) returns the given fake model."""
    module = types.ModuleType("ultralytics")
    module.YOLO = lambda *args, **kwargs: model
    monkeypatch.setitem(sys.modules, "ultralytics", module)


@pytest.fixture
def stub_ultralytics(monkeypatch: pytest.MonkeyPatch) -> Callable[[FakeYoloModel], None]:
    """Installer for the stub `ultralytics` module, undone after the test."""
    return lambda model: install_ultralytics(monkeypatch, model)


def _yolo_backend(
    monkeypatch: pytest.MonkeyPatch, raw: list[RawDetection], error: Exception | None
) -> ObjectDetector:
    install_ultralytics(monkeypatch, FakeYoloModel(raw, error))
    return YoloDetector(model_path="fake.pt", confidence_threshold=THRESHOLD)


# ── Contract tests, parametrised over backends ───────────────────────────────────────────

# Each factory fakes its backend's boundary (via monkeypatch) to emit the raw candidates.
BACKENDS: dict[
    str, Callable[[pytest.MonkeyPatch, list[RawDetection], Exception | None], ObjectDetector]
] = {"yolo": _yolo_backend}

BackendFactory = Callable[..., ObjectDetector]


@pytest.fixture(params=sorted(BACKENDS))
def make_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> BackendFactory:
    """Factory for the parametrised backend, faked at its boundary to emit raw candidates."""
    factory = BACKENDS[request.param]
    return lambda raw, error=None: factory(monkeypatch, raw, error)


def _describe(detector: ObjectDetector, color: np.ndarray, depth: np.ndarray) -> SceneDescription:
    height, width = color.shape[:2]
    depth_service = DepthProjectionService(
        fx=FOCAL, fy=FOCAL, cx=width / 2, cy=height / 2, width=width, height=height
    )
    pipeline = PerceptionPipeline(detector, depth_service, confidence_threshold=THRESHOLD)
    return pipeline.describe_scene(color, depth, **POSE)


@pytest.fixture
def contract_scene(make_backend: BackendFactory) -> SceneDescription:
    detector = make_backend(CONTRACT_SCENE)
    assert detector.is_ready, detector.error_message
    return _describe(detector, *frames())


def test_labels_are_in_the_vocabulary(contract_scene):
    assert contract_scene.objects
    assert all(o.label in LABEL_VOCABULARY for o in contract_scene.objects)


def test_confidence_is_in_unit_interval(contract_scene):
    assert all(0.0 <= o.confidence <= 1.0 for o in contract_scene.objects)


def test_boxes_are_integer_pixels_inside_the_frame(contract_scene):
    for o in contract_scene.objects:
        x1, y1, x2, y2 = o.bbox
        assert all(type(v) is int for v in o.bbox), o
        assert 0 <= x1 < x2 <= WIDTH - 1, o
        assert 0 <= y1 < y2 <= HEIGHT - 1, o


def test_sub_threshold_degenerate_and_oversized_candidates_are_absent(contract_scene):
    assert [o.label for o in contract_scene.objects] == ["person", "car", "bench", "bus"]


def test_ids_are_contiguous_from_zero(contract_scene):
    assert [o.id for o in contract_scene.objects] == list(range(len(contract_scene.objects)))


def test_depth_projection_yields_expected_world_positions(contract_scene):
    by_label = {o.label: o for o in contract_scene.objects}
    # Tolerance absorbs a pixel of box quantisation (about 0.05 m at 10 m, focal 200 px).
    assert by_label["person"].depth_valid
    assert by_label["person"].world_pos == pytest.approx([1.0, 12.0, 5.0], abs=0.1)
    # Car 45 degrees right of the optical axis (pixel offset == focal length).
    offset = DEPTH_M / math.sqrt(2)
    assert by_label["car"].depth_valid
    assert by_label["car"].world_pos == pytest.approx([1.0 - offset, 2.0 + offset, 5.0], abs=0.1)
    assert not by_label["bench"].depth_valid


def test_failing_backend_raises_inference_error(make_backend):
    detector = make_backend(CONTRACT_SCENE, RuntimeError("model crashed"))

    with pytest.raises(InferenceError):
        _describe(detector, *frames())


# ── YOLO-specific cases ──────────────────────────────────────────────────────────────────


def test_yolo_with_non_coco_class_names_is_not_ready(stub_ultralytics):
    stub_ultralytics(FakeYoloModel([], names={0: "person", 1: "drone", 2: "human"}))

    detector = YoloDetector(model_path="custom.pt")

    assert not detector.is_ready
    assert detector.error_message is not None
    assert "drone" in detector.error_message
    assert "human" in detector.error_message
    assert "'person'" not in detector.error_message


def test_yolo_native_threshold_is_the_configured_confidence_threshold(stub_ultralytics):
    model = FakeYoloModel(CONTRACT_SCENE)
    stub_ultralytics(model)

    YoloDetector(model_path="fake.pt", confidence_threshold=0.3).detect(frames()[0])

    assert model.predict_kwargs[0]["conf"] == 0.3


def test_yolo_float_boxes_beyond_the_frame_are_truncated_and_clipped(stub_ultralytics):
    raw = [RawDetection(label="car", box=(600.7, 400.2, 700.0, 500.0), confidence=0.9)]
    stub_ultralytics(FakeYoloModel(raw))

    scene = _describe(YoloDetector(model_path="fake.pt"), *frames())

    assert [o.bbox for o in scene.objects] == [[600, 400, WIDTH - 1, HEIGHT - 1]]


@pytest.mark.parametrize(("width", "height", "kept"), [(640, 480, False), (1920, 1080, True)])
def test_oversized_box_rule_uses_the_input_frame_size(stub_ultralytics, width, height, kept):
    # 630x470 covers 96% of a 640x480 frame but only 14% of a 1920x1080 frame.
    raw = [RawDetection(label="car", box=(0, 0, 630, 470), confidence=0.9)]
    stub_ultralytics(FakeYoloModel(raw))
    color = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), 10.0, dtype=np.float32)

    scene = _describe(YoloDetector(model_path="fake.pt"), color, depth)

    assert [o.label for o in scene.objects] == (["car"] if kept else [])
