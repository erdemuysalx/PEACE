"""Detector contract: every detector yields the same kind of Objects via the pipeline.

The contract tests are parametrised over DETECTORS. Each entry builds a real detector whose
external boundary (model library or client) is faked to emit given raw candidates in pixel
coordinates of the frame; adding a detector means adding one factory.
"""

import base64
import json
import logging
import sys
import types
from collections.abc import Callable

import cv2
import numpy as np
import pytest
from pydantic import BaseModel

from peace.exceptions import InferenceError, ReplyCutOffError
from peace.large_model import LargeModel
from peace.perception.depth_projection import CameraIntrinsics, DepthProjectionService
from peace.perception.detectors import Detector, VlmDetector, YoloDetector
from peace.perception.pipeline import PerceptionPipeline
from peace.perception.vocabulary import LABEL_VOCABULARY
from peace.schemas import Scene
from peace.system_prompts import get_vlm_detector_prompt
from tests.fake_openai import FakeOpenAI
from tests.synthetic_scene import CAPTURE_TIME, FOCAL, HEIGHT, POSE, WIDTH, frames

THRESHOLD = 0.5


class RawObject(BaseModel):
    """One candidate as a detector's model would emit it, with the box in frame pixels."""

    label: str
    box: tuple[float, float, float, float]
    confidence: float


# Raw candidates on the 640x480 synthetic frame. Only person, car, bench and bus survive.
CONTRACT_SCENE = [
    RawObject(label="person", box=(300, 220, 340, 260), confidence=0.9),
    RawObject(label="dog", box=(300, 100, 340, 140), confidence=0.4),
    RawObject(label="car", box=(500, 220, 540, 260), confidence=0.8),
    RawObject(label="bench", box=(50, 300, 150, 400), confidence=0.75),
    RawObject(label="bus", box=(560, 50, 640, 120), confidence=0.7),
    RawObject(label="bicycle", box=(200, 200, 200, 240), confidence=0.9),
    RawObject(label="truck", box=(0, 0, 640, 480), confidence=0.95),
]


# ── YOLO boundary fake: a stub `ultralytics` module ──────────────────────────────────────


class _FakeBox:
    """One Ultralytics box: tensors of shape (1, 4) and (1,), here numpy arrays."""

    def __init__(self, raw: RawObject, cls: int) -> None:
        self.xyxy = np.array([raw.box], dtype=np.float32)
        self.cls = np.array([cls], dtype=np.float32)
        self.conf = np.array([raw.confidence], dtype=np.float32)


class FakeYoloModel:
    """Stand-in for ultralytics.YOLO: fixed class names, canned boxes or a raised error.

    Ignores `conf` (records it instead), so the pipeline's threshold is what drops candidates.
    """

    def __init__(
        self,
        raw: list[RawObject],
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


def _yolo_detector(
    monkeypatch: pytest.MonkeyPatch, raw: list[RawObject], error: Exception | None
) -> Detector:
    install_ultralytics(monkeypatch, FakeYoloModel(raw, error))
    return YoloDetector(model_path="fake.pt", confidence_threshold=THRESHOLD)


# ── VLM boundary fake: an `openai` client under a LargeModel ────────────────────────────

VLM_MODEL = "gemma4:latest"


def vlm_content(raw: list[RawObject], width: int = WIDTH, height: int = HEIGHT) -> str:
    """Return the VLM JSON response for pixel candidates, boxes rescaled to 0-1000."""
    scale = (1000 / width, 1000 / height, 1000 / width, 1000 / height)
    objects = [
        {
            "label": r.label,
            "bbox": [round(v * s) for v, s in zip(r.box, scale, strict=True)],
            "confidence": r.confidence,
        }
        for r in raw
    ]
    return json.dumps({"objects": objects})


def fake_openai(content: str | Exception, ids: list[str] | Exception | None = None) -> FakeOpenAI:
    """A fake `openai` client listing the VLM and replying with `content` (or raising it)."""
    return FakeOpenAI(ids=[VLM_MODEL] if ids is None else ids, content=content)


def make_vlm(client: FakeOpenAI) -> VlmDetector:
    large_model = LargeModel(client, model=VLM_MODEL, temperature=0.1, max_tokens=800)
    return VlmDetector(large_model, system_prompt="detect")


def _vlm_detector(
    monkeypatch: pytest.MonkeyPatch, raw: list[RawObject], error: Exception | None
) -> Detector:
    return make_vlm(fake_openai(vlm_content(raw) if error is None else error))


# ── Contract tests, parametrised over detectors ───────────────────────────────────────────

# Each factory fakes its detector's boundary (via monkeypatch) to emit the raw candidates.
DETECTORS: dict[
    str, Callable[[pytest.MonkeyPatch, list[RawObject], Exception | None], Detector]
] = {"yolo": _yolo_detector, "vlm": _vlm_detector}

DetectorFactory = Callable[..., Detector]


@pytest.fixture(params=sorted(DETECTORS))
def make_detector(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> DetectorFactory:
    """Factory for the parametrised detector, faked at its boundary to emit raw candidates."""
    factory = DETECTORS[request.param]
    return lambda raw, error=None: factory(monkeypatch, raw, error)


def _describe(detector: Detector, color: np.ndarray, depth: np.ndarray) -> Scene:
    height, width = color.shape[:2]
    depth_service = DepthProjectionService(
        CameraIntrinsics(
            fx=FOCAL, fy=FOCAL, cx=width / 2, cy=height / 2, width=width, height=height
        )
    )
    pipeline = PerceptionPipeline(detector, depth_service, confidence_threshold=THRESHOLD)
    return pipeline.describe_scene(color, depth, POSE, CAPTURE_TIME)


@pytest.fixture
def contract_scene(make_detector: DetectorFactory) -> Scene:
    detector = make_detector(CONTRACT_SCENE)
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


def test_depth_projection_yields_expected_local_frame_positions(contract_scene):
    by_label = {o.label: o for o in contract_scene.objects}
    # Tolerance absorbs a pixel of box quantisation (about 0.05 m at 10 m, focal 200 px).
    assert by_label["person"].depth_valid
    assert [
        by_label["person"].position_x,
        by_label["person"].position_y,
        by_label["person"].position_z,
    ] == pytest.approx([1.0, 12.0, 5.0], abs=0.1)
    # Car 45 degrees right of the optical axis (pixel offset == focal length): depth is along
    # the axis, so 10 m ahead (north) and 10 m to the right (east).
    assert by_label["car"].depth_valid
    assert [
        by_label["car"].position_x,
        by_label["car"].position_y,
        by_label["car"].position_z,
    ] == pytest.approx([11.0, 12.0, 5.0], abs=0.1)
    assert not by_label["bench"].depth_valid
    assert by_label["bench"].position_x is None


def test_failing_detector_raises_inference_error(make_detector):
    detector = make_detector(CONTRACT_SCENE, RuntimeError("model crashed"))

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
    raw = [RawObject(label="car", box=(600.7, 400.2, 700.0, 500.0), confidence=0.9)]
    stub_ultralytics(FakeYoloModel(raw))

    scene = _describe(YoloDetector(model_path="fake.pt"), *frames())

    assert [o.bbox for o in scene.objects] == [[600, 400, WIDTH - 1, HEIGHT - 1]]


@pytest.mark.parametrize(("width", "height", "kept"), [(640, 480, False), (1920, 1080, True)])
def test_oversized_box_rule_uses_the_input_frame_size(stub_ultralytics, width, height, kept):
    # 630x470 covers 96% of a 640x480 frame but only 14% of a 1920x1080 frame.
    raw = [RawObject(label="car", box=(0, 0, 630, 470), confidence=0.9)]
    stub_ultralytics(FakeYoloModel(raw))
    color = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), 10.0, dtype=np.float32)

    scene = _describe(YoloDetector(model_path="fake.pt"), color, depth)

    assert [o.label for o in scene.objects] == (["car"] if kept else [])


# ── VLM-specific cases ───────────────────────────────────────────────────────────────────

_LEGACY_VLM_LABELS = ("human", "vehicle", "building", "tower", "signage", "doorway", "obstacle")


def _vlm_scene(objects: list[dict], width: int = WIDTH, height: int = HEIGHT) -> Scene:
    detector = make_vlm(fake_openai(json.dumps({"objects": objects})))
    color = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), 10.0, dtype=np.float32)
    return _describe(detector, color, depth)


def test_vlm_sends_one_user_message_with_the_prompt_and_the_frame_as_a_jpeg_data_url():
    client = fake_openai(vlm_content([]))
    image = frames()[0]

    make_vlm(client).detect(image)

    (request,) = client.requests
    assert set(request) == {
        "model",
        "messages",
        "temperature",
        "max_completion_tokens",
        "response_format",
    }
    (message,) = request["messages"]
    assert message["role"] == "user"
    text, image_part = message["content"]
    assert text == {"type": "text", "text": "detect"}
    assert image_part["type"] == "image_url"
    url = image_part["image_url"]["url"]
    prefix = "data:image/jpeg;base64,"
    assert url.startswith(prefix)
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(url[len(prefix) :]), np.uint8), 1)
    assert decoded.shape == image.shape


def test_vlm_requests_the_objects_schema_as_a_non_strict_json_schema_response_format():
    client = fake_openai(vlm_content([]))

    make_vlm(client).detect(frames()[0])

    response_format = client.requests[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is False
    schema = response_format["json_schema"]["schema"]
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert schema["required"] == ["objects"]
    items = schema["properties"]["objects"]["items"]
    assert items["properties"]["label"]["enum"] == list(LABEL_VOCABULARY)
    bbox = items["properties"]["bbox"]
    assert bbox["minItems"] == bbox["maxItems"] == 4
    assert bbox["items"] == {"type": "integer", "minimum": 0, "maximum": 1000}
    assert items["properties"]["confidence"]["minimum"] == 0
    assert items["properties"]["confidence"]["maximum"] == 1
    assert "id" not in items["properties"]


def test_vlm_failed_call_raises_inference_error():
    detector = make_vlm(fake_openai(ConnectionError("connection refused")))

    with pytest.raises(InferenceError, match="Chat completion failed: connection refused"):
        detector.detect(frames()[0])


@pytest.mark.parametrize("content", ['{"objects": [{"label": "car", "bbox": [1, 2', None])
def test_vlm_reply_cut_off_at_the_token_limit_raises_the_cut_off_error_instead_of_a_scene(
    content,
):
    client = fake_openai(content)
    client.finish_reason = "length"
    detector = make_vlm(client)

    with pytest.raises(
        ReplyCutOffError, match=r"^The answer was cut off at the token limit \(800 tokens\)$"
    ):
        _describe(detector, *frames())


@pytest.mark.parametrize(
    ("ids", "ready"), [([VLM_MODEL], True), (["gemma4"], False), (ConnectionError("down"), False)]
)
def test_vlm_is_ready_follows_its_large_model(ids, ready):
    client = fake_openai(vlm_content(CONTRACT_SCENE), ids=ids)

    detector = make_vlm(client)

    assert detector.is_ready is ready
    assert (detector.detect(frames()[0]) != []) is ready
    assert len(client.requests) == (1 if ready else 0)


def _not_listed(available: str) -> str:
    return (
        f"VLM_MODEL '{VLM_MODEL}' not listed at VLM_BASE_URL http://llama:8080/v1. "
        f"Available: {available}"
    )


@pytest.mark.parametrize(
    ("ids", "error"),
    [
        ([VLM_MODEL], None),
        (["gemma4", "qwen3:8b"], _not_listed("gemma4, qwen3:8b")),
        (ConnectionError("down"), _not_listed("none")),
    ],
)
def test_vlm_error_message_names_the_model_the_server_and_the_ids_it_lists(ids, error):
    client = FakeOpenAI(ids=ids, base_url="http://llama:8080/v1/")

    assert make_vlm(client).error_message == error


def test_vlm_out_of_vocabulary_label_drops_only_that_object(caplog):
    objects = [
        {"label": "human", "bbox": [100, 100, 200, 200], "confidence": 0.9},
        {"label": "car", "bbox": [500, 500, 600, 600], "confidence": 0.9},
    ]

    with caplog.at_level(logging.WARNING):
        scene = _vlm_scene(objects)

    assert [o.label for o in scene.objects] == ["car"]
    assert any(r.levelno == logging.WARNING and "human" in r.getMessage() for r in caplog.records)


def test_vlm_normalised_box_maps_to_frame_pixels_then_is_clipped():
    objects = [{"label": "car", "bbox": [500, 500, 750, 1000], "confidence": 0.9}]

    scene = _vlm_scene(objects, width=1920, height=1080)

    assert [o.bbox for o in scene.objects] == [[960, 540, 1440, 1079]]


def test_vlm_padded_mixed_case_label_is_normalised():
    objects = [{"label": " Person ", "bbox": [100, 100, 200, 200], "confidence": 0.9}]

    scene = _vlm_scene(objects)

    assert [o.label for o in scene.objects] == ["person"]


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"objects": [{"label": "car", "bbox": [1, 2, 3], "confidence": 0.9}]}',
        '{"objects": [{"label": "car", "bbox": [1, 2, 3, 4], "confidence": 1.5}]}',
        '{"objects": [{"label": "car", "bbox": [1, 2, 3, 4]}]}',
        '{"detections": []}',
        "",
    ],
)
def test_vlm_malformed_or_schema_violating_response_raises_inference_error(content):
    detector = make_vlm(fake_openai(content))

    with pytest.raises(InferenceError):
        _describe(detector, *frames())


def test_vlm_prompt_lists_the_vocabulary_without_legacy_fields():
    prompt = get_vlm_detector_prompt()

    for label in LABEL_VOCABULARY:
        assert label in prompt
    assert "summary" not in prompt
    assert "{{" not in prompt and "}}" not in prompt
    assert "{label_vocabulary}" not in prompt
    words = set(prompt.lower().replace(",", " ").replace(".", " ").split())
    assert not words & set(_LEGACY_VLM_LABELS)
    assert "1000" in prompt
