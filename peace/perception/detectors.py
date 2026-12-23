"""Detectors: models that turn one camera frame into Objects (YOLO and a VLM)."""

import base64
import logging
from typing import Annotated, Any, Protocol, runtime_checkable

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from peace.exceptions import InferenceError
from peace.large_model import LargeModel
from peace.perception.vocabulary import LABEL_VOCABULARY, normalize_label
from peace.schemas import Object

logger = logging.getLogger(__name__)

MAX_BOX_AREA_FRACTION = 0.95
VLM_BOX_SCALE = 1000


@runtime_checkable
class Detector(Protocol):
    """Interface for every detector."""

    def detect(self, image: np.ndarray) -> list[Object]:
        """Run object detection on a BGR frame and return the Objects found."""
        ...

    @property
    def is_ready(self) -> bool:
        """Return True if the detector is initialised and ready to use."""
        ...

    @property
    def error_message(self) -> str | None:
        """Return the initialisation error message, or None if the detector is ready."""
        ...


def clip_and_filter_boxes(objects: list[Object], width: int, height: int) -> list[Object]:
    """Clip boxes to the frame and drop degenerate or implausibly large ones.

    Args:
        objects: Objects with pixel `[x1, y1, x2, y2]` boxes in the frame.
        width: Width of the frame the boxes refer to, in pixels.
        height: Height of the frame the boxes refer to, in pixels.

    Returns:
        The objects, in order, whose box clipped to `[0, width - 1] x [0, height - 1]`
        has x2 > x1, y2 > y1 and covers at most MAX_BOX_AREA_FRACTION of the frame area.
    """
    kept: list[Object] = []
    for obj in objects:
        x1, y1, x2, y2 = obj.bbox
        x1, x2 = (min(max(x, 0), width - 1) for x in (x1, x2))
        y1, y2 = (min(max(y, 0), height - 1) for y in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        if (x2 - x1) * (y2 - y1) > MAX_BOX_AREA_FRACTION * width * height:
            continue
        kept.append(obj.model_copy(update={"bbox": [x1, y1, x2, y2]}))
    return kept


def vlm_box_to_pixels(box: list[int], width: int, height: int) -> list[int]:
    """Convert a VLM `[x1, y1, x2, y2]` box on the 0-VLM_BOX_SCALE scale to frame pixels.

    Args:
        box: Box on the 0-VLM_BOX_SCALE normalised scale.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        The box in integer pixel coordinates of the frame, not yet clipped.
    """
    x1, y1, x2, y2 = box
    return [
        round(x1 * width / VLM_BOX_SCALE),
        round(y1 * height / VLM_BOX_SCALE),
        round(x2 * width / VLM_BOX_SCALE),
        round(y2 * height / VLM_BOX_SCALE),
    ]


class YoloDetector:
    """YOLO detector backed by the Ultralytics library.

    Model weights are auto-downloaded on first use when given a model name
    such as 'yolov8n.pt'. Alternatively pass a local path to a .pt file. The model is
    not ready unless every one of its class names is in the label vocabulary.
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        """Load the YOLO model weights and check its class names against the vocabulary.

        Args:
            model_path: Model name or path to a .pt file.
            confidence_threshold: Minimum confidence YOLO keeps during NMS; set it to the shared
                confidence threshold. Objects at or above it are still filtered downstream.
            device: Torch device for inference.
        """
        self._conf = confidence_threshold
        self._device = device
        self._model: Any = None
        self._error: str | None = None

        try:
            from ultralytics import YOLO

            model = YOLO(model_path)
        except Exception as e:
            logger.exception("YOLO init failed")
            self._error = f"YOLO init failed: {e}"
            return

        unknown = sorted(set(model.names.values()) - set(LABEL_VOCABULARY))
        if unknown:
            self._error = (
                f"YOLO init failed: YOLO model class names not in the label vocabulary: {unknown}"
            )
            return
        self._model = model

    @property
    def is_ready(self) -> bool:
        """Return True if the YOLO model loaded successfully."""
        return self._model is not None

    @property
    def error_message(self) -> str | None:
        """Return the model load error, or None if the model loaded successfully."""
        return self._error

    def detect(self, image: np.ndarray) -> list[Object]:
        """Run YOLO inference on a BGR image and return contract-compliant Objects.

        Args:
            image: BGR frame (H x W x 3, uint8).

        Returns:
            Objects with vocabulary labels, confidence in [0, 1] and integer pixel boxes
            clipped and filtered by `clip_and_filter_boxes`; empty if the model is not ready.

        Raises:
            InferenceError: If prediction fails.
        """
        if not self.is_ready:
            return []

        try:
            results = self._model.predict(
                image, conf=self._conf, device=self._device, verbose=False
            )[0]
        except Exception as e:
            raise InferenceError(f"YOLO prediction failed: {e}") from e

        objects: list[Object] = []
        for i, box in enumerate(results.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            objects.append(
                Object(
                    id=i,
                    label=results.names[int(box.cls[0])],
                    bbox=[x1, y1, x2, y2],
                    confidence=float(box.conf[0]),
                )
            )

        return clip_and_filter_boxes(objects, width=image.shape[1], height=image.shape[0])


class _VlmObject(BaseModel):
    """One object as the VLM reports it: box on a 0-1000 normalised scale, no id."""

    label: str = Field(json_schema_extra={"enum": list(LABEL_VOCABULARY)})
    bbox: list[Annotated[int, Field(ge=0, le=VLM_BOX_SCALE)]] = Field(
        min_length=4, max_length=4, description="[x1, y1, x2, y2] on a 0-1000 scale"
    )
    confidence: float = Field(ge=0.0, le=1.0)


class _VlmResponse(BaseModel):
    """The VLM's structured-output response."""

    objects: list[_VlmObject]


# Items inlined rather than referenced via $defs: `$ref` support varies across servers.
_VLM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "objects": {"type": "array", "items": _VlmObject.model_json_schema()},
    },
    "required": ["objects"],
}

VLM_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {"name": "objects", "schema": _VLM_RESPONSE_SCHEMA, "strict": False},
}


class VlmDetector:
    """Vision-language model detector using structured output on an OpenAI-compatible server.

    The model reports vocabulary labels and boxes on a 0-1000 normalised scale; Objects
    are converted to the shared contract (pixel boxes in the input frame) before returning.
    """

    def __init__(self, large_model: LargeModel, system_prompt: str) -> None:
        """Store the VLM and the prompt sent with each frame.

        Args:
            large_model: The VLM, reached on its inference server.
            system_prompt: Prompt sent with each frame.
        """
        self._large_model = large_model
        self._system_prompt = system_prompt

    @property
    def is_ready(self) -> bool:
        """Return True if the server listed the VLM at startup."""
        return self._large_model.is_ready

    @property
    def error_message(self) -> str | None:
        """Return why the server can't serve the VLM, or None if the VLM is ready."""
        if self.is_ready:
            return None
        available = ", ".join(self._large_model.available_models) or "none"
        return (
            f"VLM_MODEL '{self._large_model.model}' not listed at VLM_BASE_URL "
            f"{self._large_model.base_url}. Available: {available}"
        )

    def detect(self, image: np.ndarray) -> list[Object]:
        """Send a BGR image to the VLM and return contract-compliant Objects.

        Args:
            image: BGR frame (H x W x 3, uint8).

        Returns:
            Objects with vocabulary labels, confidence in [0, 1] and integer pixel boxes
            clipped and filtered by `clip_and_filter_boxes`; objects whose label is not in the
            vocabulary are dropped with a warning. Empty if the model is not ready.

        Raises:
            ReplyCutOffError: If the reply was cut off at the VLM's token limit.
            InferenceError: If the call fails or the response is not valid JSON matching the
                response schema.
        """
        if not self.is_ready:
            return []

        _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        image_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        content = self._large_model.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._system_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                    ],
                }
            ],
            response_format=VLM_RESPONSE_FORMAT,
        )

        try:
            parsed = _VlmResponse.model_validate_json(content)
        except ValidationError as e:
            raise InferenceError(f"VLM returned unparseable output: {e}") from e

        height, width = image.shape[:2]
        objects: list[Object] = []
        for det in parsed.objects:
            label = normalize_label(det.label)
            if label not in LABEL_VOCABULARY:
                logger.warning("Dropping VLM object with out-of-vocabulary label %r", det.label)
                continue
            objects.append(
                Object(
                    id=len(objects),
                    label=label,
                    bbox=vlm_box_to_pixels(det.bbox, width, height),
                    confidence=det.confidence,
                )
            )

        return clip_and_filter_boxes(objects, width=width, height=height)
