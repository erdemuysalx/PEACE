"""PeaceSettings: backend selection and the single confidence threshold."""

import pytest
from pydantic import ValidationError

from peace.core.config import PeaceSettings


def _settings_from(tmp_path, lines: list[str]) -> PeaceSettings:
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return PeaceSettings(_env_file=env_file)


@pytest.mark.parametrize("backend", ["yolo", "vlm"])
def test_accepts_known_backends(tmp_path, backend):
    assert _settings_from(tmp_path, [f"VISION_BACKEND={backend}"]).vision_backend == backend


def test_defaults_to_vlm_and_threshold_half():
    settings = PeaceSettings(_env_file=None)

    assert settings.vision_backend == "vlm"
    assert settings.vision_confidence_threshold == 0.5


def test_rejects_unknown_backend(tmp_path):
    with pytest.raises(ValidationError, match="vision_backend"):
        _settings_from(tmp_path, ["VISION_BACKEND=foo"])


@pytest.mark.parametrize("line", ["USE_YOLO=True", "YOLO_CONFIDENCE_THRESHOLD=0.5"])
def test_rejects_removed_keys(tmp_path, line):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _settings_from(tmp_path, [line])
