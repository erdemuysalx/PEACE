"""PeaceSettings: detector selection and the single confidence threshold."""

import re

import pytest
from pydantic import ValidationError

from peace.core.config import PeaceSettings


def _settings_from(tmp_path, lines: list[str]) -> PeaceSettings:
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return PeaceSettings(_env_file=env_file)


@pytest.mark.parametrize("detector", ["yolo", "vlm"])
def test_accepts_known_detectors(tmp_path, detector):
    assert _settings_from(tmp_path, [f"DETECTOR={detector}"]).detector == detector


def test_defaults_to_vlm_and_threshold_half():
    settings = PeaceSettings(_env_file=None)

    assert settings.detector == "vlm"
    assert settings.detector_confidence_threshold == 0.5


def test_rejects_unknown_detector(tmp_path):
    with pytest.raises(ValidationError, match="detector"):
        _settings_from(tmp_path, ["DETECTOR=foo"])


@pytest.mark.parametrize(
    "line",
    [
        "USE_YOLO=True",
        "YOLO_CONFIDENCE_THRESHOLD=0.5",
        "VISION_BACKEND=yolo",
        "VISION_CONFIDENCE_THRESHOLD=0.5",
        "VISION_MODEL=llava:13b",
        "LANGUAGE_MAX_DETECTIONS=10",
        "TOPIC_LIDAR_SCAN=/lidar/scan",
        "VISION_INFERENCE_RATE=0.2",
        "LANGUAGE_MAX_OBJECTS=10",
        "ACTION_STATUS_TIMER_INTERVAL=5.0",
        "LANGUAGE_CONTEXT_WINDOW=10",
        "AGENT_NAME=PEACE",
        "NODE_NAMESPACE=peace",
        "TOPIC_IMU=/mavros/imu/data",
        "TOPIC_ALTITUDE=/mavros/altitude",
        "TOPIC_GLOBAL_POSITION=/mavros/global_position/global",
        "TOPIC_CAMERA_DEPTH_POINTS=/camera/depth/points",
        "ACTION_WAYPOINT_TOLERANCE=0.5",
        "MEMORY_MAX_OBJECTS=10",
        "AGENT_ENABLE_MEMORY=true",
        "AGENT_MEMORY_WINDOW=6",
        "AGENT_MEMORY_INTERVAL=5.0",
        "ACTION_MIN_ALTITUDE=0.5",
    ],
)
def test_rejects_removed_keys(tmp_path, line):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _settings_from(tmp_path, [line])


def test_min_clearance_defaults_to_half_a_metre_and_is_read_from_the_env_file(tmp_path):
    assert PeaceSettings(_env_file=None).action_min_clearance == 0.5
    assert _settings_from(tmp_path, ["ACTION_MIN_CLEARANCE=1.5"]).action_min_clearance == 1.5


def test_world_model_max_objects_defaults_to_ten_and_is_read_from_the_env_file(tmp_path):
    assert PeaceSettings(_env_file=None).world_model_max_objects == 10
    assert _settings_from(tmp_path, ["WORLD_MODEL_MAX_OBJECTS=3"]).world_model_max_objects == 3


_AGENT_TOPICS = {
    "topic_scene_description": "/agent/perception/scene",
    "topic_annotated_image": "/agent/perception/annotated_img",
    "topic_query": "/agent/query",
    "topic_execution_status": "/agent/execution_status",
}


def test_agent_topics_default_to_the_agent_namespace():
    settings = PeaceSettings(_env_file=None)

    assert {name: getattr(settings, name) for name in _AGENT_TOPICS} == _AGENT_TOPICS


def test_agent_topics_are_read_from_the_env_file(tmp_path):
    settings = _settings_from(tmp_path, [f"{name.upper()}=/x/{name}" for name in _AGENT_TOPICS])

    assert {name: getattr(settings, name) for name in _AGENT_TOPICS} == {
        name: f"/x/{name}" for name in _AGENT_TOPICS
    }


def test_memory_settings_default_to_enabled_six_snapshots_every_five_seconds():
    settings = PeaceSettings(_env_file=None)

    assert (settings.memory_enable, settings.memory_window, settings.memory_interval) == (
        True,
        6,
        5.0,
    )


def test_memory_settings_are_read_from_the_env_file(tmp_path):
    settings = _settings_from(
        tmp_path, ["MEMORY_ENABLE=false", "MEMORY_WINDOW=2", "MEMORY_INTERVAL=2.5"]
    )

    assert (settings.memory_enable, settings.memory_window, settings.memory_interval) == (
        False,
        2,
        2.5,
    )


def test_rejects_a_memory_window_below_one(tmp_path):
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        _settings_from(tmp_path, ["MEMORY_WINDOW=0"])


def test_descriptions_name_the_origin_not_home():
    descriptions = {name: f.description for name, f in PeaceSettings.model_fields.items()}

    assert not [
        name for name, text in descriptions.items() if re.search(r"\bhome\b", text, re.IGNORECASE)
    ]
    assert "Origin" in descriptions["action_horizontal_limit"]
