"""PeaceSettings: keys read from the .env file, defaults and value bounds."""

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from peace.core.config import PeaceSettings
from peace.schemas import NoFlyZone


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


@pytest.mark.parametrize(
    "line",
    [
        "LANGUAGE_MODEL=qwen2.5:14b",
        "LANGUAGE_MODEL_TEMPERATURE=0.7",
        "LANGUAGE_MODEL_NUM_PREDICT=2000",
        "LANGUAGE_MODEL_TIMEOUT=120",
        "OLLAMA_ENDPOINT=http://localhost:11434",
        "OLLAMA_API_KEY=secret",
        "VLM_NUM_PREDICT=800",
    ],
)
def test_rejects_the_old_inference_keys(tmp_path, line):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _settings_from(tmp_path, [line])


def test_language_model_settings_default_to_local_ollama_v1_and_qwen_at_temperature_0_7():
    settings = PeaceSettings(_env_file=None)

    assert (
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        settings.llm_temperature,
        settings.llm_max_tokens,
        settings.llm_timeout,
        settings.llm_reasoning_effort,
    ) == ("http://host.docker.internal:11434/v1", "", "qwen2.5:14b", 0.7, 2000, 120, None)


def test_language_model_settings_are_read_from_the_env_file(tmp_path):
    settings = _settings_from(
        tmp_path,
        [
            "LLM_BASE_URL=https://openrouter.ai/api/v1/",
            "LLM_API_KEY=sk-test",
            "LLM_MODEL=qwen/qwen3-8b",
            "LLM_TEMPERATURE=0.2",
            "LLM_MAX_TOKENS=4000",
            "LLM_TIMEOUT=30",
            "LLM_REASONING_EFFORT=low",
        ],
    )

    assert (
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        settings.llm_temperature,
        settings.llm_max_tokens,
        settings.llm_timeout,
        settings.llm_reasoning_effort,
    ) == ("https://openrouter.ai/api/v1", "sk-test", "qwen/qwen3-8b", 0.2, 4000, 30, "low")


def test_vlm_settings_default_to_local_ollama_v1_with_reasoning_off():
    settings = PeaceSettings(_env_file=None)

    assert (
        settings.vlm_base_url,
        settings.vlm_api_key,
        settings.vlm_model,
        settings.vlm_temperature,
        settings.vlm_max_tokens,
        settings.vlm_timeout,
        settings.vlm_reasoning_effort,
    ) == ("http://host.docker.internal:11434/v1", "", "llava:13b", 0.1, 800, 120, "none")


def test_vlm_settings_are_read_from_the_env_file(tmp_path):
    settings = _settings_from(
        tmp_path,
        [
            "VLM_BASE_URL=http://localhost:8080/v1/",
            "VLM_API_KEY=sk-vlm",
            "VLM_MODEL=gemma-3-4b",
            "VLM_TEMPERATURE=0.2",
            "VLM_MAX_TOKENS=1200",
            "VLM_TIMEOUT=30",
            "VLM_REASONING_EFFORT=low",
        ],
    )

    assert (
        settings.vlm_base_url,
        settings.vlm_api_key,
        settings.vlm_model,
        settings.vlm_temperature,
        settings.vlm_max_tokens,
        settings.vlm_timeout,
        settings.vlm_reasoning_effort,
    ) == ("http://localhost:8080/v1", "sk-vlm", "gemma-3-4b", 0.2, 1200, 30, "low")


@pytest.mark.parametrize("prefix", ["LLM", "VLM"])
def test_an_empty_reasoning_effort_is_unset(tmp_path, prefix):
    settings = _settings_from(tmp_path, [f"{prefix}_REASONING_EFFORT="])

    assert getattr(settings, f"{prefix.lower()}_reasoning_effort") is None


@pytest.mark.parametrize("prefix", ["LLM", "VLM"])
def test_rejects_a_base_url_without_http_scheme(tmp_path, prefix):
    with pytest.raises(ValidationError, match="must start with http:// or https://"):
        _settings_from(tmp_path, [f"{prefix}_BASE_URL=localhost:11434/v1"])


def test_min_clearance_defaults_to_half_a_metre_and_is_read_from_the_env_file(tmp_path):
    assert PeaceSettings(_env_file=None).action_min_clearance == 0.5
    assert _settings_from(tmp_path, ["ACTION_MIN_CLEARANCE=1.5"]).action_min_clearance == 1.5


def test_speed_limit_defaults_to_unset_and_is_read_from_the_env_file(tmp_path):
    assert PeaceSettings(_env_file=None).action_max_speed is None
    assert _settings_from(tmp_path, ["ACTION_MAX_SPEED=2.5"]).action_max_speed == 2.5


@pytest.mark.parametrize("value", ["0", "-1.5"])
def test_rejects_a_speed_limit_of_zero_or_less(tmp_path, value):
    with pytest.raises(ValidationError, match="greater than 0"):
        _settings_from(tmp_path, [f"ACTION_MAX_SPEED={value}"])


@pytest.mark.parametrize(
    ("lines", "key"),
    [
        (["ACTION_SETPOINT_STREAM_RATE=1.9"], "action_setpoint_stream_rate"),
        (["PERCEPTION_INFERENCE_RATE=0"], "perception_inference_rate"),
        (["PERCEPTION_INFERENCE_RATE=-0.2"], "perception_inference_rate"),
        (["DETECTOR_CONFIDENCE_THRESHOLD=-0.1"], "detector_confidence_threshold"),
        (["DETECTOR_CONFIDENCE_THRESHOLD=1.1"], "detector_confidence_threshold"),
        (["MIN_DEPTH=5", "MAX_DEPTH=5"], "min_depth"),
        (["MIN_DEPTH=10", "MAX_DEPTH=5"], "max_depth"),
        (["ACTION_MIN_CLEARANCE=50", "ACTION_MAX_ALTITUDE=50"], "action_min_clearance"),
        (["ACTION_MIN_CLEARANCE=60", "ACTION_MAX_ALTITUDE=50"], "action_max_altitude"),
        (["AGENT_MAX_REPLAN_DEPTH=-1"], "agent_max_replan_depth"),
        (["MEMORY_ENABLE=true", "MEMORY_INTERVAL=0"], "memory_interval"),
        (["MEMORY_ENABLE=false", "MEMORY_INTERVAL=-1"], "memory_interval"),
    ],
    ids=[
        "stream-rate-below-2",
        "zero-inference-rate",
        "negative-inference-rate",
        "confidence-below-0",
        "confidence-above-1",
        "empty-depth-range",
        "inverted-depth-range",
        "clearance-at-ceiling",
        "clearance-above-ceiling",
        "negative-replan-depth",
        "zero-memory-interval",
        "negative-memory-interval-with-memory-off",
    ],
)
def test_rejects_an_out_of_range_value_naming_the_key(tmp_path, lines, key):
    with pytest.raises(ValidationError, match=key):
        _settings_from(tmp_path, lines)


def test_accepts_values_at_or_just_inside_the_bounds(tmp_path):
    settings = _settings_from(
        tmp_path,
        [
            "ACTION_SETPOINT_STREAM_RATE=2",
            "DETECTOR_CONFIDENCE_THRESHOLD=1",
            "AGENT_MAX_REPLAN_DEPTH=0",
            "MIN_DEPTH=0.1",
            "MAX_DEPTH=0.2",
            "ACTION_MIN_CLEARANCE=0.5",
            "ACTION_MAX_ALTITUDE=0.6",
            "MEMORY_INTERVAL=0.1",
        ],
    )

    assert (
        settings.action_setpoint_stream_rate,
        settings.detector_confidence_threshold,
        settings.agent_max_replan_depth,
        settings.memory_interval,
    ) == (2.0, 1.0, 0, 0.1)
    assert (
        _settings_from(tmp_path, ["DETECTOR_CONFIDENCE_THRESHOLD=0"]).detector_confidence_threshold
        == 0.0
    )


def test_scene_max_objects_defaults_to_ten_and_is_read_from_the_env_file(tmp_path):
    assert PeaceSettings(_env_file=None).scene_max_objects == 10
    assert _settings_from(tmp_path, ["SCENE_MAX_OBJECTS=3"]).scene_max_objects == 3


@pytest.mark.parametrize(
    "stale_line",
    [
        "WORLD_MODEL_MAX_OBJECTS=3",
        "TOPIC_SCENE_DESCRIPTION=/agent/perception/scene",
        "TOPIC_EXECUTION_STATUS=/agent/execution_status",
    ],
)
def test_the_pre_rename_object_cap_and_topic_keys_are_rejected(tmp_path, stale_line):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _settings_from(tmp_path, [stale_line])


_AGENT_TOPICS = {
    "topic_scene": "/agent/perception/scene",
    "topic_annotated_image": "/agent/perception/annotated_img",
    "topic_query": "/agent/query",
    "topic_execution_state": "/agent/execution_state",
    "topic_cancel": "/agent/cancel",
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


def test_no_fly_zones_default_to_an_empty_list():
    assert PeaceSettings(_env_file=None).geofence_no_fly_zones == []


def test_no_fly_zones_are_read_from_a_json_list_in_the_env_file(tmp_path):
    settings = _settings_from(
        tmp_path,
        [
            (
                'GEOFENCE_NO_FLY_ZONES=[{"name": "private garden", "x": [-40, -20], "y": [0, 20]}, '
                '{"name": "military area", "x": [40, 60], "y": [-40, -20]}]'
            )
        ],
    )

    assert settings.geofence_no_fly_zones == [
        NoFlyZone(name="private garden", x=(-40.0, -20.0), y=(0.0, 20.0)),
        NoFlyZone(name="military area", x=(40.0, 60.0), y=(-40.0, -20.0)),
    ]


@pytest.mark.parametrize(
    ("zone", "message"),
    [
        ('{"x": [-40, -20], "y": [0, 20]}', "name\n  Field required"),
        ('{"name": "", "x": [-40, -20], "y": [0, 20]}', "at least 1 character"),
        ('{"name": "garden", "x": [-20, -40], "y": [0, 20]}', "x lower bound must be below"),
        ('{"name": "garden", "x": [-40, -20], "y": [20, 20]}', "y lower bound must be below"),
        ('{"name": "garden", "x": ["west", -20], "y": [0, 20]}', "unable to parse string"),
        ('{"name": "garden", "x": [NaN, -20], "y": [0, 20]}', "Input should be a finite number"),
    ],
    ids=["missing-name", "empty-name", "reversed-x", "empty-y", "non-numeric", "nan"],
)
def test_rejects_a_malformed_no_fly_zone(tmp_path, zone, message):
    with pytest.raises(ValidationError, match=message):
        _settings_from(tmp_path, [f"GEOFENCE_NO_FLY_ZONES=[{zone}]"])


def test_no_fly_zones_description_uses_the_glossary_terms():
    description = PeaceSettings.model_fields["geofence_no_fly_zones"].description

    assert "No-fly zone" in description
    assert "Geofence" in description
    assert "Altitude" in description


def test_descriptions_name_the_origin_not_home():
    descriptions = {name: f.description for name, f in PeaceSettings.model_fields.items()}

    assert not [
        name for name, text in descriptions.items() if re.search(r"\bhome\b", text, re.IGNORECASE)
    ]
    assert "Origin" in descriptions["action_horizontal_limit"]


_README = Path(__file__).resolve().parents[1] / "README.md"


def _readme_env_example() -> list[str]:
    """Return the lines of the README's `.env` example block."""
    text = _README.read_text(encoding="utf-8")
    block = re.search(
        r"Edit `\.env` at the repository root:\n\n```bash\n(.*?)\n```", text, re.DOTALL
    )
    assert block, "README has no .env example block"
    return block.group(1).splitlines()


def test_readme_env_example_uses_only_settings_keys():
    keys = [
        m.group(1)
        for line in _readme_env_example()
        if (m := re.match(r"^#?\s*([A-Z][A-Z0-9_]*)=", line))
    ]

    assert keys
    assert [k for k in keys if k.lower() not in PeaceSettings.model_fields] == []


def _readme_env_settings(tmp_path) -> PeaceSettings:
    """Load the README's `.env` example (its uncommented keys) into the settings."""
    lines = [line for line in _readme_env_example() if re.match(r"^[A-Z][A-Z0-9_]*=", line)]
    return _settings_from(tmp_path, lines)


def test_readme_env_example_values_pass_validation(tmp_path):
    _readme_env_settings(tmp_path)


def test_readme_env_example_sets_the_speed_limit_and_no_fly_zones(tmp_path):
    settings = _readme_env_settings(tmp_path)

    assert settings.action_max_speed is not None
    assert settings.geofence_no_fly_zones
