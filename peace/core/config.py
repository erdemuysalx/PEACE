"""
Configuration settings for PEACE using pydantic-settings.
"""

from functools import cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from peace.schemas import NoFlyZone


class PeaceSettings(BaseSettings):
    """
    Configuration settings (from .env at project root) for the PEACE.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="forbid",
    )

    # DEPLOYMENT CONFIGURATION

    # Agent Configuration
    agent_max_replan_depth: int = Field(
        default=2,
        ge=0,
        description=(
            "Maximum number of replans per mission, after failed tool calls or failed plans"
        ),
    )

    # Memory Configuration
    memory_enable: bool = Field(
        default=True,
        description="Attach a Memory of past robot states and Scenes to the agent",
    )
    memory_window: int = Field(
        default=6,
        ge=1,
        description="Number of past snapshots kept per history (robot states, Scenes)",
    )
    memory_interval: float = Field(
        default=5.0,
        gt=0,
        description="Seconds between robot-state snapshots recorded into Memory",
    )

    # Detector
    detector: Literal["yolo", "vlm"] = Field(
        default="vlm",
        description="Detector: 'yolo' (Ultralytics) or 'vlm' (vision-language model)",
    )

    # VLM detector Configuration (OpenAI-compatible server)
    vlm_base_url: str = Field(
        default="http://host.docker.internal:11434/v1",
        description="Base URL of the VLM's OpenAI-compatible server, including /v1",
    )
    vlm_api_key: str = Field(
        default="",
        description="API key for the VLM's server (leave empty for keyless servers)",
    )
    vlm_model: str = Field(
        default="llava:13b",
        description="Vision-language model id of the VLM detector, exactly as the server's "
        "/models lists it",
    )
    vlm_temperature: float = Field(
        default=0.1,
        description="Temperature for the VLM (0.0-2.0, lower = more deterministic)",
    )
    vlm_max_tokens: int = Field(
        default=800,
        description="Token cap of a VLM reply, sent as max_completion_tokens",
    )
    vlm_timeout: int = Field(
        default=120,
        description="Timeout for VLM API calls (seconds)",
    )
    vlm_reasoning_effort: str | None = Field(
        default="none",
        description="reasoning_effort sent with every VLM call, passed through as is; the "
        "default none keeps a thinking VLM from spending its token cap on reasoning; "
        "empty = left out, so the model's default applies",
    )

    # YOLO detector Configuration
    yolo_model: str = Field(
        default="yolov8n.pt",
        description=(
            "YOLO model name or path to a .pt file. Auto-downloaded if just a model name "
            "(e.g. yolov8n.pt, yolov8s.pt, yolov8m.pt)."
        ),
    )
    yolo_device: str = Field(
        default="cpu",
        description="Inference device: 'cpu', 'cuda', or 'mps' (Apple Silicon)",
    )

    # Language model Configuration (OpenAI-compatible server)
    llm_base_url: str = Field(
        default="http://host.docker.internal:11434/v1",
        description="Base URL of the language model's OpenAI-compatible server, including /v1",
    )
    llm_api_key: str = Field(
        default="",
        description="API key for the language model's server (leave empty for keyless servers)",
    )
    llm_model: str = Field(
        default="qwen2.5:14b",
        description="Language model id, exactly as the server's /models lists it",
    )
    llm_temperature: float = Field(
        default=0.7,
        description="Temperature for language model (0.0-2.0, lower = more deterministic)",
    )
    llm_max_tokens: int = Field(
        default=2000,
        description="Token cap of a language model reply, sent as max_completion_tokens",
    )
    llm_timeout: int = Field(
        default=120,
        description="Timeout for language model API calls (seconds)",
    )
    llm_reasoning_effort: str | None = Field(
        default=None,
        description="reasoning_effort sent with every language model call, passed through as is "
        "(e.g. none, low, medium, high); unset = left out, so the model's default applies",
    )

    # Topic Configuration
    topic_namespace: str = Field(
        default="/mavros",
        description="MAVROS topic namespace",
    )
    topic_odom: str = Field(
        default="/mavros/local_position/odom",
        description="Odometry topic; must come from MAVROS, since it also keeps the link alive",
    )
    topic_camera_info: str = Field(
        default="/camera/color/camera_info",
        description="RGB camera camera info topic",
    )
    topic_camera_color_image: str = Field(
        default="/camera/color/image",
        description="RGB camera image topic",
    )
    topic_camera_depth_image: str = Field(
        default="/camera/depth/image",
        description="Depth camera image topic",
    )
    topic_scene: str = Field(
        default="/agent/perception/scene",
        description="Scene topic (Perception node -> Observation node)",
    )
    topic_annotated_image: str = Field(
        default="/agent/perception/annotated_img",
        description="Annotated image topic published by the Perception node",
    )
    topic_query: str = Field(
        default="/agent/query",
        description="Mission query topic (CLI -> Agent node)",
    )
    topic_execution_state: str = Field(
        default="/agent/execution_state",
        description="Execution state topic (Agent node -> CLI)",
    )
    topic_cancel: str = Field(
        default="/agent/cancel",
        description="Cancel topic (CLI -> Agent node); a message aborts the running Mission",
    )

    # RUNTIME CONFIGURATION
    # These parameters control node behavior and can be overridden via environment variables

    # Perception Node Runtime Parameters
    perception_inference_rate: float = Field(
        default=0.2,
        gt=0,
        description="Perception inference rate in Hz (how often to run the detector)",
    )
    detector_confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence threshold in [0, 1]; objects below it are dropped (every detector)",
    )
    max_depth: float = Field(
        default=100.0,
        description="Maximum depth distance in meters (above min_depth)",
    )
    min_depth: float = Field(
        default=0.1,
        description="Minimum depth distance in meters",
    )

    # Data Logging
    log_enable: bool = Field(
        default=True,
        description="Append each Mission's final Execution state to the Mission log",
    )
    log_output_dir: str = Field(
        default="./logs",
        description="Directory of the Mission log, missions.jsonl (created automatically)",
    )

    # Debug
    debug_save_images: bool = Field(
        default=False,
        description="Save annotated images to disk for debugging",
    )
    debug_output_dir: str = Field(
        default="./debug_images",
        description="Directory to write annotated debug images (created automatically)",
    )

    # Observation Node Runtime Parameters
    scene_max_objects: int = Field(
        default=10,
        description="Maximum number of localized objects kept per Scene",
    )

    # Action Node Runtime Parameters
    action_enable_control: bool = Field(
        default=False,
        description="Enable flight control commands (safety override, disabled by default)",
    )
    action_max_altitude: float = Field(
        default=50.0,
        description="Ceiling in meters, applied to both the altitude and the height above ground "
        "(above action_min_clearance)",
    )
    action_min_clearance: float = Field(
        default=0.5,
        description="Minimum clearance: lowest height above ground allowed outside a landing, "
        "in meters",
    )
    action_horizontal_limit: float = Field(
        default=500.0,
        description="Maximum horizontal distance from the Origin in meters (±x and ±y)",
    )
    action_max_speed: float | None = Field(
        default=None,
        gt=0,
        description="Speed limit in m/s: highest speed, in any direction, of every move PEACE "
        "commands; PX4's speed caps are lowered to it while PEACE runs with control enabled "
        "(unset = the flight controller picks the speed)",
    )
    action_command_timeout: float = Field(
        default=30.0,
        description="Timeout for command execution in seconds",
    )
    action_setpoint_stream_rate: float = Field(
        default=10.0,
        ge=2.0,
        description="Setpoint streaming rate in Hz (at least 2, which OFFBOARD mode needs)",
    )

    # Geofence
    geofence_no_fly_zones: list[NoFlyZone] = Field(
        default_factory=list,
        description="No-fly zones: named Geofences the drone may not enter at any Altitude, as a "
        'JSON list of axis-aligned rectangles in the Local frame, e.g. [{"name": "private '
        'garden", "x": [-40, -20], "y": [0, 20]}]',
    )

    # VALIDATORS & UTILITIES

    @field_validator("llm_base_url", "vlm_base_url")
    @classmethod
    def validate_endpoint(cls, v: str) -> str:
        """Ensure the URL starts with http:// or https://, and strip a trailing slash."""
        if not v.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return v.rstrip("/")

    @field_validator("llm_reasoning_effort", "vlm_reasoning_effort")
    @classmethod
    def empty_reasoning_effort_is_unset(cls, v: str | None) -> str | None:
        """Treat an empty value (e.g. `VLM_REASONING_EFFORT=`) as unset."""
        return v or None

    @model_validator(mode="after")
    def _ranges_are_not_empty(self) -> "PeaceSettings":
        """Reject min_depth >= max_depth and action_min_clearance >= action_max_altitude."""
        if self.min_depth >= self.max_depth:
            raise ValueError(
                f"min_depth ({self.min_depth:g}) must be below max_depth ({self.max_depth:g})"
            )
        if self.action_min_clearance >= self.action_max_altitude:
            raise ValueError(
                f"action_min_clearance ({self.action_min_clearance:g}) must be below "
                f"action_max_altitude ({self.action_max_altitude:g})"
            )
        return self


@cache
def get_settings() -> PeaceSettings:
    """Return the singleton settings instance, creating it on first call."""
    return PeaceSettings()
