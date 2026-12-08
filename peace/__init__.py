"""
PEACE — agentic control architecture for robotic platforms, built on ROS2 and leveraging large models for decision-making.
"""

__version__ = "0.2.0"

__all__ = [
    # Nodes
    "PerceptionNode",
    "AgentNode",
    "ObservationNode",
    # Agents
    "Agent",
    "PlannerExecutorAgent",
    # Schemas
    "Object",
    "LocalizedObject",
    "Pose",
    "SceneDescription",
    "RobotState",
    "WorldModel",
    "ToolCall",
    "MissionPlan",
    "Mission",
    "ExecutionStatus",
    # Configuration
    "get_settings",
    "PeaceSettings",
    # Exceptions
    "PeaceError",
    "SafetyViolationError",
    "InferenceError",
    "RobotError",
    "ConfigurationError",
]


def __getattr__(name: str):
    """Lazily import and return public symbols to avoid heavy top-level imports."""
    if name == "PerceptionNode":
        from peace.nodes.perception import PerceptionNode
        return PerceptionNode
    if name == "AgentNode":
        from peace.nodes.agent import AgentNode
        return AgentNode
    if name == "ObservationNode":
        from peace.nodes.observation import ObservationNode
        return ObservationNode

    if name == "Agent":
        from peace.agent import Agent
        return Agent
    if name == "PlannerExecutorAgent":
        from peace.agent import PlannerExecutorAgent
        return PlannerExecutorAgent

    if name in {"Object", "LocalizedObject", "Pose", "SceneDescription", "RobotState", "WorldModel",
                "ToolCall", "MissionPlan", "Mission", "ExecutionStatus"}:
        import peace.schemas as _s
        return getattr(_s, name)

    if name == "get_settings":
        from peace.core.config import get_settings
        return get_settings
    if name == "PeaceSettings":
        from peace.core.config import PeaceSettings
        return PeaceSettings

    if name in {"PeaceError", "SafetyViolationError", "InferenceError",
                "RobotError", "ConfigurationError"}:
        import peace.exceptions as _e
        return getattr(_e, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
