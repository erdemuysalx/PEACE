"""Custom exceptions for PEACE."""


class PeaceError(Exception):
    """Base exception for all PEACE errors."""


class SafetyViolationError(PeaceError):
    """Raised when a command would violate safety constraints."""


class InferenceError(PeaceError):
    """Raised when LLM or vision model inference fails."""


class ReplyCutOffError(InferenceError):
    """Raised when a Large model reply was cut off at its token limit.

    Attributes:
        answer: The partial reply text, kept for inspection.
    """

    def __init__(self, max_tokens: int, answer: str) -> None:
        """Name the token limit in the message and keep the partial reply."""
        super().__init__(f"The answer was cut off at the token limit ({max_tokens} tokens)")
        self.answer = answer


class RobotError(PeaceError):
    """Raised when a MAVROS vehicle command fails."""


class ToolInterrupted(PeaceError):
    """Raised inside a running tool once its tool set was interrupted."""


class LinkLost(PeaceError):
    """Raised inside a running tool once the link to the flight controller is lost."""


class ConfigurationError(PeaceError):
    """Raised when configuration is invalid or missing required values."""

