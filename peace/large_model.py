"""A large model (the language model or the VLM) reached on an OpenAI-compatible server."""

import logging

from openai import OpenAI

from peace.exceptions import InferenceError, ReplyCutOffError

logger = logging.getLogger(__name__)

# The SDK refuses an empty key; keyless local servers ignore whatever is sent.
_PLACEHOLDER_API_KEY = "EMPTY"


def make_openai_client(base_url: str, api_key: str, timeout: float) -> OpenAI:
    """Build an OpenAI-compatible client, sending a placeholder when the API key is empty.

    Args:
        base_url: Server URL including `/v1`.
        api_key: API key; empty for a keyless server.
        timeout: Request timeout in seconds.

    Returns:
        The configured client.
    """
    return OpenAI(base_url=base_url, api_key=api_key or _PLACEHOLDER_API_KEY, timeout=timeout)


class LargeModel:
    """A model called through the Chat Completions API with standard request fields only.

    Whether the server lists the model id is probed once, at construction.
    """

    def __init__(
        self,
        client: OpenAI,
        model: str,
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None = None,
    ) -> None:
        """Store the client and request settings, and probe the server's model list.

        Args:
            client: OpenAI-compatible client for the model's server.
            model: Model id, as the server's `GET /models` lists it.
            temperature: Sampling temperature.
            max_tokens: Token cap, sent as `max_completion_tokens`.
            reasoning_effort: Sent as `reasoning_effort` when set; left out when None.
        """
        self._client = client
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        self._available_models = self._list_models()

    def _list_models(self) -> list[str]:
        """Return the ids the server lists, or none when the probe fails."""
        try:
            return [m.id for m in self._client.models.list().data]
        except Exception:
            logger.exception(f"Listing models at {self.base_url} failed")
            return []

    @property
    def is_ready(self) -> bool:
        """Whether the server listed the exact model id at construction."""
        return self._model in self._available_models

    @property
    def model(self) -> str:
        """The model id sent with every request."""
        return self._model

    @property
    def base_url(self) -> str:
        """The server URL, without the trailing slash the client adds."""
        return str(self._client.base_url).rstrip("/")

    @property
    def available_models(self) -> list[str]:
        """The model ids the server listed at construction."""
        return list(self._available_models)

    def chat(self, messages: list[dict], *, response_format: dict | None = None) -> str:
        """Send the messages and return the first choice's message content.

        Args:
            messages: Chat messages (role/content dicts).
            response_format: Standard `response_format`, e.g. a `json_schema` one; left out
                when None.

        Returns:
            The reply text; empty when the reply has no content.

        Raises:
            ReplyCutOffError: If the reply was cut off at the token limit (`finish_reason` is
                `length`), e.g. because the token cap was spent on reasoning.
            InferenceError: If the call fails or the reply has no choice.
        """
        kwargs: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_completion_tokens": self._max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        try:
            choice = self._client.chat.completions.create(**kwargs).choices[0]
        except Exception as e:
            raise InferenceError(f"Chat completion failed: {e}") from e
        content = choice.message.content or ""
        if choice.finish_reason == "length":
            raise ReplyCutOffError(self._max_tokens, content)
        return content
