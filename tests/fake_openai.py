"""Fake `openai` client shared by the LargeModel and VLM Detector seams."""

from types import SimpleNamespace


class FakeOpenAI:
    """Stand-in for openai.OpenAI: `models.list()` lists ids, `chat.completions.create` replies."""

    def __init__(
        self,
        ids: list[str] | Exception | None = None,
        content: str | Exception | None = "hello",
        finish_reason: str = "stop",
        base_url: str = "http://fake:8080/v1/",
    ) -> None:
        # The SDK stores its base URL with a trailing slash.
        self.base_url = base_url
        self.ids = ["qwen3:8b"] if ids is None else ids
        self.content = content
        self.finish_reason = finish_reason
        self.requests: list[dict] = []
        self.models = SimpleNamespace(list=self._list)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _list(self):
        if isinstance(self.ids, Exception):
            raise self.ids
        return SimpleNamespace(data=[SimpleNamespace(id=i) for i in self.ids])

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self.content, Exception):
            raise self.content
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content),
                    finish_reason=self.finish_reason,
                )
            ]
        )
