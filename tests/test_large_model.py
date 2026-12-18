"""Seam 1: LargeModel against a fake `openai` client (request out, value or error back)."""

from types import SimpleNamespace

import pytest

from peace.exceptions import InferenceError
from peace.large_model import LargeModel, make_openai_client

_MESSAGES = [{"role": "user", "content": "hi"}]


class FakeOpenAI:
    """Stand-in for openai.OpenAI: `models.list()` lists ids, `chat.completions.create` replies."""

    def __init__(
        self,
        ids: list[str] | Exception | None = None,
        content: str | Exception | None = "hello",
    ) -> None:
        self.ids = ["qwen3:8b"] if ids is None else ids
        self.content = content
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
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


def _model(client: FakeOpenAI, reasoning_effort: str | None = None) -> LargeModel:
    return LargeModel(
        client,
        model="qwen3:8b",
        temperature=0.3,
        max_tokens=500,
        reasoning_effort=reasoning_effort,
    )


def test_chat_sends_the_standard_fields_and_returns_the_first_choice_content():
    client = FakeOpenAI(content="the plan")
    response_format = {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}

    answer = _model(client).chat(_MESSAGES, response_format=response_format)

    assert answer == "the plan"
    assert client.requests == [
        {
            "model": "qwen3:8b",
            "messages": _MESSAGES,
            "temperature": 0.3,
            "max_completion_tokens": 500,
            "response_format": response_format,
        }
    ]


def test_chat_leaves_out_response_format_and_reasoning_effort_when_unset():
    client = FakeOpenAI()

    _model(client).chat(_MESSAGES)

    (request,) = client.requests
    assert "response_format" not in request
    assert "reasoning_effort" not in request


def test_chat_sends_reasoning_effort_when_set():
    client = FakeOpenAI()

    _model(client, reasoning_effort="low").chat(_MESSAGES)

    (request,) = client.requests
    assert request["reasoning_effort"] == "low"


def test_a_failed_call_raises_a_provider_neutral_inference_error():
    client = FakeOpenAI(content=ConnectionError("connection refused"))

    with pytest.raises(InferenceError) as error:
        _model(client).chat(_MESSAGES)

    assert str(error.value) == "Chat completion failed: connection refused"
    assert "ollama" not in str(error.value).lower()


def test_a_reply_without_choices_raises_inference_error():
    client = FakeOpenAI()
    client.chat.completions.create = lambda **_: SimpleNamespace(choices=[])

    with pytest.raises(InferenceError, match="^Chat completion failed: "):
        _model(client).chat(_MESSAGES)


def test_a_reply_without_content_returns_an_empty_answer():
    client = FakeOpenAI(content=None)

    assert _model(client).chat(_MESSAGES) == ""


def test_is_ready_when_the_server_lists_the_exact_model_id():
    model = _model(FakeOpenAI(ids=["llama3.2", "qwen3:8b"]))

    assert model.is_ready
    assert model.available_models == ["llama3.2", "qwen3:8b"]


@pytest.mark.parametrize("ids", [["qwen3:8b-q4"], ["qwen3:8"], ["Qwen3:8b"], []])
def test_is_not_ready_when_only_a_near_miss_id_is_listed(ids):
    model = _model(FakeOpenAI(ids=ids))

    assert not model.is_ready
    assert model.available_models == ids


def test_is_not_ready_when_the_models_probe_fails():
    model = _model(FakeOpenAI(ids=ConnectionError("connection refused")))

    assert not model.is_ready
    assert model.available_models == []


@pytest.mark.parametrize(("api_key", "sent"), [("sk-secret", "sk-secret"), ("", "EMPTY")])
def test_client_sends_the_api_key_or_a_placeholder_for_a_keyless_server(api_key, sent):
    client = make_openai_client("http://localhost:8080/v1", api_key, 42.0)

    assert (str(client.base_url), client.api_key, client.timeout) == (
        "http://localhost:8080/v1/",
        sent,
        42.0,
    )
