"""Ollama client factory for the VLM detector."""

from ollama import Client


def make_ollama_client(endpoint: str, api_key: str, timeout: float) -> Client:
    """Build an Ollama client, with a bearer header only when an API key is set.

    Args:
        endpoint: Ollama server URL.
        api_key: Ollama API key; empty for a local instance.
        timeout: Request timeout in seconds.

    Returns:
        The configured Ollama client.
    """
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return Client(host=endpoint, headers=headers, timeout=timeout)
