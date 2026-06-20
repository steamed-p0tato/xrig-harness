import pytest


@pytest.fixture
def llama_settings():
    from xrig.config import LlamaSettings

    return LlamaSettings(base_url="http://test-llama:18791/v1", request_timeout_s=5.0)


@pytest.fixture
def ollama_settings():
    from xrig.config import OllamaSettings

    return OllamaSettings(
        base_url="http://test-ollama:11434/v1", model="test-model", request_timeout_s=5.0
    )
