from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mc_agent.llm_provider import OpenAIProvider, VLLMProvider


class _Usage:
    def model_dump(self, exclude_none=True):
        return {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


class _Completions:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


class _Client:
    def __init__(self, response):
        self.chat = SimpleNamespace(completions=_Completions(response))


class _RetryCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


def _response():
    value = SimpleNamespace(
        id="chatcmpl-123",
        model="served-model",
        usage=_Usage(),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content='{"ok": true}'),
            )
        ],
    )
    value._request_id = "req-456"
    return value


class ProviderMetadataTests(unittest.TestCase):
    def test_openai_provider_rate_limit_retry_policy_is_preserved(self):
        client = _Client(_response())
        client.chat.completions = _RetryCompletions(
            [RuntimeError("429 rate limit"), _response()]
        )
        with patch("mc_agent.llm_provider.OpenAI", return_value=client):
            provider = OpenAIProvider(api_key="test-key")

        with patch("mc_agent.utils.time.sleep") as sleep:
            result = provider.chat_with_metadata([{"role": "user", "content": "hello"}])

        self.assertEqual(result.content, '{"ok": true}')
        self.assertEqual(len(client.chat.completions.calls), 2)
        sleep.assert_called_once_with(60)

    def test_openai_provider_rich_response_preserves_payload(self):
        client = _Client(_response())
        with patch("mc_agent.llm_provider.OpenAI", return_value=client):
            provider = OpenAIProvider(
                api_key="test-key",
                api_base="https://api.example/v1",
                default_model="default-model",
            )

        messages = [{"role": "user", "content": "hello"}]
        response_format = {"type": "json_schema"}
        rich = provider.chat_with_metadata(
            messages,
            model="requested-model",
            response_format=response_format,
        )

        self.assertEqual(
            client.chat.completions.calls,
            [
                {
                    "model": "requested-model",
                    "messages": messages,
                    "timeout": 60,
                    "temperature": 0.7,
                    "response_format": response_format,
                }
            ],
        )
        self.assertEqual(rich.content, '{"ok": true}')
        self.assertEqual(rich.finish_reason, "stop")
        self.assertEqual(rich.request_id, "req-456")
        self.assertEqual(rich.response_id, "chatcmpl-123")

    def test_rich_response_preserves_request_payload_and_metadata(self):
        client = _Client(_response())
        with patch("mc_agent.llm_provider.OpenAI", return_value=client) as constructor:
            provider = VLLMProvider("test-model", base_url="http://localhost:8000/v1")

        messages = [{"role": "user", "content": "hello"}]
        response_format = {"type": "json_schema", "json_schema": {"name": "x"}}
        rich = provider.chat_with_metadata(
            messages,
            model="requested-model",
            response_format=response_format,
        )

        constructor.assert_called_once_with(
            api_key="EMPTY", base_url="http://localhost:8000/v1/"
        )
        self.assertEqual(
            client.chat.completions.calls,
            [
                {
                    "model": "requested-model",
                    "messages": messages,
                    "temperature": 0.7,
                    "max_tokens": 4096,
                    "timeout": 120,
                    "response_format": response_format,
                }
            ],
        )
        self.assertEqual(rich.content, '{"ok": true}')
        self.assertEqual(rich.finish_reason, "stop")
        self.assertEqual(rich.request_id, "req-456")
        self.assertEqual(rich.response_id, "chatcmpl-123")
        self.assertEqual(rich.model, "served-model")
        self.assertEqual(rich.usage["total_tokens"], 18)
        self.assertGreaterEqual(rich.latency_seconds, 0.0)

    def test_public_chat_still_returns_content_string(self):
        client = _Client(_response())
        with patch("mc_agent.llm_provider.OpenAI", return_value=client):
            provider = VLLMProvider("test-model")

        result = provider.chat([{"role": "user", "content": "hello"}])

        self.assertEqual(result, '{"ok": true}')
        self.assertIsInstance(result, str)

    def test_diagnostic_sdk_retry_override_is_constructor_only(self):
        client = _Client(_response())
        with patch("mc_agent.llm_provider.OpenAI", return_value=client) as constructor:
            VLLMProvider("test-model", sdk_max_retries=0)

        constructor.assert_called_once_with(
            api_key="EMPTY",
            base_url="http://localhost:8000/v1/",
            max_retries=0,
        )


if __name__ == "__main__":
    unittest.main()
