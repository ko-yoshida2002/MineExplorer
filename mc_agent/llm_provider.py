"""LLM provider abstractions for the Minecraft agent.

Three classes are provided:
  - BaseLLMProvider  – abstract interface all providers implement
  - OpenAIProvider   – calls the OpenAI (or compatible) API
  - VLLMProvider     – calls a locally-running vLLM OpenAI-compatible server
"""
from __future__ import annotations
import abc
import copy
import time
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

from loguru import logger
from openai import OpenAI

from mc_agent.utils import deco_retry_on_ratelimit


@dataclass(frozen=True)
class ProviderChatResponse:
    content: Any
    finish_reason: str | None = None
    request_id: str | None = None
    response_id: str | None = None
    usage: dict[str, Any] | None = None
    model: str | None = None
    latency_seconds: float | None = None


def _usage_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        value = usage.model_dump(exclude_none=True)
        return value if isinstance(value, dict) else None
    if isinstance(usage, dict):
        return dict(usage)
    return None


def _response_metadata(response: Any, latency_seconds: float) -> ProviderChatResponse:
    choices = getattr(response, "choices", ())
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    # `_request_id` is a documented OpenAI SDK response property populated
    # from the x-request-id header.
    request_id = getattr(response, "_request_id", None)
    response_id = getattr(response, "id", None)
    return ProviderChatResponse(
        content=getattr(message, "content", None),
        finish_reason=getattr(choice, "finish_reason", None),
        request_id=str(request_id) if request_id else None,
        response_id=str(response_id) if response_id else None,
        usage=_usage_dict(getattr(response, "usage", None)),
        model=getattr(response, "model", None),
        latency_seconds=latency_seconds,
    )


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseLLMProvider(abc.ABC):
    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None
    ) -> None:
        self.api_key = api_key
        self.api_base = api_base

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        max_tokens: int = 10240,
        temperature: float = 0.7,
        response_format: dict | None = None
    ) -> str:
        raise NotImplementedError("BaseLLMProvider is an abstract class, you need to implement subclass")

    def chat_with_metadata(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        max_tokens: int = 10240,
        temperature: float = 0.7,
        response_format: dict | None = None,
        **kwargs: Any,
    ) -> ProviderChatResponse:
        """Compatibility path for providers that only implement ``chat``."""

        started = time.perf_counter()
        content = self.chat(
            messages,
            model=model,
            response_format=response_format,
            **kwargs,
        )
        return ProviderChatResponse(
            content=content,
            model=model,
            latency_seconds=time.perf_counter() - started,
        )


# ---------------------------------------------------------------------------
# OpenAI / compatible API provider
# ---------------------------------------------------------------------------

class OpenAIProvider(BaseLLMProvider):
    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        default_model: str = "gpt-5.2-chat"
    ) -> None:
        super().__init__(api_key, api_base)
        self.default_model = default_model

        if api_base and not api_base.endswith('/'):
            api_base += '/'
        self.api_base = api_base

        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.7,
        timeout: int = 60,
        response_format: dict | None = None
    ) -> str:
        return self.chat_with_metadata(
            messages,
            model=model,
            temperature=temperature,
            timeout=timeout,
            response_format=response_format,
        ).content

    @deco_retry_on_ratelimit(max_retries=10, wait_seconds=60)
    def chat_with_metadata(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.7,
        timeout: int = 60,
        response_format: dict | None = None,
        **_: Any,
    ) -> ProviderChatResponse:
        logger.info("Querying LLM directly via OpenAI client...")
        model = model if model else self.default_model
        # kimi models only accept temperature=1
        if model.startswith("kimi"):
            temperature = 1
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            timeout=timeout,
            temperature=temperature,
            response_format=response_format
        )
        return _response_metadata(response, time.perf_counter() - started)


# ---------------------------------------------------------------------------
# vLLM local server provider
# ---------------------------------------------------------------------------

# Models that only accept a single image per request.
_SINGLE_IMAGE_MODELS = (
    "llama-3.2",
    "llama3.2",
)


def _truncate_images(messages: list[dict[str, Any]], max_images: int) -> list[dict[str, Any]]:
    """Return a deep-copied messages list with at most *max_images* image_url
    content blocks retained (keeping the *last* N images so the model sees the
    most recent frames).

    Text blocks and non-image_url blocks are left untouched.
    """
    if max_images <= 0:
        return messages

    total = sum(
        sum(1 for block in msg.get("content", []) if isinstance(block, dict) and block.get("type") == "image_url")
        for msg in messages
        if isinstance(msg.get("content"), list)
    )

    if total <= max_images:
        return messages

    to_skip = total - max_images
    skipped = 0
    result = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            result.append(msg)
            continue
        new_content = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image_url":
                if skipped < to_skip:
                    skipped += 1
                    continue
            new_content.append(block)
        new_msg = copy.copy(msg)
        new_msg["content"] = new_content
        result.append(new_msg)

    logger.debug(f"[VLLMProvider] Trimmed images: {total} → {max_images} (dropped {to_skip} earliest frames)")
    return result


class VLLMProvider(BaseLLMProvider):
    """LLM provider backed by a locally-running vLLM OpenAI-compatible server.

    Typical usage – start vLLM in one terminal::

        python -m vllm.entrypoints.openai.api_server \\
            --model /path/to/Qwen3-VL-235B-A22B-Instruct \\
            --served-model-name Qwen3-VL-235B-A22B-Instruct \\
            --port 8000 --tensor-parallel-size 8

    Then pass ``--use-vllm`` to the eval script::

        python eval_benchmark.py run \\
            --model Qwen3-VL-235B-A22B-Instruct \\
            --use-vllm --num-workers 10 --resume
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        max_images: int | None = None,
        sdk_max_retries: int | None = None,
    ) -> None:
        super().__init__(api_key=api_key, api_base=base_url)
        self.default_model = model_name

        if not base_url.endswith("/"):
            base_url += "/"
        self.api_base = base_url

        client_kwargs: dict[str, Any] = {"api_key": api_key, "base_url": base_url}
        if sdk_max_retries is not None:
            client_kwargs["max_retries"] = sdk_max_retries
        self.client = OpenAI(**client_kwargs)

        if max_images is not None:
            self.max_images: int | None = max_images
        elif any(s in model_name.lower() for s in _SINGLE_IMAGE_MODELS):
            self.max_images = 1
            logger.info(
                f"[VLLMProvider] Model '{model_name}' only supports 1 image per request. "
                f"Multi-frame buffers will be trimmed to the most recent frame automatically."
            )
        else:
            self.max_images = None

        logger.info(
            f"[VLLMProvider] Connected to vLLM server at {base_url}  "
            f"model={model_name}  max_images={self.max_images}"
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.7,
        timeout: int = 120,
        response_format: dict | None = None,
        max_tokens: int = 4096,
    ) -> str:
        return self.chat_with_metadata(
            messages,
            model=model,
            temperature=temperature,
            timeout=timeout,
            response_format=response_format,
            max_tokens=max_tokens,
        ).content

    def chat_with_metadata(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.7,
        timeout: int = 120,
        response_format: dict | None = None,
        max_tokens: int = 4096,
        **_: Any,
    ) -> ProviderChatResponse:
        effective_model = model if model else self.default_model

        if self.max_images is not None:
            messages = _truncate_images(messages, self.max_images)

        logger.info(
            f"[VLLMProvider] Querying vLLM  model={effective_model}  "
            f"temp={temperature}  max_tokens={max_tokens}"
        )

        kwargs: dict[str, Any] = dict(
            model=effective_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        if response_format is not None:
            kwargs["response_format"] = response_format

        started = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        return _response_metadata(response, time.perf_counter() - started)
