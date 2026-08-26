"""Multimodal agent using provider JSON Schema structured output."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from loguru import logger

from mc_agent.llm_provider import BaseLLMProvider, ProviderChatResponse
from mc_agent.structured_actions import (
    ActionCommand,
    StructuredDecision,
    fallback_no_op_decision,
    structured_decision_response_format,
)
from mc_agent.structured_context import StructuredContextBuilder
from mc_agent.structured_reliability import (
    StructuredParseFailure,
    attempt_record,
    classify_provider_exception,
    parse_structured_response,
    schema_sha256,
    serialize_response_content,
)
from mc_agent.utils import convert_buffer_to_base64_images


@dataclass(frozen=True)
class StructuredDecisionResult:
    decision: StructuredDecision
    command: ActionCommand
    fallback: bool
    attempts: int
    response_content: str
    messages: list[dict[str, Any]] | None = None
    structured_generation: dict[str, Any] | None = None


class StructuredDecisionAgent:
    """Produce one validated StructuredDecision per provider interaction."""

    MAX_VALIDATION_ATTEMPTS = 3

    def __init__(
        self,
        provider: BaseLLMProvider,
        context_builder_class: type[StructuredContextBuilder] = StructuredContextBuilder,
        model: str | None = None,
    ) -> None:
        self.provider = provider
        self.context_builder_class = context_builder_class
        self.model = model
        self.task_desc = ""
        logger.info(
            "StructuredDecisionAgent  "
            f"provider={self.provider.__class__.__name__}  model={self.model}"
        )

    def load_system_prompt(self, task_desc: str) -> None:
        self.task_desc = task_desc

    def get_decision(
        self,
        frame_buffer: Sequence[np.ndarray],
        thought_history: Sequence[str],
        action_history: Sequence[dict[str, Any]],
        frame_history: Sequence[dict[str, Any] | None],
        long_term_memory: str = "",
        return_messages: bool = False,
        return_messages_with_pic: bool = False,
    ) -> StructuredDecisionResult:
        return self._get_decision(
            frame_buffer,
            thought_history,
            action_history,
            frame_history,
            long_term_memory=long_term_memory,
            return_messages=return_messages,
            return_messages_with_pic=return_messages_with_pic,
            max_attempts=self.MAX_VALIDATION_ATTEMPTS,
            provider_call_kwargs={},
        )

    def get_decision_once(
        self,
        frame_buffer: Sequence[np.ndarray],
        thought_history: Sequence[str],
        action_history: Sequence[dict[str, Any]],
        frame_history: Sequence[dict[str, Any] | None],
        long_term_memory: str = "",
        timeout: int = 120,
    ) -> StructuredDecisionResult:
        """Run the production structured path with one logical provider call."""

        return self._get_decision(
            frame_buffer,
            thought_history,
            action_history,
            frame_history,
            long_term_memory=long_term_memory,
            return_messages=False,
            return_messages_with_pic=False,
            max_attempts=1,
            provider_call_kwargs={"timeout": timeout},
        )

    def _get_decision(
        self,
        frame_buffer: Sequence[np.ndarray],
        thought_history: Sequence[str],
        action_history: Sequence[dict[str, Any]],
        frame_history: Sequence[dict[str, Any] | None],
        *,
        long_term_memory: str,
        return_messages: bool,
        return_messages_with_pic: bool,
        max_attempts: int,
        provider_call_kwargs: dict[str, Any],
    ) -> StructuredDecisionResult:
        logger.info("Processing structured observation history...")
        base64_images = convert_buffer_to_base64_images(list(frame_buffer))
        if not base64_images:
            logger.error("No valid frames could be processed; using structured no-op fallback.")
            return self._fallback_result(
                long_term_memory,
                attempts=0,
                attempt_records=[],
            )

        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": self.context_builder_class.system_prompt(
                self.task_desc, long_term_memory=long_term_memory
            ).build(),
        }]
        content.append({
            "type": "text",
            "text": self.context_builder_class.decision_history(
                thought_history, action_history
            ).build(),
        })
        save_content = copy.deepcopy(content)

        aligned_history = self._align_frame_history(frame_history, len(base64_images))
        for index, (base64_img, metadata) in enumerate(
            zip(base64_images, aligned_history)
        ):
            frame_text = self.context_builder_class.frame(
                images_idx=index,
                total_images_length=len(base64_images),
                frame_metadata=metadata,
            ).build()
            content.append({"type": "text", "text": frame_text})
            save_content.append({"type": "text", "text": frame_text})
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{base64_img}"},
            })
            save_content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,..."},
            })

        messages = [{"role": "user", "content": content}]
        save_messages = [{"role": "user", "content": save_content}]
        response_format = structured_decision_response_format()
        last_response = "{}"
        attempt_records: list[dict[str, Any]] = []
        response_schema_hash = schema_sha256(response_format)

        for attempt in range(1, max_attempts + 1):
            started = time.perf_counter()
            rich_response: ProviderChatResponse | None = None
            try:
                rich_response = self.provider.chat_with_metadata(
                    messages,
                    model=self.model,
                    response_format=response_format,
                    **provider_call_kwargs,
                )
                response = rich_response.content
                last_response = serialize_response_content(response)
                if response is None or (
                    isinstance(response, str) and not response.strip()
                ):
                    raise StructuredParseFailure(
                        stage="provider_response",
                        kind="empty_response",
                        original=ValueError("Provider returned empty response content"),
                    )
                decision, command, last_response = parse_structured_response(response)
                attempt_records.append(attempt_record(
                    attempt_index=attempt,
                    outcome="success",
                    model=self.model,
                    endpoint=self.provider.api_base,
                    schema_hash=response_schema_hash,
                    latency_seconds=rich_response.latency_seconds,
                    provider_response=rich_response,
                ))
                returned_messages = None
                if return_messages:
                    returned_messages = (
                        messages if return_messages_with_pic else save_messages
                    )
                return StructuredDecisionResult(
                    decision=decision,
                    command=command,
                    fallback=False,
                    attempts=attempt,
                    response_content=last_response,
                    messages=returned_messages,
                    structured_generation={
                        "schema_version": 1,
                        "outcome": "success",
                        "attempts": attempt_records,
                    },
                )
            except Exception as error:
                elapsed = time.perf_counter() - started
                if isinstance(error, StructuredParseFailure):
                    failure_stage = error.stage
                    failure_kind = error.kind
                    underlying_failure_kind = None
                    if (
                        rich_response is not None
                        and rich_response.finish_reason == "length"
                    ):
                        underlying_failure_kind = failure_kind
                        failure_stage = "provider_response"
                        failure_kind = "finish_reason_length"
                else:
                    failure_stage = "provider_request"
                    failure_kind = classify_provider_exception(error)
                    underlying_failure_kind = None
                attempt_records.append(attempt_record(
                    attempt_index=attempt,
                    outcome="failure",
                    model=self.model,
                    endpoint=self.provider.api_base,
                    schema_hash=response_schema_hash,
                    latency_seconds=(
                        rich_response.latency_seconds
                        if rich_response is not None
                        else elapsed
                    ),
                    provider_response=rich_response,
                    error=error,
                    failure_stage=failure_stage,
                    failure_kind=failure_kind,
                    underlying_failure_kind=underlying_failure_kind,
                ))
                logger.warning(
                    "Structured response failed validation/call on attempt "
                    f"{attempt}/{max_attempts}: {error}"
                )
                # Deliberately reuse the exact same messages. No retry feedback is added.

        logger.error("Structured response retries exhausted; using no-op fallback.")
        returned_messages = None
        if return_messages:
            returned_messages = messages if return_messages_with_pic else save_messages
        return self._fallback_result(
            long_term_memory,
            attempts=max_attempts,
            response_content=last_response,
            messages=returned_messages,
            attempt_records=attempt_records,
        )

    @staticmethod
    def _align_frame_history(
        frame_history: Sequence[dict[str, Any] | None],
        frame_count: int,
    ) -> list[dict[str, Any] | None]:
        history = list(frame_history)[-frame_count:]
        if len(history) < frame_count:
            history = [None] * (frame_count - len(history)) + history
        return history

    @staticmethod
    def _fallback_result(
        long_term_memory: str,
        attempts: int,
        response_content: str = "{}",
        messages: list[dict[str, Any]] | None = None,
        attempt_records: list[dict[str, Any]] | None = None,
    ) -> StructuredDecisionResult:
        decision = fallback_no_op_decision(long_term_memory)
        return StructuredDecisionResult(
            decision=decision,
            command=ActionCommand.from_decision(decision),
            fallback=True,
            attempts=attempts,
            response_content=response_content,
            messages=messages,
            structured_generation={
                "schema_version": 1,
                "outcome": "fallback",
                "attempts": list(attempt_records or []),
            },
        )
