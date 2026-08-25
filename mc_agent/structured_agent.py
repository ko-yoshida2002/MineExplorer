"""Multimodal agent using provider JSON Schema structured output."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from loguru import logger

from mc_agent.llm_provider import BaseLLMProvider
from mc_agent.structured_actions import (
    ActionCommand,
    StructuredDecision,
    fallback_no_op_decision,
    structured_decision_response_format,
)
from mc_agent.structured_context import StructuredContextBuilder
from mc_agent.utils import convert_buffer_to_base64_images


@dataclass(frozen=True)
class StructuredDecisionResult:
    decision: StructuredDecision
    command: ActionCommand
    fallback: bool
    attempts: int
    response_content: str
    messages: list[dict[str, Any]] | None = None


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
        logger.info("Processing structured observation history...")
        base64_images = convert_buffer_to_base64_images(list(frame_buffer))
        if not base64_images:
            logger.error("No valid frames could be processed; using structured no-op fallback.")
            return self._fallback_result(long_term_memory, attempts=0)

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

        for attempt in range(1, self.MAX_VALIDATION_ATTEMPTS + 1):
            try:
                response = self.provider.chat(
                    messages,
                    model=self.model,
                    response_format=response_format,
                )
                last_response = response if isinstance(response, str) else json.dumps(response)
                if isinstance(response, str):
                    decision = StructuredDecision.model_validate_json(response)
                else:
                    decision = StructuredDecision.model_validate(response)
                command = ActionCommand.from_decision(decision)
                returned_messages = None
                if return_messages:
                    returned_messages = messages if return_messages_with_pic else save_messages
                return StructuredDecisionResult(
                    decision=decision,
                    command=command,
                    fallback=False,
                    attempts=attempt,
                    response_content=last_response,
                    messages=returned_messages,
                )
            except Exception as error:
                logger.warning(
                    "Structured response failed validation/call on attempt "
                    f"{attempt}/{self.MAX_VALIDATION_ATTEMPTS}: {error}"
                )
                # Deliberately reuse the exact same messages. No retry feedback is added.

        logger.error("Structured response retries exhausted; using no-op fallback.")
        returned_messages = None
        if return_messages:
            returned_messages = messages if return_messages_with_pic else save_messages
        return self._fallback_result(
            long_term_memory,
            attempts=self.MAX_VALIDATION_ATTEMPTS,
            response_content=last_response,
            messages=returned_messages,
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
    ) -> StructuredDecisionResult:
        decision = fallback_no_op_decision(long_term_memory)
        return StructuredDecisionResult(
            decision=decision,
            command=ActionCommand.from_decision(decision),
            fallback=True,
            attempts=attempts,
            response_content=response_content,
            messages=messages,
        )
