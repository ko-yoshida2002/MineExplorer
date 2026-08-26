"""Evaluation loop for structured decisions and low-level action macros."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, MutableMapping

import numpy as np
from loguru import logger

from mc_agent.action_expander import ActionExpander
from mc_agent.decision_trace import DecisionTraceWriter
from mc_agent.structured_agent import StructuredDecisionAgent


@dataclass(frozen=True)
class StructuredEpisodeResult:
    env_step_attempts: int
    decision_count: int
    long_term_memory: str
    stop_reason: str
    error: str | None = None


def run_structured_episode(
    *,
    agent: StructuredDecisionAgent,
    expander: ActionExpander,
    env: Any,
    checker: Any,
    initial_info: dict[str, Any],
    frame_buffer: deque[np.ndarray],
    max_steps: int,
    run_id: str,
    presatisfied_ids: set[str],
    frame_completed: MutableMapping[str, int | None],
    frame_offset: int,
    trace_path: str | Path,
    shutdown_requested: Callable[[], bool] = lambda: False,
) -> StructuredEpisodeResult:
    """Run decisions until an env-attempt budget or episode stop condition.

    The budget is incremented immediately before every ``env.step`` call, so a
    call that raises (including timeout/error) still consumes one attempt.
    ``ActionExpander`` remains pure; all checker/env interactions happen here.
    """

    frame_history: deque[dict[str, Any] | None] = deque(
        [None] * len(frame_buffer), maxlen=frame_buffer.maxlen
    )
    thought_history: list[str] = []
    action_history: list[dict[str, Any]] = []
    trace = DecisionTraceWriter(trace_path)
    trace.save()

    info = initial_info
    long_term_memory = ""
    env_step_attempts = 0
    decision_count = 0
    episode_stop_reason = "step_budget_exhausted"
    episode_error: str | None = None
    all_done_logged = False
    should_stop_episode = False

    while env_step_attempts < max_steps and not should_stop_episode:
        if shutdown_requested():
            episode_stop_reason = "interrupted_by_user"
            episode_error = episode_stop_reason
            break

        decision_count += 1
        logger.info(
            f"[{run_id}] --- Decision {decision_count} "
            f"(env attempts {env_step_attempts}/{max_steps}) ---"
        )

        memory_before = long_term_memory
        outcome = agent.get_decision(
            list(frame_buffer),
            thought_history,
            action_history,
            list(frame_history),
            long_term_memory=long_term_memory,
        )
        decision = outcome.decision
        command = outcome.command
        memory_update = decision.memory_update
        if memory_update and memory_update.strip():
            long_term_memory = memory_update.strip()
        memory_after = long_term_memory

        # Decision-level histories are updated exactly once, even for macros.
        thought_history.append(decision.thought)
        action_history.append(command.to_dict())

        record: dict[str, Any] = {
            "decision_index": decision_count,
            "thought": decision.thought,
            "memory_before": memory_before,
            "memory_update": memory_update,
            "memory_after": memory_after,
            "action_name": command.name,
            "arguments": dict(command.arguments),
            "requested_env_steps": command.requested_env_steps,
            "executed_env_step_start": None,
            "executed_env_step_end": None,
            "fallback": outcome.fallback,
            "llm_attempts": outcome.attempts,
            "structured_generation": outcome.structured_generation,
            "stop_reason": "action_complete",
        }

        if command.name == "finish":
            record["stop_reason"] = "finish"
            trace.append(record)
            episode_stop_reason = "finish"
            break

        for macro_step, low_level_action in enumerate(
            expander.expand(command), start=1
        ):
            if shutdown_requested():
                record["stop_reason"] = "interrupted_by_user"
                episode_stop_reason = "interrupted_by_user"
                episode_error = episode_stop_reason
                should_stop_episode = True
                break

            if env_step_attempts >= max_steps:
                record["stop_reason"] = "step_budget_exhausted"
                episode_stop_reason = "step_budget_exhausted"
                should_stop_episode = True
                break

            try:
                augmented_action = checker.augment_action_with_queries(
                    low_level_action, info
                )
            except Exception as error:
                record["stop_reason"] = "checker_augment_error"
                episode_stop_reason = "checker_augment_error"
                episode_error = str(error)
                should_stop_episode = True
                logger.error(f"[{run_id}] Action augmentation failed: {error}")
                break

            # Count the actual env.step call even when it raises.
            env_step_attempts += 1
            if record["executed_env_step_start"] is None:
                record["executed_env_step_start"] = env_step_attempts
            record["executed_env_step_end"] = env_step_attempts

            try:
                obs, reward, terminated, truncated, info = env.step(
                    augmented_action
                )
            except Exception as error:
                record["stop_reason"] = "env_step_error"
                logger.error(
                    f"[{run_id}] env.step attempt {env_step_attempts} failed: {error}"
                )
                # The macro cannot advance without a new observation. Start a
                # fresh decision from the last valid frame if budget remains.
                break

            frame_buffer.append(obs["pov"])
            frame_history.append({
                "env_step": env_step_attempts,
                "decision_index": decision_count,
                "macro_step": macro_step,
                "requested_env_steps": command.requested_env_steps,
                "command": command.to_dict(),
                "low_level_action": _nonzero_action(low_level_action),
            })

            try:
                milestone_status = checker.check(info)
            except Exception as error:
                record["stop_reason"] = "checker_check_error"
                episode_stop_reason = "checker_check_error"
                episode_error = str(error)
                should_stop_episode = True
                logger.error(f"[{run_id}] Milestone check failed: {error}")
                break

            for milestone in milestone_status:
                milestone_id = milestone["milestone_id"]
                if milestone_id in presatisfied_ids:
                    continue
                if (
                    milestone.get("completed")
                    and milestone_id not in frame_completed
                ):
                    frame_completed[milestone_id] = env.frame_count - frame_offset
                    logger.success(
                        f"[{run_id}] Milestone '{milestone_id}' completed at "
                        f"env attempt {env_step_attempts} "
                        f"(frame {frame_completed[milestone_id]})"
                    )

            # Milestone completion is logged but deliberately never interrupts a macro.
            if (
                not all_done_logged
                and checker.num_completed() > 0
                and checker.all_done()
            ):
                all_done_logged = True
                logger.success(
                    f"[{run_id}] All milestones completed at env attempt "
                    f"{env_step_attempts}; continuing the current macro."
                )

            if env_step_attempts % 10 == 0:
                env.save_video_checkpoint()

            if terminated or truncated:
                record["stop_reason"] = (
                    "env_terminated" if terminated else "env_truncated"
                )
                episode_stop_reason = record["stop_reason"]
                should_stop_episode = True
                break

        if (
            record["stop_reason"] == "action_complete"
            and env_step_attempts >= max_steps
        ):
            record["stop_reason"] = "step_budget_exhausted"
            episode_stop_reason = "step_budget_exhausted"
            should_stop_episode = True

        trace.append(record)

    return StructuredEpisodeResult(
        env_step_attempts=env_step_attempts,
        decision_count=decision_count,
        long_term_memory=long_term_memory,
        stop_reason=episode_stop_reason,
        error=episode_error,
    )


def _nonzero_action(action: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in action.items()
        if value != 0 and value != [0.0, 0.0]
    }
