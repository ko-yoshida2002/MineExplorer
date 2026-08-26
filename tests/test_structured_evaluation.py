from __future__ import annotations

import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

import numpy as np

from mc_agent.action_expander import ActionExpander
from mc_agent.structured_actions import ActionCommand, StructuredDecision
from mc_agent.structured_agent import StructuredDecisionResult
from mc_agent.structured_evaluation import run_structured_episode


def _outcome(action: dict, thought="thought", memory="memory", fallback=False):
    decision = StructuredDecision.model_validate({
        "thought": thought,
        "memory_update": memory,
        "action": action,
    })
    return StructuredDecisionResult(
        decision=decision,
        command=ActionCommand.from_decision(decision),
        fallback=fallback,
        attempts=1,
        response_content="{}",
        structured_generation={
            "schema_version": 1,
            "outcome": "fallback" if fallback else "success",
            "attempts": [{"attempt_index": 1}],
        },
    )


class FakeAgent:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.history_lengths = []

    def get_decision(
        self,
        frame_buffer,
        thought_history,
        action_history,
        frame_history,
        long_term_memory="",
    ):
        self.history_lengths.append((len(thought_history), len(action_history)))
        return next(self.outcomes)


class FakeEnv:
    def __init__(self, event_log, fail_calls=None, terminate_call=None):
        self.event_log = event_log
        self.fail_calls = set(fail_calls or [])
        self.terminate_call = terminate_call
        self.calls = 0
        self.frame_count = 0

    def step(self, action):
        self.calls += 1
        self.event_log.append(("step", self.calls, action))
        if self.calls in self.fail_calls:
            raise TimeoutError("timed out")
        self.frame_count += 1
        obs = {"pov": np.full((4, 4, 3), self.calls, dtype=np.uint8)}
        return obs, 0.0, self.calls == self.terminate_call, False, {"call": self.calls}

    def save_video_checkpoint(self):
        self.event_log.append(("checkpoint", self.calls))


class FakeChecker:
    _milestones = [{"milestone_id": "m1", "task": "test", "rules": [{}]}]

    def __init__(self, event_log, complete_on_call=None):
        self.event_log = event_log
        self.complete_on_call = complete_on_call
        self.check_calls = 0

    def augment_action_with_queries(self, action, info):
        self.event_log.append(("augment", self.check_calls + 1))
        return dict(action)

    def check(self, info):
        self.check_calls += 1
        self.event_log.append(("check", self.check_calls))
        completed = self.check_calls == self.complete_on_call
        return [{"milestone_id": "m1", "completed": completed}]

    def num_completed(self):
        return int(
            self.complete_on_call is not None
            and self.check_calls >= self.complete_on_call
        )

    def all_done(self):
        return self.num_completed() == 1


class StructuredEvaluationTests(unittest.TestCase):
    def _run(self, outcomes, max_steps, env_kwargs=None, complete_on_call=None):
        event_log = []
        env = FakeEnv(event_log, **(env_kwargs or {}))
        checker = FakeChecker(event_log, complete_on_call=complete_on_call)
        agent = FakeAgent(outcomes)
        frames = deque([np.zeros((4, 4, 3), dtype=np.uint8)], maxlen=20)
        completed = {}
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        trace_path = Path(temporary_directory.name) / "decision_trace.json"

        result = run_structured_episode(
            agent=agent,
            expander=ActionExpander(),
            env=env,
            checker=checker,
            initial_info={},
            frame_buffer=frames,
            max_steps=max_steps,
            run_id="test-run",
            presatisfied_ids=set(),
            frame_completed=completed,
            frame_offset=0,
            trace_path=trace_path,
        )
        with open(trace_path, "r", encoding="utf-8") as trace_file:
            trace = json.load(trace_file)
        return result, trace, event_log, env, checker, agent, frames, completed

    def test_macro_runs_augment_step_check_for_every_low_level_step(self):
        result, trace, events, env, checker, agent, frames, completed = self._run(
            [
                _outcome({
                    "name": "forward",
                    "arguments": {
                        "max_steps": 3,
                        "sprint": True,
                        "sneak": False,
                        "jump": False,
                    },
                }),
                _outcome({"name": "finish", "arguments": {}}),
            ],
            max_steps=10,
            complete_on_call=1,
        )

        self.assertEqual(result.env_step_attempts, 3)
        self.assertEqual(env.calls, 3)
        self.assertEqual(checker.check_calls, 3)
        self.assertEqual(
            [event[0] for event in events],
            ["augment", "step", "check"] * 3,
        )
        self.assertTrue(all(event[2]["sprint"] == 1 for event in events if event[0] == "step"))
        self.assertEqual(agent.history_lengths, [(0, 0), (1, 1)])
        self.assertEqual(len(frames), 4)
        self.assertEqual(completed["m1"], 1)
        self.assertEqual(trace[0]["executed_env_step_start"], 1)
        self.assertEqual(trace[0]["executed_env_step_end"], 3)
        self.assertEqual(trace[0]["stop_reason"], "action_complete")
        self.assertEqual(trace[1]["stop_reason"], "finish")

    def test_budget_counts_attempts_and_truncates_macro(self):
        result, trace, _, env, checker, _, _, _ = self._run(
            [_outcome({"name": "attack", "arguments": {"max_steps": 5}})],
            max_steps=2,
        )

        self.assertEqual(result.env_step_attempts, 2)
        self.assertEqual(env.calls, 2)
        self.assertEqual(checker.check_calls, 2)
        self.assertEqual(trace[0]["requested_env_steps"], 5)
        self.assertEqual(trace[0]["executed_env_step_end"], 2)
        self.assertEqual(trace[0]["stop_reason"], "step_budget_exhausted")

    def test_env_error_consumes_attempt_and_finish_consumes_none(self):
        result, trace, _, env, checker, agent, _, _ = self._run(
            [
                _outcome(
                    {"name": "attack", "arguments": {"max_steps": 2}},
                    fallback=True,
                ),
                _outcome({"name": "finish", "arguments": {}}),
            ],
            max_steps=5,
            env_kwargs={"fail_calls": {1}},
        )

        self.assertEqual(result.env_step_attempts, 1)
        self.assertEqual(env.calls, 1)
        self.assertEqual(checker.check_calls, 0)
        self.assertEqual(trace[0]["executed_env_step_start"], 1)
        self.assertEqual(trace[0]["executed_env_step_end"], 1)
        self.assertTrue(trace[0]["fallback"])
        self.assertEqual(trace[0]["structured_generation"]["outcome"], "fallback")
        self.assertEqual(
            trace[0]["structured_generation"]["attempts"][0]["attempt_index"],
            1,
        )
        self.assertEqual(trace[0]["stop_reason"], "env_step_error")
        self.assertEqual(trace[1]["executed_env_step_start"], None)
        self.assertEqual(trace[1]["stop_reason"], "finish")
        self.assertEqual(agent.history_lengths, [(0, 0), (1, 1)])


if __name__ == "__main__":
    unittest.main()
