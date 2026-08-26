from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from mc_agent.llm_provider import BaseLLMProvider, ProviderChatResponse
from mc_agent.structured_actions import ActionCommand
from mc_agent.structured_agent import StructuredDecisionAgent


class StubProvider(BaseLLMProvider):
    def __init__(self, responses):
        super().__init__()
        self.responses = iter(responses)
        self.calls = []

    def chat(
        self,
        messages,
        model=None,
        max_tokens=10240,
        temperature=0.7,
        response_format=None,
    ):
        self.calls.append({
            "messages": copy.deepcopy(messages),
            "model": model,
            "response_format": copy.deepcopy(response_format),
        })
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class RichStubProvider(StubProvider):
    def chat_with_metadata(self, messages, model=None, response_format=None, **kwargs):
        self.calls.append({
            "messages": copy.deepcopy(messages),
            "model": model,
            "response_format": copy.deepcopy(response_format),
            "kwargs": dict(kwargs),
        })
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def _valid_response(action=None):
    return json.dumps({
        "thought": "Move carefully.",
        "memory_update": "The path ahead is open.",
        "action": action or {
            "name": "forward",
            "arguments": {
                "max_steps": 2,
                "sprint": False,
                "sneak": True,
                "jump": False,
            },
        },
    })


class StructuredDecisionAgentTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((8, 8, 3), dtype=np.uint8)

    def test_uses_response_format_and_returns_normalized_command(self):
        provider = StubProvider([_valid_response()])
        agent = StructuredDecisionAgent(provider=provider, model="test-model")
        agent.load_system_prompt("Find the target")

        result = agent.get_decision(
            [self.frame], [], [], [None], long_term_memory="old memory"
        )

        self.assertFalse(result.fallback)
        self.assertEqual(result.command.name, "forward")
        self.assertEqual(result.command.requested_env_steps, 2)
        self.assertEqual(provider.calls[0]["model"], "test-model")
        self.assertEqual(
            provider.calls[0]["response_format"]["type"], "json_schema"
        )
        self.assertEqual(
            set(provider.calls[0]), {"messages", "model", "response_format"}
        )
        self.assertEqual(result.structured_generation["outcome"], "success")
        self.assertEqual(len(result.structured_generation["attempts"]), 1)

    def test_validation_retries_do_not_modify_messages(self):
        provider = StubProvider(["not json", "{}", _valid_response()])
        agent = StructuredDecisionAgent(provider=provider)

        result = agent.get_decision([self.frame], [], [], [None])

        self.assertFalse(result.fallback)
        self.assertEqual(result.attempts, 3)
        self.assertEqual(len(provider.calls), 3)
        self.assertEqual(
            provider.calls[0]["messages"], provider.calls[1]["messages"]
        )
        self.assertEqual(
            provider.calls[1]["messages"], provider.calls[2]["messages"]
        )

    def test_three_failures_fall_back_to_no_op_and_preserve_memory(self):
        provider = StubProvider(["bad", "bad", "bad"])
        agent = StructuredDecisionAgent(provider=provider)

        result = agent.get_decision(
            [self.frame], [], [], [None], long_term_memory="keep me"
        )

        self.assertTrue(result.fallback)
        self.assertEqual(result.attempts, 3)
        self.assertEqual(result.command.name, "no_op")
        self.assertEqual(result.decision.memory_update, "keep me")
        attempts = result.structured_generation["attempts"]
        self.assertEqual(len(attempts), 3)
        self.assertTrue(all(
            item["failure_kind"] == "json_parse_error" for item in attempts
        ))

    def test_failure_stages_and_bounded_attempt_metadata(self):
        responses = [
            ProviderChatResponse(content=None, finish_reason="stop"),
            ProviderChatResponse(content="{}", finish_reason="stop"),
            ProviderChatResponse(content="not-json", finish_reason="length"),
        ]
        provider = RichStubProvider(responses)
        agent = StructuredDecisionAgent(provider=provider, model="model")

        result = agent.get_decision([self.frame], [], [], [None])

        attempts = result.structured_generation["attempts"]
        self.assertTrue(result.fallback)
        self.assertEqual(
            [item["failure_kind"] for item in attempts],
            ["empty_response", "schema_validation_error", "finish_reason_length"],
        )
        self.assertEqual(attempts[2]["underlying_failure_kind"], "json_parse_error")
        self.assertTrue(all(len(item["schema_sha256"]) == 64 for item in attempts))
        self.assertNotIn("input", str(attempts[1]["validation_errors"]))

    def test_invalid_action_and_invalid_fields_are_schema_failures(self):
        invalid_action = _valid_response({"name": "craft", "arguments": {}})
        invalid_fields = json.dumps({
            "thought": 1,
            "memory_update": "memory",
            "action": {"name": "no_op", "arguments": {}},
        })
        provider = StubProvider([invalid_action, invalid_fields, "{}"])
        result = StructuredDecisionAgent(provider=provider).get_decision(
            [self.frame], [], [], [None]
        )

        self.assertTrue(result.fallback)
        self.assertTrue(all(
            item["failure_kind"] == "schema_validation_error"
            for item in result.structured_generation["attempts"]
        ))

    def test_command_conversion_failure_is_classified(self):
        provider = StubProvider([_valid_response()] * 3)
        agent = StructuredDecisionAgent(provider=provider)
        original = ActionCommand.from_decision
        call_count = 0

        def fail_production_conversions(decision):
            nonlocal call_count
            call_count += 1
            if call_count <= 3:
                raise RuntimeError("conversion failed")
            return original(decision)

        with patch(
            "mc_agent.structured_reliability.ActionCommand.from_decision",
            side_effect=fail_production_conversions,
        ):
            result = agent.get_decision([self.frame], [], [], [None])

        self.assertTrue(result.fallback)
        self.assertEqual(result.command.name, "no_op")
        self.assertTrue(all(
            item["failure_kind"] == "command_conversion_error"
            for item in result.structured_generation["attempts"]
        ))

    def test_unknown_provider_failure_is_classified(self):
        provider = StubProvider([RuntimeError("unknown")] * 3)
        result = StructuredDecisionAgent(provider=provider).get_decision(
            [self.frame], [], [], [None]
        )

        self.assertTrue(result.fallback)
        self.assertTrue(all(
            item["failure_kind"] == "unknown_structured_error"
            for item in result.structured_generation["attempts"]
        ))

    def test_single_attempt_path_calls_provider_once_and_uses_timeout(self):
        provider = RichStubProvider([
            ProviderChatResponse(content="bad", finish_reason="stop")
        ])
        result = StructuredDecisionAgent(provider=provider).get_decision_once(
            [self.frame], [], [], [None], timeout=77
        )

        self.assertTrue(result.fallback)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(provider.calls[0]["kwargs"], {"timeout": 77})

    def test_decision_and_frame_histories_are_both_in_prompt(self):
        provider = StubProvider([_valid_response({"name": "no_op", "arguments": {}})])
        agent = StructuredDecisionAgent(provider=provider)
        metadata = {
            "env_step": 7,
            "decision_index": 2,
            "macro_step": 3,
            "requested_env_steps": 5,
            "command": {"name": "forward", "arguments": {"max_steps": 5}},
            "low_level_action": {"forward": 1},
        }

        agent.get_decision(
            [self.frame],
            ["one thought"],
            [{"name": "forward", "arguments": {"max_steps": 5}}],
            [metadata],
        )

        text_blocks = [
            block["text"]
            for block in provider.calls[0]["messages"][0]["content"]
            if block["type"] == "text"
        ]
        prompt = "\n".join(text_blocks)
        self.assertIn("one thought", prompt)
        self.assertIn("env step 7", prompt)
        self.assertIn("macro step 3/5", prompt)


if __name__ == "__main__":
    unittest.main()
