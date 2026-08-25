from __future__ import annotations

import hashlib
import json
import re
import unittest

from mc_agent.context import DefaultContextBuilder
from mc_agent.structured_actions import StructuredDecision
from mc_agent.structured_context import StructuredContextBuilder


class StructuredContextTests(unittest.TestCase):
    def test_legacy_prompt_output_is_byte_for_byte_unchanged(self):
        cases = (
            (
                "Find target",
                "",
                "fbf692a0f66f35823dbee012c985d08b52b9db820835a3f48f23a9332d2c1271",
            ),
            (
                "Find target",
                "Known fact",
                "c1b74a500cfb6b6e6326e85ebaf6795d2ed2712840dc12e44431ebeb14bd0931",
            ),
        )

        for task, memory, expected_digest in cases:
            with self.subTest(memory=memory):
                prompt = DefaultContextBuilder.system_prompt(
                    task, long_term_memory=memory
                ).build()
                digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                self.assertEqual(digest, expected_digest)

    def test_structured_prompt_preserves_general_agent_instructions(self):
        prompt = StructuredContextBuilder.system_prompt(
            "Explore safely", long_term_memory="Visited the hill."
        ).build()

        preserved_text = (
            "Review your long-term memory",
            "Analyze the past thoughts",
            "Analyze the sequence of images",
            "Do you see movement? Have you turned? What is new in your view?",
            "locations visited, objects found, failed attempts, current progress",
            "Use camera to look around before deciding where to move",
            "Example 1 - Fast exploration",
            "Example 2 - Updating memory with new findings",
            "Example 3 - Recording a failed attempt",
            "Keep exploring, attempting, and verifying",
        )
        for text in preserved_text:
            with self.subTest(text=text):
                self.assertIn(text, prompt)

        self.assertIn("Visited the hill.", prompt)

    def test_structured_prompt_uses_only_structured_action_notation(self):
        prompt = StructuredContextBuilder.system_prompt("Explore").build()

        for legacy_notation in (
            '"ESC"',
            "ESC=1",
            '"forward": 1',
            '"camera": [pitch, yaw]',
            '"hotbar.1"',
        ):
            with self.subTest(legacy_notation=legacy_notation):
                self.assertNotIn(legacy_notation, prompt)

        for structured_action in (
            "forward(max_steps=1, sprint=false, sneak=false, jump=false)",
            "backward(max_steps=1, sneak=false, jump=false)",
            "move_left(max_steps=1, sneak=false, jump=false)",
            "move_right(max_steps=1, sneak=false, jump=false)",
            "camera(delta_yaw, delta_pitch)",
            "attack(max_steps=1)",
            "no_op()",
            "finish()",
        ):
            with self.subTest(structured_action=structured_action):
                self.assertIn(structured_action, prompt)

    def test_structured_prompt_explains_macro_and_finish_mechanics(self):
        prompt = StructuredContextBuilder.system_prompt("Explore").build()

        self.assertIn("up to that many consecutive low-level environment steps", prompt)
        self.assertIn("clear and safe", prompt)
        self.assertIn("without unnecessary replanning", prompt)
        self.assertIn("you cannot inspect new frames or replan", prompt)
        self.assertIn("Use short macros near obstacles", prompt)
        self.assertIn("agent-controlled episode termination", prompt)
        self.assertIn("without an environment step", prompt)

    def test_structured_examples_conform_to_the_action_schema(self):
        prompt = StructuredContextBuilder.system_prompt("Explore").build()
        examples = re.findall(r"```json\n(.*?)\n```", prompt, flags=re.DOTALL)

        self.assertEqual(len(examples), 3)
        max_steps = []
        for example in examples:
            with self.subTest(example=example):
                decision = StructuredDecision.model_validate(json.loads(example))
                self.assertIn(
                    decision.action.name,
                    {"forward", "move_right"},
                )
                max_steps.append(decision.action.arguments.max_steps)

        self.assertEqual(max_steps, [5, 1, 1])

    def test_structured_prompt_does_not_add_task_specific_or_evaluator_hints(self):
        prompt = StructuredContextBuilder.system_prompt("Explore").build().lower()

        for forbidden_hint in (
            "redstone",
            "milestone",
            "ground-truth",
            "ground truth",
            "max_distance",
            "facing_tolerance",
        ):
            with self.subTest(forbidden_hint=forbidden_hint):
                self.assertNotIn(forbidden_hint, prompt)


if __name__ == "__main__":
    unittest.main()
