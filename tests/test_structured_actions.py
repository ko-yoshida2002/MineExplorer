from __future__ import annotations

import unittest

from pydantic import ValidationError

from mc_agent.action_expander import ActionExpander
from mc_agent.structured_actions import (
    ActionCommand,
    StructuredDecision,
    structured_decision_response_format,
)


def _decision(action: dict) -> StructuredDecision:
    return StructuredDecision.model_validate({
        "thought": "test",
        "memory_update": "memory",
        "action": action,
    })


class StructuredActionSchemaTests(unittest.TestCase):
    def test_one_discriminated_action_is_required(self):
        parsed = _decision({
            "name": "camera",
            "arguments": {"delta_yaw": 45.0, "delta_pitch": -10.0},
        })
        self.assertEqual(parsed.action.name, "camera")

        with self.assertRaises(ValidationError):
            _decision({"name": "craft", "arguments": {}})

    def test_step_bounds_and_mutually_exclusive_modifiers(self):
        for invalid_steps in (0, 101):
            with self.subTest(max_steps=invalid_steps), self.assertRaises(ValidationError):
                _decision({
                    "name": "forward",
                    "arguments": {"max_steps": invalid_steps},
                })

        with self.assertRaises(ValidationError):
            _decision({
                "name": "forward",
                "arguments": {"sprint": True, "sneak": True},
            })

    def test_extra_fields_are_rejected(self):
        with self.assertRaises(ValidationError):
            _decision({
                "name": "use",
                "arguments": {"max_steps": 2},
            })

    def test_response_format_contains_json_schema(self):
        response_format = structured_decision_response_format()
        self.assertEqual(response_format["type"], "json_schema")
        schema = response_format["json_schema"]["schema"]
        self.assertTrue(response_format["json_schema"]["strict"])
        self.assertIn("action", schema["properties"])
        for definition in schema["$defs"].values():
            if definition.get("type") == "object":
                self.assertEqual(
                    definition.get("required", []),
                    list(definition.get("properties", {})),
                )
                self.assertFalse(definition.get("additionalProperties", True))


class ActionExpanderTests(unittest.TestCase):
    def setUp(self):
        self.expander = ActionExpander()

    def test_forward_macro_repeats_all_modifiers(self):
        command = ActionCommand.from_decision(_decision({
            "name": "forward",
            "arguments": {
                "max_steps": 3,
                "sprint": True,
                "sneak": False,
                "jump": True,
            },
        }))
        actions = list(self.expander.expand(command))

        self.assertEqual(command.requested_env_steps, 3)
        self.assertEqual(len(actions), 3)
        self.assertTrue(all(a["forward"] == 1 for a in actions))
        self.assertTrue(all(a["sprint"] == 1 for a in actions))
        self.assertTrue(all(a["jump"] == 1 for a in actions))
        self.assertIsNot(actions[0], actions[1])

    def test_camera_argument_order_is_converted_for_minerl(self):
        command = ActionCommand.from_decision(_decision({
            "name": "camera",
            "arguments": {"delta_yaw": 35.0, "delta_pitch": -12.0},
        }))
        action = next(self.expander.expand(command))
        self.assertEqual(action["camera"], [-12.0, 35.0])

    def test_finish_expands_to_no_steps(self):
        command = ActionCommand.from_decision(_decision({
            "name": "finish", "arguments": {},
        }))
        self.assertEqual(command.requested_env_steps, 0)
        self.assertEqual(list(self.expander.expand(command)), [])

    def test_non_macro_actions_expand_once(self):
        for name, low_level_key in (
            ("jump", "jump"),
            ("use", "use"),
            ("drop", "drop"),
        ):
            with self.subTest(name=name):
                command = ActionCommand.from_decision(_decision({
                    "name": name, "arguments": {},
                }))
                actions = list(self.expander.expand(command))
                self.assertEqual(len(actions), 1)
                self.assertEqual(actions[0][low_level_key], 1)


if __name__ == "__main__":
    unittest.main()
