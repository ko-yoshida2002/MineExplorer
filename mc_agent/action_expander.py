"""Pure conversion from structured commands to MineRL low-level actions."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from mc_agent.structured_actions import ActionCommand


_BINARY_ACTIONS = (
    "ESC", "attack", "back", "drop", "forward",
    "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4", "hotbar.5",
    "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9",
    "inventory", "jump", "left", "pickItem", "right", "sneak",
    "sprint", "swapHands", "use",
)


def _no_op_action() -> dict[str, Any]:
    action: dict[str, Any] = {key: 0 for key in _BINARY_ACTIONS}
    action["camera"] = [0.0, 0.0]
    return action


class ActionExpander:
    """Expand one high-level command without owning env/checker/budget state."""

    def expand(self, command: ActionCommand) -> Iterator[dict[str, Any]]:
        if command.name == "finish":
            return iter(())
        return (
            self._make_low_level_action(command)
            for _ in range(command.requested_env_steps)
        )

    @staticmethod
    def _make_low_level_action(command: ActionCommand) -> dict[str, Any]:
        action = _no_op_action()
        args = command.arguments

        if command.name == "forward":
            action["forward"] = 1
            action["sprint"] = int(args.get("sprint", False))
            action["sneak"] = int(args.get("sneak", False))
            action["jump"] = int(args.get("jump", False))
        elif command.name == "backward":
            action["back"] = 1
            action["sneak"] = int(args.get("sneak", False))
            action["jump"] = int(args.get("jump", False))
        elif command.name == "move_left":
            action["left"] = 1
            action["sneak"] = int(args.get("sneak", False))
            action["jump"] = int(args.get("jump", False))
        elif command.name == "move_right":
            action["right"] = 1
            action["sneak"] = int(args.get("sneak", False))
            action["jump"] = int(args.get("jump", False))
        elif command.name == "jump":
            action["jump"] = 1
        elif command.name == "camera":
            # MineRL expects [pitch, yaw], while the public schema names both.
            action["camera"] = [args["delta_pitch"], args["delta_yaw"]]
        elif command.name == "attack":
            action["attack"] = 1
        elif command.name == "use":
            action["use"] = 1
        elif command.name == "drop":
            action["drop"] = 1
        elif command.name == "no_op":
            pass
        else:
            raise ValueError(f"Unsupported structured action: {command.name}")

        return action


def low_level_no_op_action() -> dict[str, Any]:
    """Public helper for loading/setup steps in structured runs."""

    return _no_op_action()
