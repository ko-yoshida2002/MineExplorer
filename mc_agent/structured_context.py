"""Prompt and history formatting for the structured action interface."""
from __future__ import annotations

from io import StringIO
from typing import Any, Sequence
from typing_extensions import Self

from mc_agent.context import AGENT_REASONING_CORE, MEMORY_SECTION_TEMPLATE


class StructuredContextBuilder:
    def __init__(self) -> None:
        self.buffer = StringIO()

    def build(self) -> str:
        return self.buffer.getvalue()

    @classmethod
    def system_prompt(cls, task_desc: str, long_term_memory: str = "") -> Self:
        builder = cls()
        goal_desc = f"{task_desc}, end the episode by calling finish()."
        if long_term_memory and long_term_memory.strip():
            memory_section = MEMORY_SECTION_TEMPLATE.format(
                long_term_memory=long_term_memory.strip()
            )
        else:
            memory_section = ""
        builder.buffer.write(STRUCTURED_BASE_PROMPT.format(
            goal_desc=goal_desc,
            memory_section=memory_section,
        ))
        return builder

    @classmethod
    def decision_history(
        cls,
        thought_history: Sequence[str],
        action_history: Sequence[dict[str, Any]],
        max_decisions: int = 20,
    ) -> Self:
        builder = cls()
        paired = list(zip(thought_history, action_history))[-max_decisions:]
        if not paired:
            builder.buffer.write("Recent decision history: (none)\n")
            return builder

        first_index = len(thought_history) - len(paired) + 1
        builder.buffer.write("Recent decision history (one thought per LLM decision):\n")
        for offset, (thought, action) in enumerate(paired):
            builder.buffer.write(
                f"- Decision {first_index + offset}: thought={thought!r}; action={action}\n"
            )
        return builder

    @classmethod
    def frame(
        cls,
        images_idx: int,
        total_images_length: int,
        frame_metadata: dict[str, Any] | None = None,
    ) -> Self:
        builder = cls()
        builder.buffer.write(
            f"Frame {images_idx + 1}/{total_images_length}:"
        )
        if frame_metadata is None:
            builder.buffer.write("\n  Initial or unannotated observation.")
            return builder

        builder.buffer.write(
            "\n  Observation after env step "
            f"{frame_metadata['env_step']}, produced by decision "
            f"{frame_metadata['decision_index']} macro step "
            f"{frame_metadata['macro_step']}/{frame_metadata['requested_env_steps']}."
        )
        builder.buffer.write(
            f"\n  Structured action: {frame_metadata['command']}"
        )
        builder.buffer.write(
            f"\n  Low-level action: {frame_metadata['low_level_action']}"
        )
        return builder


STRUCTURED_INTERFACE_PROMPT = """
In this structured interface, the recent decision history is listed separately from the sequence of the last 20 low-level environment frames. A single prior LLM decision may have produced several consecutive frames through a movement or attack macro.

**Available Actions:**
Choose exactly one structured action for this decision:
- forward(max_steps=1, sprint=false, sneak=false, jump=false): move forward
- backward(max_steps=1, sneak=false, jump=false): move backward
- move_left(max_steps=1, sneak=false, jump=false): strafe left
- move_right(max_steps=1, sneak=false, jump=false): strafe right
- jump(): jump in place
- camera(delta_yaw, delta_pitch): turn the camera by relative angles
- attack(max_steps=1): attack or mine
- use(): use the held item or interact
- drop(): drop the held item
- no_op(): take no action for one environment step
- finish(): end the episode

**Structured Action Rules:**
- max_steps must be from 1 through 100. It requests up to that many consecutive low-level environment steps of the same action before the next LLM decision.
- When the path or repeated action is clear and safe, use an appropriately larger max_steps to make progress without unnecessary replanning.
- During a macro, you cannot inspect new frames or replan. Use short macros near obstacles or when the situation is uncertain.
- A movement macro repeats its sprint, sneak, and jump modifiers on every low-level step.
- sprint and sneak cannot both be true. Sprint is available only on forward.
- camera uses relative deltas in degrees: delta_pitch controls up/down and delta_yaw controls left/right. For example, camera(delta_yaw=45, delta_pitch=0) looks right, and camera(delta_yaw=0, delta_pitch=-20) looks up.
- finish corresponds to the original interface's termination action: it is an agent-controlled episode termination and is the only action that ends the episode without an environment step.
- Crafting, equipping, placing, inventory, hotbar, and compound movement-plus-camera/attack actions are not exposed in this interface.

**Movement Tips for Efficient Exploration:**
- **USE SPRINT!** Use forward with sprint=true for FAST movement when exploring open areas
- Use jump=true with forward movement to navigate obstacles
- Use camera to look around before deciding where to move
- Combine movement modifiers efficiently (e.g., forward with sprint=true and jump=true for speed over terrain)

**RESPONSE FORMAT:**
Return one object conforming exactly to the supplied JSON Schema with exactly THREE keys: "thought", "action", and "memory_update".
- "thought": your current reasoning and plan (string)
- "action": exactly one structured action name and its arguments object
- "memory_update": updated long-term memory summarizing everything important so far (string, max 200 words). Write the FULL updated memory, not just the delta.

**Examples:**

Example 1 - Fast exploration (USE THIS OFTEN!):
```json
{{
  "thought": "I need to cover ground quickly to find a cave. The path ahead is clear, so I will sprint forward for several steps.",
  "action": {{
    "name": "forward",
    "arguments": {{
      "max_steps": 5,
      "sprint": true,
      "sneak": false,
      "jump": false
    }}
  }},
  "memory_update": "Step 1: Spawned in a forest biome. No cave visible yet. Started exploring north."
}}
```

Example 2 - Updating memory with new findings:
```json
{{
  "thought": "I found the jukebox inside the stone hut. Moving toward it.",
  "action": {{
    "name": "forward",
    "arguments": {{
      "max_steps": 1,
      "sprint": false,
      "sneak": false,
      "jump": false
    }}
  }},
  "memory_update": "Spawned near a stone hut. Explored east side - found crafting table and chest. Found jukebox inside stone hut at north side. Currently approaching jukebox."
}}
```

Example 3 - Recording a failed attempt:
```json
{{
  "thought": "The path north is blocked by lava. I should try going east instead.",
  "action": {{
    "name": "move_right",
    "arguments": {{
      "max_steps": 1,
      "sneak": false,
      "jump": false
    }}
  }},
  "memory_update": "Spawned in desert. North path blocked by lava pool - cannot pass. East direction looks open. West has sand dunes. Target object not yet found."
}}
```

**Remember**: Always use sprint=true when moving forward in open areas to explore efficiently! Always update memory_update with the FULL current memory (not just new info).

**Important**: Do NOT stop or call finish() until the task is fully verified as complete. Keep exploring, attempting, and verifying whether the task has been accomplished.
"""


STRUCTURED_BASE_PROMPT = AGENT_REASONING_CORE + STRUCTURED_INTERFACE_PROMPT
