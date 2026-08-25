"""Schemas and normalized commands for the structured action interface."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


StepCount = Annotated[int, Field(ge=1, le=100)]


class ForwardArguments(_StrictSchema):
    max_steps: StepCount = 1
    sprint: bool = False
    sneak: bool = False
    jump: bool = False

    @model_validator(mode="after")
    def reject_sprint_and_sneak(self) -> "ForwardArguments":
        if self.sprint and self.sneak:
            raise ValueError("sprint and sneak cannot both be true")
        return self


class MovementArguments(_StrictSchema):
    max_steps: StepCount = 1
    sneak: bool = False
    jump: bool = False


class AttackArguments(_StrictSchema):
    max_steps: StepCount = 1


class CameraArguments(_StrictSchema):
    delta_yaw: Annotated[float, Field(ge=-180.0, le=180.0)]
    delta_pitch: Annotated[float, Field(ge=-90.0, le=90.0)]


class NoArguments(_StrictSchema):
    pass


class ForwardAction(_StrictSchema):
    name: Literal["forward"]
    arguments: ForwardArguments = Field(default_factory=ForwardArguments)


class BackwardAction(_StrictSchema):
    name: Literal["backward"]
    arguments: MovementArguments = Field(default_factory=MovementArguments)


class MoveLeftAction(_StrictSchema):
    name: Literal["move_left"]
    arguments: MovementArguments = Field(default_factory=MovementArguments)


class MoveRightAction(_StrictSchema):
    name: Literal["move_right"]
    arguments: MovementArguments = Field(default_factory=MovementArguments)


class JumpAction(_StrictSchema):
    name: Literal["jump"]
    arguments: NoArguments = Field(default_factory=NoArguments)


class CameraAction(_StrictSchema):
    name: Literal["camera"]
    arguments: CameraArguments


class AttackAction(_StrictSchema):
    name: Literal["attack"]
    arguments: AttackArguments = Field(default_factory=AttackArguments)


class UseAction(_StrictSchema):
    name: Literal["use"]
    arguments: NoArguments = Field(default_factory=NoArguments)


class DropAction(_StrictSchema):
    name: Literal["drop"]
    arguments: NoArguments = Field(default_factory=NoArguments)


class NoOpAction(_StrictSchema):
    name: Literal["no_op"]
    arguments: NoArguments = Field(default_factory=NoArguments)


class FinishAction(_StrictSchema):
    name: Literal["finish"]
    arguments: NoArguments = Field(default_factory=NoArguments)


StructuredAction = Annotated[
    Union[
        ForwardAction,
        BackwardAction,
        MoveLeftAction,
        MoveRightAction,
        JumpAction,
        CameraAction,
        AttackAction,
        UseAction,
        DropAction,
        NoOpAction,
        FinishAction,
    ],
    Field(discriminator="name"),
]


class StructuredDecision(_StrictSchema):
    """Exactly one high-level action plus decision-level reasoning and memory."""

    thought: str
    memory_update: str
    action: StructuredAction


def structured_decision_response_format() -> dict[str, Any]:
    """OpenAI-compatible JSON Schema response format for providers."""

    schema = copy.deepcopy(StructuredDecision.model_json_schema())
    _make_provider_schema_strict(schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_decision",
            "strict": True,
            "schema": schema,
        },
    }


def _make_provider_schema_strict(node: Any) -> None:
    """Convert Pydantic defaults/discriminators to the strict API subset.

    Pydantic keeps defaulted model fields out of ``required``. OpenAI-style
    strict schemas require every declared property to be required, even when
    the local validation model can supply a default for compatible providers.
    """

    if isinstance(node, dict):
        node.pop("default", None)
        node.pop("discriminator", None)
        properties = node.get("properties")
        if isinstance(properties, dict):
            node["required"] = list(properties)
            node["additionalProperties"] = False
        for value in node.values():
            _make_provider_schema_strict(value)
    elif isinstance(node, list):
        for value in node:
            _make_provider_schema_strict(value)


@dataclass(frozen=True)
class ActionCommand:
    """Provider-independent, normalized command consumed by ActionExpander."""

    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_decision(cls, decision: StructuredDecision) -> "ActionCommand":
        return cls(
            name=decision.action.name,
            arguments=decision.action.arguments.model_dump(),
        )

    @property
    def requested_env_steps(self) -> int:
        if self.name == "finish":
            return 0
        if self.name in {
            "forward", "backward", "move_left", "move_right", "attack"
        }:
            return int(self.arguments.get("max_steps", 1))
        return 1

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": dict(self.arguments)}


def fallback_no_op_decision(long_term_memory: str) -> StructuredDecision:
    """Return a validated safe fallback without changing memory semantics."""

    return StructuredDecision.model_validate({
        "thought": "I am experiencing technical difficulties and will stay still.",
        "memory_update": long_term_memory,
        "action": {"name": "no_op", "arguments": {}},
    })
