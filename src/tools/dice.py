from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Final

from src.core.chat import Tool, ToolResult


_DICE: Final = re.compile(r"^(\d*)d(\d+)([+-]\d+)?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Roll:
    expression: str
    rolls: list[int]
    modifier: int

    @property
    def notation(self) -> str:
        total = sum(self.rolls) + self.modifier
        base = "+".join(str(roll) for roll in self.rolls)
        shown = f"({base})" if len(self.rolls) > 1 else base
        suffix = f"+{self.modifier}" if self.modifier > 0 else str(self.modifier) if self.modifier else ""
        detail = f" [{shown}{suffix}]" if len(self.rolls) > 1 or self.modifier else ""
        return f"{self.expression} = {total}{detail}"


def _roll(arguments: dict[str, object]) -> ToolResult:
    expression = str(arguments.get("expression", "d20")).strip()
    matched = _DICE.match(expression)
    if matched is None:
        return ToolResult(f"Error: Invalid dice expression: {expression!r}. Use formats like d20, 2d6, 1d8+3.")
    count_text, sides_text, modifier_text = matched.groups()
    count = int(count_text) if count_text else 1
    sides = int(sides_text)
    modifier = int(modifier_text) if modifier_text else 0
    if not 1 <= count <= 100:
        return ToolResult(f"Error: Dice count must be 1-100, got {count}")
    if not 2 <= sides <= 1000:
        return ToolResult(f"Error: Dice sides must be 2-1000, got {sides}")
    roll = Roll(expression, [random.randint(1, sides) for _ in range(count)], modifier)
    return ToolResult(roll.notation, (f"🎲 {roll.notation}",))


ROLL_DICE_TOOL = Tool(
    name="roll_dice",
    description=(
        "Roll dice using standard RPG notation. Use this tool whenever an action has an uncertain "
        "outcome. Always roll before narrating the outcome."
    ),
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "Examples: d20, 2d6, 1d8+3."}},
        "required": ["expression"],
    },
    execute=_roll,
)
