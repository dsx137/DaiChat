import random
import re
from dataclasses import dataclass

import streamlit as st

from ..base.api import Tool

DICE_EXPR_RE = re.compile(r"^(\d*)d(\d+)([+-]\d+)?$", re.IGNORECASE)


@dataclass
class RollResult:
    expression: str
    rolls: list[int]
    modifier: int
    total: int

    @property
    def notation(self) -> str:
        rolls_str = "+".join(str(r) for r in self.rolls)
        if len(self.rolls) > 1:
            base = f"({rolls_str})"
        else:
            base = rolls_str
        if self.modifier > 0:
            return f"{self.expression} = {self.total} [{base}+{self.modifier}]"
        if self.modifier < 0:
            return f"{self.expression} = {self.total} [{base}{self.modifier}]"
        if len(self.rolls) > 1:
            return f"{self.expression} = {self.total} [{base}]"
        return f"{self.expression} = {self.total}"


def parse_and_roll(expression: str) -> RollResult:
    expr = expression.strip()
    match = DICE_EXPR_RE.match(expr)
    if not match:
        raise ValueError(
            f"Invalid dice expression: {expression!r}. Use formats like d20, 2d6, 1d8+3."
        )
    count_str, sides_str, modifier_str = match.groups()
    count = int(count_str) if count_str else 1
    sides = int(sides_str)
    modifier = int(modifier_str) if modifier_str else 0
    if not (1 <= count <= 100):
        raise ValueError(f"Dice count must be 1-100, got {count}")
    if not (2 <= sides <= 1000):
        raise ValueError(f"Dice sides must be 2-1000, got {sides}")
    rolls = [random.randint(1, sides) for _ in range(count)]
    return RollResult(
        expression=expr, rolls=rolls, modifier=modifier, total=sum(rolls) + modifier
    )


def _executor(args: dict) -> str:
    expression = args.get("expression", "d20")
    try:
        result = parse_and_roll(expression)
        notation = result.notation
        try:
            st.toast(f"🎲 {notation}")
        except Exception:
            pass
        return notation
    except ValueError as e:
        return f"Error: {e}"


ROLL_DICE_TOOL = Tool(
    name="roll_dice",
    description=(
        "Roll dice using standard RPG notation. "
        "Use this tool whenever an action has an uncertain outcome: skill checks, attack rolls, saving throws, random events, etc. "
        "Always roll BEFORE narrating the outcome of uncertain actions. "
        "Interpret the result in context (higher = better, unless stated otherwise). "
        "Do NOT roll for purely descriptive actions or meta questions. "
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": (
                    "Dice expression in standard RPG notation. Examples: 'd20', '2d6', '1d8+3', '3d6-1'"
                ),
            }
        },
        "required": ["expression"],
    },
    executor=_executor,
)
