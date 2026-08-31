from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape
from typing import Protocol, TypeVar, assert_never

from pydantic import BaseModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)

from src.core.turns import DeleteOperation, MergeOperation, PatchOperation, SetOperation


OutputT = TypeVar("OutputT")


class AgentResultLike(Protocol[OutputT]):
    output: OutputT

    def new_messages(self) -> Sequence[ModelMessage]: ...


def format_agent_trace(
    agent_name: str,
    agent_input: str,
    result: AgentResultLike[OutputT],
    *,
    round_number: int = 1,
    include_round_result: bool = True,
) -> str:
    """Format one backend agent run without changing its message history."""
    lines = [
        f"## Round {round_number}",
        f"**Agent:** {escape(agent_name)}",
        _details("Input", agent_input),
    ]
    exchange_number = 0
    for message in result.new_messages():
        match message:  # noqa: MATCH_OK - preserve unsupported future message types
            case ModelRequest():
                exchange_number += 1
                lines.extend(
                    (
                        f"### Exchange {exchange_number}",
                        _details(
                            f"Request (Round {exchange_number} request:)",
                            _format_model_request(message),
                        ),
                    )
                )
            case ModelResponse():
                lines.extend(
                    (
                        _details(
                            f"Response (Round {max(exchange_number, 1)} response:)",
                            _format_model_response(message),
                        ),
                    )
                )
            case unknown:
                lines.append(_details("Message", str(unknown)))
    if include_round_result:
        lines.append(_details("Round result", _format_agent_output(result.output)))
    prefix = "" if round_number == 1 else "\n\n---\n\n"
    return prefix + "\n\n".join(lines)


def format_scriber_operations(operations: Sequence[PatchOperation]) -> str:
    if not operations:
        return "No state changes."
    lines: list[str] = []
    for operation in operations:
        match operation:
            case SetOperation(path=path, value=value, op=op) | MergeOperation(
                path=path, value=value, op=op
            ):
                value_json = json.dumps(value, ensure_ascii=False, indent=2)
                lines.append(f"- `{op}` `{path}`\n\n```json\n{value_json}\n```")
            case DeleteOperation(path=path, op=op):
                lines.append(f"- `{op}` `{path}`")
            case unreachable:
                assert_never(unreachable)
    return "\n\n".join(lines)


def _details(summary: str, content: str) -> str:
    return (
        "<details>\n"
        f"<summary>{escape(summary)}</summary>\n\n"
        f"<pre><code>{escape(content)}</code></pre>\n"
        "</details>"
    )


def _format_model_request(message: ModelRequest) -> str:
    parts: list[str] = []
    if message.instructions:
        parts.append(f"Instructions:\n{message.instructions}")
    parts.extend(_format_request_part(part) for part in message.parts)
    return "\n".join(parts) or "(empty)"


def _format_request_part(part: ModelRequestPart) -> str:
    match part:  # noqa: MATCH_OK - preserve unsupported future request parts
        case SystemPromptPart(content=content):
            return f"System message:\n{content}"
        case UserPromptPart(content=content):
            return f"User message:\n{_format_user_content(content)}"
        case ToolReturnPart(
            tool_name=tool_name,
            content=content,
            outcome=outcome,
            tool_call_id=tool_call_id,
        ):
            return (
                f"Tool return: {tool_name} ({outcome})\n"
                f"Call ID: {tool_call_id}\n"
                f"Content:\n{content}"
            )
        case unknown:
            return f"Part ({type(unknown).__name__}): {unknown}"


def _format_model_response(message: ModelResponse) -> str:
    parts: list[str] = []
    for part in message.parts:
        match part:  # noqa: MATCH_OK - preserve unsupported future response parts
            case TextPart(content=content):
                parts.append(f"Model output:\n{content}")
            case ThinkingPart(content=content):
                parts.append(f"Model thinking:\n{content}")
            case ToolCallPart(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
            ):
                parts.append(
                    f"Tool call: {tool_name}\n"
                    f"Call ID: {tool_call_id}\n"
                    f"Arguments:\n{part.args_as_json_str()}"
                )
            case unknown:
                parts.append(f"Part ({type(unknown).__name__}): {unknown}")
    return "\n".join(parts) or "(empty)"


def _format_user_content(content: str | Sequence[UserContent]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(str(item) for item in content)


def _format_agent_output(output: OutputT) -> str:
    if isinstance(output, BaseModel):
        return output.model_dump_json(indent=2)
    return str(output)
