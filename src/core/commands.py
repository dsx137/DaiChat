from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.core.chat import Attachment, ChatSession, Role

CONTINUE_PROMPT = (
    '<template id="hiddenContent-ctn">'
    "You are not an assistant right now. You are resuming an interrupted output stream.\n\n"
    "Your only job is to write starting from the exact character immediately after the last character of the prior output. "
    "Nothing can come before that character — no space, no newline, no punctuation, nothing.\n\n"
    "Do not open with anything. Do not close with anything. Do not echo, repeat, or rewrite any word, sentence pattern, "
    "paragraph structure, or formatting convention that already appeared before the cut point — not even subtly. "
    "Do not reopen a code block, re-emit a heading, or restart a list. Do not summarize or restate what came before.\n\n"
    "Before writing, silently confirm what the last character of the prior output is. Your first character must be the direct "
    "successor of the last character of the prior output. If it is not, start over internally until it is.\n\nStart now.</template>"
)

HANDOFF_PROMPT = """<template id="hiddenContent-handoff">
Extract the relevant context from the story or roleplay above so the narrative can continue consistently. Write from my perspective in the first person, using phrasing such as "I established...", "I decided...", "My character...", or "I told you to portray...".

Use my request below to determine which details matter. Consider, where relevant:

- What just happened, and at what exact moment did the previous scene end?
- What did my character do, say, discover, or decide, and what consequences have already occurred?
- Which characters are currently present, where are they positioned, what are they doing, and what are their current facial expressions, demeanor, or posture?
- Who do I control, who do you control, and what limits did I establish on character agency or god-modding?
- What are the active characters' goals, emotional states, injuries, relationships, conflicts, and immediate intentions?
- What does each relevant character know, believe, suspect, or misunderstand?
- Which information is private, secret, known only to certain characters, or available only to the reader or narrator?
- What established facts about the setting, lore, history, factions, technology, magic, or other systems must remain consistent?
- What plot outline, character arc, scene direction, theme, foreshadowing, or intended outcome did I provide?
- What stylistic instructions remain active, including POV, tense, tone, pacing, prose style, dialogue balance, and preferred level of detail?
- What content boundaries, prohibited developments, or consent requirements did I establish?
- What unresolved conflicts, promises, mysteries, threats, deadlines, or pending choices are currently active?
- What physical details are necessary for continuity, such as location, time, weather, each character's current clothing/attire, injuries, important objects, entrances, exits, or distances?

Extract only what is useful for my specific request below. Do not answer irrelevant questions or mechanically summarize the entire conversation. Choose a level of detail appropriate to the complexity of the next scene.

Prioritize current narrative state, character motivations and relationships, causal continuity, established rules, and active constraints. Avoid line-by-line dialogue summaries and minor background details unless their exact wording or presence is important to continuity.

Clearly distinguish between:
- Confirmed facts
- A character's beliefs, claims, or limited knowledge
- Hints, foreshadowing, and reasonable inferences
- Undecided or unresolved elements

Do not continue the story, invent dialogue, add new lore, resolve ambiguities, or make new decisions for any character. Preserve uncertainty where the source conversation is uncertain.

Format:
- Plain-text bullet points
- No Markdown headers
- No bold, italics, or code fences
- Write from my first-person perspective
- Organize by narrative importance rather than message order
</template>
"""

GenerationMode = Literal["send", "regenerate", "continue"]


@dataclass(frozen=True, slots=True)
class GenerationIntent:
    mode: GenerationMode
    prompt: str = ""
    attachments: tuple[Attachment, ...] = ()


@dataclass(frozen=True, slots=True)
class CommandResult:
    message: str | None = None
    generation: GenerationIntent | None = None
    verbose_enabled: bool | None = None
    debug_output: str | None = None


def process_command(
    session: ChatSession, command: str, verbose: bool = False
) -> CommandResult:
    parts = command.split()
    command_name = f"{parts[0].removeprefix('/').upper()}_COMMAND" if parts else ""
    match parts:
        case ["/nickname", *nickname]:
            session.nickname = " ".join(nickname)
            return CommandResult(message=f"Nickname changed to {session.nickname}.")
        case ["/clear"]:
            session.clear_history()
            return CommandResult(message="Chat history cleared.")
        case ["/nmp"]:
            # "nmp" = no model prefix: clear preset assistant messages so the model replies
            # without prepending its persona prefix (e.g. "As [nickname], ...").
            for message in session.preset:
                if message.role is Role.ASSISTANT:
                    message.content = "get"
            return CommandResult(message="Done.")
        case ["/back"]:
            if not session.go_back():
                return CommandResult(message="Chat history too short to go back.")
            return CommandResult(message="Chat history back.")
        case ["/reply", *content]:
            if not session.replace_reply(" ".join(content)):
                return CommandResult(message="Chat history too short.")
            return CommandResult(message="Reply changed.")
        case ["/handoff"]:
            return CommandResult(
                generation=GenerationIntent("send", f"{command_name}\n{HANDOFF_PROMPT}")
            )
        case ["/raw", *content]:
            return CommandResult(
                generation=GenerationIntent(
                    "send", f"{command_name}\n{' '.join(content)}"
                )
            )
        case ["/debug", "verbose"]:
            enabled = not verbose
            return CommandResult(
                message=f"Verbose HTTP logging {'enabled' if enabled else 'disabled'}.",
                verbose_enabled=enabled,
            )
        case ["/debug", "history"]:
            history = "\n".join(
                f"{message.role.value}: {message.content}"
                for message in session.history
            )
            return CommandResult(
                message="History written to data/debug.log.",
                debug_output=f"=== CURRENT HISTORY ===\n{history}\n=== END HISTORY ===",
            )
        case _:
            return CommandResult(message="Command not found.")
