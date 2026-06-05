import os
import re
import copy
from typing import Dict, List

from ..base.api import Message

_HIDDEN_CONTENT_RE = re.compile(
    r"<template\s+id\s*=\s*\"hiddenContent-[^\"]*\"[^>]*>[\s\S]*?</template>",
)
_THINKING_RE = re.compile(
    r"<thinking>[\s\S]*?</thinking>",
)
_OPEN_THINKING_RE = re.compile(
    r"<thinking>[\s\S]*$",
)


def strip_context(messages: List[Message]) -> List[Message]:
    result: List[Message] = []
    for msg in messages:
        content = msg.content
        content = _HIDDEN_CONTENT_RE.sub("", content)
        content = _THINKING_RE.sub("", content)
        content = _OPEN_THINKING_RE.sub("", content)
        content = content.strip()
        if not content and not msg.attachments:
            content = "[content removed]"
        result.append(Message(msg.role, content, msg.attachments))
    return result


def get_param(name: str, prompt: str = None) -> str:
    return (
        os.environ.get(name)
        if os.environ.get(name)
        else input(prompt if prompt else f"Enter your {name}: ")
    )


def get_env(name: str, default: str = None) -> str:
    return os.getenv(name) if os.getenv(name) else default


def replace_placeholder(text: str, placeholder: Dict[str, str]) -> str:
    for key, value in placeholder.items():
        text = text.replace(f"{{{key}}}", value)
    return text
