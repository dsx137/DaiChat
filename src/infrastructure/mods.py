from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.core.text import replace_placeholder


@dataclass(frozen=True, slots=True)
class Mod:
    content: str


def discover_frontend_mods(
    directory: Path, values: Mapping[str, str]
) -> dict[str, Mod]:
    mods: dict[str, Mod] = {}
    if not directory.exists():
        return mods
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        mods[path.name] = Mod(
            replace_placeholder(path.read_text(encoding="utf-8"), values),
        )
    return mods


def expand_frontend_mods(mods: Mapping[str, Mod], selected: tuple[str, ...] | list[str]) -> str:
    return "\n\n".join(mods[name].content for name in selected if name in mods)
