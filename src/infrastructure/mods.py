from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
import yaml


from src.core.text import replace_placeholder
YamlValue: TypeAlias = (
    str | int | float | bool | None | list["YamlValue"] | dict[str, "YamlValue"]
)


@dataclass(frozen=True, slots=True)
class Mod:
    name: str
    content: str
    description: str = ""


@dataclass(frozen=True, slots=True)
class BackendEntry:
    id: str
    name: str
    description: str = ""


class RawModPart(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["raw"]
    content: str = Field(min_length=1)


class ProgressiveModPart(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["progressive"]
    name: str = Field(min_length=1)
    desc: str = Field(min_length=1)
    content: tuple["ModPart", ...]


ModPart: TypeAlias = Annotated[
    RawModPart | ProgressiveModPart,
    Field(discriminator="type"),
]
ProgressiveModPart.model_rebuild()
_MOD_PART_ADAPTER = TypeAdapter(ModPart)


class ModAccessError(Exception):
    def __init__(self, backend_id: str, path: str, reason: str) -> None:
        self.backend_id = backend_id
        self.path = path
        self.reason = reason
        super().__init__(reason)

    def __str__(self) -> str:
        location = self.backend_id if not self.path else f"{self.backend_id}:{self.path}"
        return f"Cannot read backend mod {location}: {self.reason}"


@dataclass(frozen=True, slots=True)
class BackendCatalog:
    entries: tuple[BackendEntry, ...]
    _resources: Mapping[str, ModPart]

    def read(self, backend_id: str, *, path: str = "") -> str:
        resource = self._resources.get(backend_id)
        if resource is None:
            raise ModAccessError(backend_id, path, "resource is not selected")
        try:
            parts = _path_parts(path)
        except ValueError as error:
            raise ModAccessError(backend_id, path, str(error)) from None
        target = _resource_at(resource, parts)
        if target is None:
            raise ModAccessError(backend_id, path, "section was not found")
        return _render_part(target)


def discover_frontend_mods(
    directory: Path, values: Mapping[str, str]
) -> dict[str, Mod]:
    mods: dict[str, Mod] = {}
    if not directory.exists():
        return mods
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".json", ".txt", ".yaml", ".yml"}:
            continue
        raw = _load_file(path)
        if isinstance(raw, str):
            mods[path.name] = Mod(path.name, replace_placeholder(raw, values))
        elif isinstance(raw, Mapping):
            name = str(raw.get("name", path.name))
            mods[path.name] = Mod(
                name,
                replace_placeholder(_content(raw.get("content", "")), values),
                str(raw.get("desc", "")),
            )
    return mods


def expand_frontend_mods(mods: Mapping[str, Mod], selected: tuple[str, ...] | list[str]) -> str:
    parts = [f"{name}:{{{mods[name].content}}}" for name in selected if name in mods]
    return f"mods:[{','.join(parts)}]" if parts else ""


def build_backend_catalog(
    directory: Path,
    selected: tuple[str, ...] | list[str],
    values: Mapping[str, str],
) -> BackendCatalog:
    resources: dict[str, ModPart] = {}
    entries: list[BackendEntry] = []
    for identifier in selected:
        path = directory / identifier
        if not path.is_file():
            continue
        raw = _load_file(path)
        resource = _replace_mod_part(
            _MOD_PART_ADAPTER.validate_python(raw), values
        )
        resources[identifier] = resource
        match resource:
            case RawModPart():
                entries.append(BackendEntry(identifier, identifier))
            case ProgressiveModPart(name=name, desc=description):
                entries.append(BackendEntry(identifier, name, description))
            case unreachable:
                raise AssertionError(f"Unknown mod part: {unreachable!r}")
    return BackendCatalog(tuple(entries), resources)


def _replace_mod_part(part: ModPart, values: Mapping[str, str]) -> ModPart:
    match part:
        case RawModPart(content=content):
            return part.model_copy(update={"content": replace_placeholder(content, values)})
        case ProgressiveModPart(content=children):
            return part.model_copy(
                update={
                    "content": tuple(
                        _replace_mod_part(child, values) for child in children
                    )
                }
            )
        case unreachable:
            raise AssertionError(f"Unknown mod part: {unreachable!r}")


def _load_file(path: Path) -> YamlValue:
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _content(value: YamlValue) -> str:
    if isinstance(value, str):
        return value
    return yaml.safe_dump(value, allow_unicode=True, sort_keys=False).strip()


def _path_parts(path: str) -> tuple[str, ...]:
    if not path:
        return ()
    if "\\" in path or "\x00" in path:
        raise ValueError("unsafe path")
    parts = tuple(path.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("unsafe path")
    return parts


def _resource_at(resource: ModPart, parts: tuple[str, ...]) -> ModPart | None:
    if not parts:
        return resource
    match resource:
        case RawModPart():
            return None
        case ProgressiveModPart(content=children):
            segment = parts[0]
            if segment.isascii() and segment.isdecimal():
                index = int(segment)
                next_resource = children[index] if index < len(children) else None
            else:
                next_resource = next(
                    (
                        child
                        for child in children
                        if _child_name_matches(child, segment)
                    ),
                    None,
                )
            return _resource_at(next_resource, parts[1:]) if next_resource is not None else None
        case unreachable:
            raise AssertionError(f"Unknown mod part: {unreachable!r}")


def _child_name_matches(child: ModPart, segment: str) -> bool:
    match child:
        case RawModPart():
            return False
        case ProgressiveModPart(name=name):
            return name.casefold() == segment.casefold()
        case unreachable:
            raise AssertionError(f"Unknown mod part: {unreachable!r}")


def _render_part(part: ModPart) -> str:
    match part:
        case RawModPart(content=content):
            return content
        case ProgressiveModPart(name=name, desc=description, content=children):
            lines = [f"{name}: {description}".rstrip(": ")]
            for child in children:
                match child:
                    case RawModPart(content=content):
                        lines.append(content)
                    case ProgressiveModPart(name=child_name, desc=child_description):
                        lines.append(
                            f"- {child_name}: {child_description}".rstrip(": ")
                        )
                    case unreachable:
                        raise AssertionError(f"Unknown mod part: {unreachable!r}")
            return "\n".join(lines)
        case unreachable:
            raise AssertionError(f"Unknown mod part: {unreachable!r}")
