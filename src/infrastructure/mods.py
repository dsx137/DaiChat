from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import yaml


_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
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
class _BackendResource:
    identifier: str
    name: str
    description: str
    kind: str
    content: str = ""
    children: tuple[_BackendResource, ...] = ()


@dataclass(frozen=True, slots=True)
class BackendCatalog:
    entries: tuple[BackendEntry, ...]
    _resources: Mapping[str, _BackendResource]

    def read(self, backend_id: str, *, path: str = "") -> str:
        resource = self._resources.get(backend_id)
        if resource is None:
            raise ModAccessError(backend_id, path, "resource is not selected")
        target = _resource_at(resource, path.split("/") if path else ())
        if target is None:
            raise ModAccessError(backend_id, path, "section was not found")
        if target.kind == "raw":
            return target.content
        return "\n".join(
            f"- {child.name}: {child.description}".rstrip(": ")
            for child in target.children
        )


def replace_placeholder(text: str, values: Mapping[str, str]) -> str:
    return _PLACEHOLDER.sub(
        lambda match: values.get(match.group(1), match.group(0)),
        text,
    )


def discover_frontend_mods(directory: Path) -> dict[str, Mod]:
    mods: dict[str, Mod] = {}
    if not directory.exists():
        return mods
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".json", ".txt", ".yaml", ".yml"}:
            continue
        raw = _load_file(path)
        if isinstance(raw, str):
            mods[path.name] = Mod(path.name, raw)
        elif isinstance(raw, Mapping):
            name = str(raw.get("name", path.name))
            mods[path.name] = Mod(name, _content(raw.get("content", "")), str(raw.get("desc", "")))
    return mods


def expand_frontend_mods(mods: Mapping[str, Mod], selected: tuple[str, ...] | list[str]) -> str:
    parts = [f"{name}:{{{mods[name].content}}}" for name in selected if name in mods]
    return f"mods:[{','.join(parts)}]" if parts else ""


def build_backend_catalog(directory: Path, selected: tuple[str, ...] | list[str]) -> BackendCatalog:
    resources: dict[str, _BackendResource] = {}
    entries: list[BackendEntry] = []
    for identifier in selected:
        path = directory / identifier
        if not path.is_file():
            continue
        raw = _load_file(path)
        resource = _resource_from_value(identifier, raw)
        resources[identifier] = resource
        entries.append(BackendEntry(identifier, resource.name, resource.description))
    return BackendCatalog(tuple(entries), resources)


def _load_file(path: Path) -> YamlValue:
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _content(value: YamlValue) -> str:
    if isinstance(value, str):
        return value
    return yaml.safe_dump(value, allow_unicode=True, sort_keys=False).strip()


def _resource_from_value(identifier: str, value: YamlValue) -> _BackendResource:
    if isinstance(value, str):
        return _BackendResource(identifier, identifier, "", "raw", value)
    if not isinstance(value, Mapping):
        return _BackendResource(identifier, identifier, "", "raw", _content(value))
    name = str(value.get("name", identifier))
    description = str(value.get("desc", value.get("description", "")))
    kind = str(value.get("type", "raw"))
    if kind == "raw":
        return _BackendResource(identifier, name, description, kind, _content(value.get("content", "")))
    content = value.get("content", [])
    children = tuple(
        _resource_from_value(str(index), child)
        for index, child in enumerate(content if isinstance(content, list) else [])
    )
    return _BackendResource(identifier, name, description, kind, children=children)


def _resource_at(resource: _BackendResource, parts: tuple[str, ...]) -> _BackendResource | None:
    if not parts:
        return resource
    next_resource = next((child for child in resource.children if child.name == parts[0]), None)
    return _resource_at(next_resource, parts[1:]) if next_resource is not None else None
