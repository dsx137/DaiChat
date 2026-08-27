from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
import yaml


from src.core.text import replace_placeholder
from src.core.turns import ModReference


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


class ModPart(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    desc: str = Field(min_length=1)
    info: str | None = Field(default=None, min_length=1)
    details: tuple["ModPart", ...] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def require_info_or_details(self) -> "ModPart":
        if self.info is None and self.details is None:
            raise ValueError("either info or details is required")
        return self


ModPart.model_rebuild()
_MOD_DOCUMENT_ADAPTER = TypeAdapter(
    Annotated[tuple[ModPart, ...], Field(min_length=1)]
)


class ModAccessError(Exception):
    def __init__(self, backend_id: str, path: str, reason: str) -> None:
        self.backend_id = backend_id
        self.path = path
        self.reason = reason
        super().__init__(reason)

    def __str__(self) -> str:
        location = self.backend_id if not self.path else f"{self.backend_id}:{self.path}"
        return f"Cannot access backend mod {location}: {self.reason}"


@dataclass(slots=True)
class BackendCatalog:
    entries: tuple[BackendEntry, ...]
    _resources: Mapping[str, ModPart]
    _loaded: list[ModReference] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._loaded = [ModReference(entry.id) for entry in self.entries]

    @property
    def loaded_references(self) -> tuple[ModReference, ...]:
        return tuple(self._loaded)

    @property
    def loaded_mods(self) -> tuple[str, ...]:
        return tuple(self.render(reference) for reference in self._loaded)

    def catalog_index(self) -> str:
        return "\n".join(
            f"- {entry.id}: {entry.description}" for entry in self.entries
        )

    def restore(self, references: tuple[ModReference, ...] | None) -> None:
        restored = (
            tuple(ModReference(entry.id) for entry in self.entries)
            if references is None
            else references
        )
        self._loaded = []
        for reference in restored:
            self._resolve_reference(reference.backend_id, reference.path)
            if reference not in self._loaded:
                self._loaded.append(reference)

    def load(self, backend_id: str, *, path: str = "") -> str:
        reference = self._resolve(backend_id, path)
        if reference not in self._loaded:
            self._loaded.append(reference)
        return self.render(reference)

    def drop(self, backend_id: str, *, path: str = "") -> str:
        reference = self._resolve(backend_id, path)
        if reference in self._loaded:
            self._loaded.remove(reference)
        location = reference.backend_id
        if reference.path:
            location = f"{location}:{'/'.join(reference.path)}"
        return f"Dropped {location}"

    def render(self, reference: ModReference) -> str:
        return _render_part(self._resolve_reference(reference.backend_id, reference.path))

    def _resolve(self, backend_id: str, path: str) -> ModReference:
        try:
            parts = _path_parts(path)
        except ValueError as error:
            raise ModAccessError(backend_id, path, str(error)) from None
        resource = self._resources.get(backend_id)
        if resource is None:
            raise ModAccessError(backend_id, path, "resource is not selected")
        canonical: list[str] = []
        target = resource
        for segment in parts:
            child = _child_at(target, segment)
            if child is None:
                raise ModAccessError(backend_id, path, "section was not found")
            canonical.append(child.name)
            target = child
        return ModReference(backend_id, tuple(canonical))

    def _resolve_reference(
        self, backend_id: str, path: tuple[str, ...]
    ) -> ModPart:
        resource = self._resources.get(backend_id)
        if resource is None:
            raise ModAccessError(backend_id, "/".join(path), "resource is not selected")
        target = _resource_at(resource, path)
        if target is None:
            raise ModAccessError(backend_id, "/".join(path), "section was not found")
        return target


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
            path.name,
            replace_placeholder(path.read_text(encoding="utf-8"), values),
        )
    return mods


def expand_frontend_mods(mods: Mapping[str, Mod], selected: tuple[str, ...] | list[str]) -> str:
    return "\n\n".join(mods[name].content for name in selected if name in mods)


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
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        for root in _MOD_DOCUMENT_ADAPTER.validate_python(raw):
            resource = _replace_mod_part(root, values)
            resource_id = resource.name
            if resource_id in resources:
                raise ValueError(f"Duplicate backend mod root name: {resource_id}")
            resources[resource_id] = resource
            entries.append(BackendEntry(resource_id, resource.name, resource.desc))
    return BackendCatalog(tuple(entries), resources)


def _replace_mod_part(part: ModPart, values: Mapping[str, str]) -> ModPart:
    return part.model_copy(
        update={
            "name": replace_placeholder(part.name, values),
            "desc": replace_placeholder(part.desc, values),
            "info": (
                replace_placeholder(part.info, values)
                if part.info is not None
                else None
            ),
            "details": (
                tuple(_replace_mod_part(child, values) for child in part.details)
                if part.details is not None
                else None
            ),
        }
    )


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
    next_resource = _child_at(resource, parts[0])
    return _resource_at(next_resource, parts[1:]) if next_resource is not None else None


def _child_at(resource: ModPart, segment: str) -> ModPart | None:
    children = resource.details
    if children is None:
        return None
    if segment.isascii() and segment.isdecimal():
        index = int(segment)
        return children[index] if index < len(children) else None
    return next(
        (child for child in children if _child_name_matches(child, segment)),
        None,
    )


def _child_name_matches(child: ModPart, segment: str) -> bool:
    return child.name.casefold() == segment.casefold()


def _render_part(part: ModPart) -> str:
    lines = [f"{part.name}: {part.desc}"]
    if part.info is not None:
        lines.append(part.info)
    if part.details is not None:
        lines.extend(f"- {child.name}: {child.desc}" for child in part.details)
    return "\n".join(lines)
