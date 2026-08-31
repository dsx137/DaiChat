from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
import yaml


from src.core.text import replace_placeholder
from src.core.turns import JsonObject, ModReference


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
    def __init__(self, backend_id: str, path: tuple[str, ...], reason: str) -> None:
        self.backend_id = backend_id
        self.path = path
        self.reason = reason
        super().__init__(reason)

    def __str__(self) -> str:
        location = self.backend_id if not self.path else f"{self.backend_id}:{self.path!r}"
        return f"Cannot access backend mod {location}: {self.reason}"


@dataclass(slots=True)
class ModCatalog:
    entries: tuple[BackendEntry, ...]
    _resources: Mapping[str, ModPart]
    _loaded: list[ModReference] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._loaded = [ModReference(entry.id) for entry in self.entries]

    @property
    def loaded_references(self) -> tuple[ModReference, ...]:
        return tuple(self._loaded)

    def to_tree(self) -> list[JsonObject]:
        return [
            _project_mod_part(
                self._resources[entry.id], ModReference(entry.id), self._loaded
            )
            for entry in self.entries
        ]

    def restore(self, references: tuple[ModReference, ...] | None) -> None:
        loaded = [ModReference(entry.id) for entry in self.entries]
        canonical = (
            []
            if references is None
            else [
                self._resolve(reference.backend_id, reference.path)
                for reference in references
            ]
        )
        for reference in sorted(canonical, key=lambda candidate: len(candidate.path)):
            if reference not in loaded:
                loaded.append(reference)
        for reference in loaded:
            self._require_loaded_ancestors(reference, loaded)
        self._loaded = loaded

    def load(self, backend_id: str, *, path: tuple[str, ...] = ()) -> str:
        reference = self._resolve(backend_id, path, loaded=self._loaded)
        self._require_loaded_ancestors(reference, self._loaded)
        if reference not in self._loaded:
            self._loaded.append(reference)
        return self.render(reference)

    def drop(self, backend_id: str, *, path: tuple[str, ...] = ()) -> str:
        reference = self._resolve(backend_id, path, loaded=self._loaded)
        if not reference.path:
            raise ModAccessError(backend_id, path, "root cannot be dropped")
        self._require_loaded_ancestors(reference, self._loaded, error_path=path)
        self._loaded = [
            loaded
            for loaded in self._loaded
            if loaded.backend_id != reference.backend_id
            or loaded.path[: len(reference.path)] != reference.path
        ]
        location = reference.backend_id
        location = f"{location}:{'/'.join(reference.path)}"
        return f"Dropped {location}"

    def render(self, reference: ModReference) -> str:
        return _render_part(self._resolve_reference(reference.backend_id, reference.path))

    def _resolve(
        self,
        backend_id: str,
        path: tuple[str, ...],
        *,
        loaded: list[ModReference] | None = None,
    ) -> ModReference:
        resource = self._resources.get(backend_id)
        if resource is None:
            raise ModAccessError(backend_id, path, "resource is not selected")
        reference = ModReference(backend_id)
        target = resource
        for segment in path:
            if loaded is not None and reference not in loaded:
                raise ModAccessError(backend_id, path, "parent section is not loaded")
            child = _child_at(target, segment)
            if child is None:
                raise ModAccessError(backend_id, path, "section was not found")
            reference = ModReference(backend_id, reference.path + (child.name,))
            target = child
        return reference

    def _resolve_reference(
        self, backend_id: str, path: tuple[str, ...]
    ) -> ModPart:
        resource = self._resources.get(backend_id)
        if resource is None:
            raise ModAccessError(backend_id, path, "resource is not selected")
        target = _resource_at(resource, path)
        if target is None:
            raise ModAccessError(backend_id, path, "section was not found")
        return target

    def _require_loaded_ancestors(
        self,
        reference: ModReference,
        loaded: list[ModReference],
        *,
        error_path: tuple[str, ...] | None = None,
    ) -> None:
        if any(
            ModReference(reference.backend_id, reference.path[:depth]) not in loaded
            for depth in range(len(reference.path))
        ):
            raise ModAccessError(
                reference.backend_id,
                error_path if error_path is not None else reference.path,
                "parent section is not loaded",
            )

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
) -> ModCatalog:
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
    return ModCatalog(tuple(entries), resources)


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


def _resource_at(resource: ModPart, parts: tuple[str, ...]) -> ModPart | None:
    if not parts:
        return resource
    next_resource = _child_at(resource, parts[0])
    return _resource_at(next_resource, parts[1:]) if next_resource is not None else None


def _child_at(resource: ModPart, segment: str) -> ModPart | None:
    children = resource.details
    if children is None:
        return None
    return next(
        (child for child in children if _child_name_matches(child, segment)),
        None,
    )


def _child_name_matches(child: ModPart, segment: str) -> bool:
    return child.name.casefold() == segment.casefold()


def _project_mod_part(
    part: ModPart, reference: ModReference, loaded: list[ModReference]
) -> JsonObject:
    if reference not in loaded:
        return {
            "name": part.name,
            "status": "unloaded",
            "desc": part.desc,
            "info": "UNLOADED",
            "details": "UNLOADED",
        }
    return {
        "name": part.name,
        "status": "loaded",
        "desc": part.desc,
        "info": part.info if part.info is not None else "NONE",
        "details": (
            []
            if part.details is None
            else [
                _project_mod_part(
                    child,
                    ModReference(reference.backend_id, reference.path + (child.name,)),
                    loaded,
                )
                for child in part.details
            ]
        ),
    }


def _render_part(part: ModPart) -> str:
    lines = [f"{part.name}: {part.desc}"]
    if part.info is not None:
        lines.append(part.info)
    if part.details is not None:
        lines.extend(f"- {child.name}: {child.desc}" for child in part.details)
    return "\n".join(lines)
