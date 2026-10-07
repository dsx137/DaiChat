from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from src.core.turns import JsonValue


DATA_DIRECTORY: Final = Path("data")
DATA_PATH: Final = DATA_DIRECTORY / "data.json"
MODS_PATH: Final = DATA_DIRECTORY / "mods"
BACKEND_MODS_PATH: Final = MODS_PATH / "backend"
FRONTEND_MODS_PATH: Final = MODS_PATH / "frontend"
_WRITE_LOCK: Final = threading.Lock()


def normalize_thinking(value: JsonValue) -> str | bool:
    match value:
        case None:
            return False
        case str():
            cleaned = value.strip().lower()
            match cleaned:
                case "none" | "false" | "":
                    return False
                case "true":
                    return True
                case _:
                    return cleaned
        case bool():
            return value
        case _:
            raise ValueError(f"Invalid thinking value: {value!r}")


def format_thinking(value: str | bool | None) -> str:
    if value is False or value is None:
        return "None"
    if value is True:
        return "True"
    return str(value)


@dataclass(frozen=True, slots=True)
class ConfigError(Exception):
    path: Path
    reason: str

    def __str__(self) -> str:
        return f"Unable to read configuration {self.path}: {self.reason}"


class PlatformConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    channel: str = "openai"
    api_key: str = ""
    base_url: str = ""
    models: list[str] = Field(default_factory=list)


class StageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: str = ""
    model: str | None = None
    thinking: str | bool = False
    streaming: bool = True
    preset: str = ""
    mods: list[str] = Field(default_factory=list)

    @field_validator("thinking", mode="before")
    @classmethod
    def _validate_thinking(cls, value: JsonValue) -> str | bool:
        return normalize_thinking(value)


class SessionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frontend: StageSettings = Field(default_factory=StageSettings)
    backend: StageSettings = Field(default_factory=StageSettings)
    backend_agents_enabled: bool = True
    nickname: str = "Assistant"


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    platforms: dict[str, PlatformConfig] = Field(default_factory=dict)
    session: SessionSettings = Field(default_factory=SessionSettings)


class PlatformSettings(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    action: Literal["edit", "add", "delete"] = Field(
        default="edit", alias="admin_action"
    )
    platform: str | None = Field(default=None, alias="admin_platform")
    name: str = Field(default="", alias="admin_name")
    channel: Literal["openai", "gemini", "claude"] = Field(
        default="openai", alias="admin_channel"
    )
    models: list[str] = Field(default_factory=list, alias="admin_models")
    base_url: str = Field(default="", alias="admin_base_url")
    api_key: str = Field(default="", alias="admin_api_key")
    confirm_delete: bool = Field(default=False, alias="admin_confirm_delete")


def load_config(path: Path = DATA_PATH) -> AppConfig:
    if not path.exists():
        return AppConfig()
    try:
        return AppConfig.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ConfigError(path, str(error)) from error


def save_config(config: AppConfig, path: Path = DATA_PATH) -> None:
    payload = config.model_dump_json(ensure_ascii=False, indent=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def save_session_settings(
    config: AppConfig, settings: SessionSettings, path: Path = DATA_PATH
) -> None:
    config.session = settings
    save_config(config, path)


def apply_platform_settings(config: AppConfig, settings: PlatformSettings) -> None:
    match settings.action:
        case "edit":
            if settings.platform not in config.platforms:
                return
            platform = config.platforms[settings.platform]
            platform.channel = settings.channel
            platform.models = list(
                dict.fromkeys(model.strip() for model in settings.models if model.strip())
            )
            platform.base_url = settings.base_url.strip()
            if settings.api_key.strip():
                platform.api_key = settings.api_key.strip()
        case "add":
            name = settings.name.strip()
            if not name or name in config.platforms:
                return
            config.platforms[name] = PlatformConfig(
                channel=settings.channel,
                api_key=settings.api_key.strip(),
                base_url=settings.base_url.strip(),
                models=list(
                    dict.fromkeys(
                        model.strip() for model in settings.models if model.strip()
                    )
                ),
            )
        case "delete":
            if not settings.confirm_delete or settings.platform not in config.platforms:
                return
            del config.platforms[settings.platform]
            if config.session.frontend.platform == settings.platform:
                config.session.frontend = config.session.frontend.model_copy(
                    update={"platform": "", "model": None}
                )
            if config.session.backend.platform == settings.platform:
                config.session.backend = config.session.backend.model_copy(
                    update={"platform": "", "model": None}
                )
