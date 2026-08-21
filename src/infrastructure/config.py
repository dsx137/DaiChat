from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


DATA_DIRECTORY: Final = Path("data")
DATA_PATH: Final = DATA_DIRECTORY / "data.json"
MODS_PATH: Final = DATA_DIRECTORY / "mods"
DEFAULT_NICKNAME: Final = "Canti"
_WRITE_LOCK: Final = threading.Lock()


class ConfigError(Exception):
    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"无法读取配置 {path}: {reason}")


class PlatformConfig(BaseModel):
    model_config = ConfigDict(extra="allow", hide_input_in_errors=True, validate_assignment=True)

    channel: str = "openai"
    api_key: str = Field(default="", repr=False)
    base_url: str = ""
    models: list[str] = Field(default_factory=list)


class ModelConfig(BaseModel):
    platform: str | None = None
    model: str | None = None
    streaming: bool = True
    thinking: bool = False
    dice: bool = False


class PresetConfig(BaseModel):
    mods: list[str] = Field(default_factory=list)
    text: str = ""
    nickname: str = ""


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True, validate_assignment=True)

    platforms: dict[str, PlatformConfig] = Field(default_factory=dict)
    model: ModelConfig = Field(default_factory=ModelConfig)
    preset: PresetConfig = Field(default_factory=PresetConfig)

    @model_validator(mode="before")
    @classmethod
    def migrate_flat_config(cls, value: object) -> object:
        if not isinstance(value, dict) or "model" in value or "preset" in value:
            return value
        return {
            "platforms": value.get("platforms", {}),
            "model": {
                "platform": value.get("selected_platform"),
                "model": value.get("selected_model"),
                "streaming": value.get("streaming_enabled", True),
                "thinking": value.get("thinking_enabled", False),
                "dice": value.get("dice_enabled", False),
            },
            "preset": {
                "mods": value.get("selected_mods", []),
                "text": value.get("preset_text", ""),
            },
        }


class SessionSettings(BaseModel):
    platform: str | None = None
    model: str | None = None
    nickname: str = ""
    mods: list[str] = Field(default_factory=list)
    streaming: bool = True
    thinking: bool = False
    dice: bool = False
    preset: str | None = None


class PlatformSettings(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    action: Literal["edit", "add", "delete"] = Field(default="edit", alias="admin_action")
    platform: str | None = Field(default=None, alias="admin_platform")
    name: str = Field(default="", alias="admin_name")
    channel: Literal["openai", "gemini", "claude"] = Field(default="openai", alias="admin_channel")
    models: list[str] = Field(default_factory=list, alias="admin_models")
    base_url: str = Field(default="", alias="admin_base_url")
    api_key: str = Field(default="", alias="admin_api_key")
    confirm_delete: bool = Field(default=False, alias="admin_confirm_delete")

    @field_validator("api_key", mode="before")
    @classmethod
    def normalize_empty_api_key(cls, value: object) -> object:
        return "" if value is None else value


@dataclass(frozen=True, slots=True)
class Mod:
    name: str
    content: str


def load_config(path: Path = DATA_PATH) -> AppConfig:
    if not path.exists():
        return AppConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return AppConfig.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as error:
        raise ConfigError(path, str(error)) from error


def save_config(config: AppConfig, path: Path = DATA_PATH) -> None:
    # Write to a temp file in the same directory, fsync, then os.replace for atomicity.
    # This prevents data loss if the process is killed mid-write.
    payload = json.dumps(config.model_dump(mode="json"), ensure_ascii=False, indent=4)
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
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def save_session_settings(config: AppConfig, settings: SessionSettings) -> None:
    config.model.platform = settings.platform
    config.model.model = settings.model
    config.model.streaming = settings.streaming
    config.model.thinking = settings.thinking
    config.model.dice = settings.dice
    config.preset.nickname = settings.nickname
    config.preset.mods = settings.mods
    config.preset.text = settings.preset or ""
    save_config(config)


def apply_platform_settings(config: AppConfig, settings: PlatformSettings) -> None:
    match settings.action:
        case "edit":
            if settings.platform not in config.platforms:
                return
            platform = config.platforms[settings.platform]
            platform.channel = settings.channel
            platform.models = list(dict.fromkeys(model.strip() for model in settings.models if model.strip()))
            platform.base_url = settings.base_url.strip()
            if settings.api_key.strip():
                platform.api_key = settings.api_key.strip()
        case "add":
            name = settings.name.strip()
            if not name or name in config.platforms:
                return
            config.platforms[name] = PlatformConfig(
                channel=settings.channel,
                models=list(dict.fromkeys(model.strip() for model in settings.models if model.strip())),
                base_url=settings.base_url.strip(),
                api_key=settings.api_key.strip(),
            )
        case "delete":
            if not settings.confirm_delete or settings.platform not in config.platforms:
                return
            del config.platforms[settings.platform]
            if config.model.platform == settings.platform:
                config.model.platform = None
                config.model.model = None


def load_mods(directory: Path = MODS_PATH) -> dict[str, Mod]:
    if not directory.exists():
        return {}
    mods: dict[str, Mod] = {}
    for path in directory.iterdir():
        try:
            match path.suffix.lower():
                case ".json":
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    entry = raw if raw.get("name") else raw.get("entries", {}).get("0", {})
                    mod = Mod(
                        name=str(entry.get("name", path.name)),
                        content=str(entry.get("content", "")),
                    )
                case ".txt":
                    mod = Mod(name=path.name, content=path.read_text(encoding="utf-8"))
                case _:
                    continue
            mods[mod.name] = mod
        except (AttributeError, OSError, json.JSONDecodeError) as error:
            print(f"Warning: Failed to load mod {path.name}: {error}")
    return mods


def apply_mods(preset: str, names: list[str], directory: Path = MODS_PATH) -> str:
    mods = load_mods(directory)
    parts = [f"{name}:{{{mods[name].content}}}" for name in names if name in mods]
    return preset.replace("{mod}", f"mods:[{','.join(parts)}]" if parts else "")
