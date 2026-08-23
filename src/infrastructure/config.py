from __future__ import annotations

from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field


DATA_DIRECTORY: Final = Path("data")
DATA_PATH: Final = DATA_DIRECTORY / "data.json"
MODS_PATH: Final = DATA_DIRECTORY / "mods"
BACKEND_MODS_PATH: Final = MODS_PATH / "backend"
FRONTEND_MODS_PATH: Final = MODS_PATH / "frontend"


class PlatformConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)

    channel: str = "openai"
    api_key: str = ""
    base_url: str = ""
    models: list[str] = Field(default_factory=list)


class StageSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    platform: str = ""
    model: str | None = None
    thinking: bool = False
    preset: str = ""
    mods: list[str] = Field(default_factory=list)


class SessionSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    frontend: StageSettings = Field(default_factory=StageSettings)
    backend: StageSettings = Field(default_factory=StageSettings)
    backend_agents_enabled: bool = True


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    platforms: dict[str, PlatformConfig] = Field(default_factory=dict)
