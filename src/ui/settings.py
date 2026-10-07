from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from chainlit.input_widget import MultiSelect, Select, Switch, Tab, TextInput

from src.core.turns import JsonObject, JsonValue
from src.infrastructure.config import (
    BACKEND_MODS_PATH,
    FRONTEND_MODS_PATH,
    AppConfig,
    SessionSettings,
    StageSettings,
    format_thinking,
    normalize_thinking,
)
from src.infrastructure.mods import discover_frontend_mods
from src.ui.platforms import platform_tab


_UNCONFIGURED = "__unconfigured__"


class PresetTextInput(TextInput):
    def to_dict(self) -> dict[str, JsonValue]:
        data = super().to_dict()
        data["rows"] = 10
        data["style"] = {"fieldSizing": "content"}
        return data


def platform_choices(config: AppConfig) -> list[str]:
    return list(config.platforms)


def model_choices(config: AppConfig, platform: str | None) -> list[str]:
    selected = config.platforms.get(platform) if platform else None
    return list(selected.models) if selected else []


def _select_values(values: list[str]) -> list[str]:
    return values or [_UNCONFIGURED]


def resolve_model(
    config: AppConfig, platform: str | None, model: str | None
) -> tuple[str, str] | None:
    if platform not in config.platforms:
        return None
    if model not in config.platforms[platform].models:
        return None
    return platform, model


def first_model(config: AppConfig) -> tuple[str, str] | None:
    for name, platform in config.platforms.items():
        if platform.models:
            return name, platform.models[0]
    return None


def session_settings(
    config: AppConfig, values: Mapping[str, JsonValue] | None = None
) -> SessionSettings:
    source = {**_session_defaults(config), **(values or {})}
    frontend = StageSettings(
        platform=str(source["frontend_platform"] or ""),
        model=source["frontend_model"] or None,
        thinking=normalize_thinking(source["frontend_thinking"]),
        streaming=bool(source["frontend_streaming"]),
        preset=str(source["frontend_preset"] or ""),
        mods=list(source["frontend_mods"] or []),
    )
    backend = StageSettings(
        platform=str(source["backend_platform"] or ""),
        model=source["backend_model"] or None,
        thinking=normalize_thinking(source["backend_thinking"]),
        streaming=bool(source["backend_streaming"]),
        preset=str(source["backend_preset"] or ""),
        mods=list(source["backend_mods"] or []),
    )
    return SessionSettings(
        frontend=_resolved_stage(config, frontend),
        backend=_resolved_stage(config, backend),
        backend_agents_enabled=bool(source["backend_agents_enabled"]),
        nickname=str(source["nickname"] or "Assistant"),
    )


def settings_tabs(
    config: AppConfig,
    values: Mapping[str, JsonValue] | None = None,
    *,
    reset_platform: bool = False,
) -> list[Tab]:
    settings = session_settings(config, values)
    frontend_models = model_choices(config, settings.frontend.platform)
    backend_models = model_choices(config, settings.backend.platform)
    frontend_mods = sorted(discover_frontend_mods(FRONTEND_MODS_PATH, {}))
    backend_mods = _file_names(BACKEND_MODS_PATH)
    frontend_inputs = _stage_inputs(
        "frontend", "前端", settings.frontend, config, frontend_models, frontend_mods
    )
    backend_inputs = _stage_inputs(
        "backend", "后端", settings.backend, config, backend_models, backend_mods
    )
    return [
        Tab(id="frontend", label="前台配置", inputs=frontend_inputs),
        Tab(id="backend", label="后台配置", inputs=backend_inputs),
        platform_tab(config, values, reset=reset_platform),
        Tab(
            id="backend_agents",
            label="其他配置",
            inputs=[
                TextInput(id="nickname", label="昵称", initial=settings.nickname),
                Switch(
                    id="backend_agents_enabled",
                    label="启用后端 Agent",
                    initial=settings.backend_agents_enabled,
                )
            ],
        ),
    ]


def _stage_inputs(
    prefix: Literal["frontend", "backend"],
    label: str,
    settings: StageSettings,
    config: AppConfig,
    models: list[str],
    mods: list[str],
) -> list[Select | Switch | PresetTextInput | TextInput | MultiSelect]:
    inputs: list[Select | Switch | PresetTextInput | TextInput | MultiSelect] = [
        Select(
            id=f"{prefix}_platform",
            label=f"{label}平台",
            values=_select_values(platform_choices(config)),
            initial_value=settings.platform or _UNCONFIGURED,
        ),
        Select(
            id=f"{prefix}_model",
            label=f"{label}模型",
            values=_select_values(models),
            initial_value=settings.model or _UNCONFIGURED,
        ),
        TextInput(
            id=f"{prefix}_thinking",
            label=f"{label}思考模式",
            initial=format_thinking(settings.thinking),
        ),
        Switch(
            id=f"{prefix}_streaming",
            label=f"{label}流式输出",
            initial=settings.streaming,
        ),
        PresetTextInput(
            id=f"{prefix}_preset",
            label=f"{label}预设文本",
            multiline=True,
            initial=settings.preset,
        ),
    ]
    if mods:
        inputs.append(
            MultiSelect(
                id=f"{prefix}_mods",
                label=f"{label} Mods",
                values=mods,
                initial=[name for name in settings.mods if name in mods],
            )
        )
    return inputs


def _session_defaults(config: AppConfig) -> JsonObject:
    settings = config.session
    return {
        "nickname": settings.nickname,
        "frontend_platform": settings.frontend.platform,
        "frontend_model": settings.frontend.model,
        "frontend_thinking": format_thinking(settings.frontend.thinking),
        "frontend_streaming": settings.frontend.streaming,
        "frontend_preset": settings.frontend.preset,
        "frontend_mods": settings.frontend.mods,
        "backend_agents_enabled": settings.backend_agents_enabled,
        "backend_platform": settings.backend.platform,
        "backend_model": settings.backend.model,
        "backend_thinking": format_thinking(settings.backend.thinking),
        "backend_streaming": settings.backend.streaming,
        "backend_preset": settings.backend.preset,
        "backend_mods": settings.backend.mods,
    }


def _resolved_stage(config: AppConfig, settings: StageSettings) -> StageSettings:
    if settings.platform in config.platforms and not model_choices(
        config, settings.platform
    ):
        return settings.model_copy(update={"model": None})
    selected = resolve_model(config, settings.platform, settings.model)
    if selected is None and settings.platform in config.platforms:
        models = model_choices(config, settings.platform)
        if models:
            selected = settings.platform, models[0]
    selected = selected or first_model(config)
    if selected is None:
        return settings.model_copy(update={"platform": "", "model": None})
    platform, model = selected
    return settings.model_copy(update={"platform": platform, "model": model})


def _file_names(directory: Path) -> list[str]:
    if not directory.exists():
        return []
    return [path.name for path in sorted(directory.iterdir()) if path.is_file()]
