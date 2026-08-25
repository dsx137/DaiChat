from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from chainlit.input_widget import MultiSelect, Select, Switch, Tab, TextInput

from src.infrastructure.config import (
    BACKEND_MODS_PATH,
    FRONTEND_MODS_PATH,
    AppConfig,
    SessionSettings,
    StageSettings,
)
from src.infrastructure.mods import discover_frontend_mods
from src.ui.platforms import platform_tab


_UNCONFIGURED = "__unconfigured__"


class PresetTextInput(TextInput):
    def to_dict(self):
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
    config: AppConfig, values: Mapping[str, object] | None = None
) -> SessionSettings:
    source = {**_session_defaults(config), **(values or {})}
    frontend = StageSettings(
        platform=str(source["frontend_platform"] or ""),
        model=source["frontend_model"] or None,
        thinking=bool(source["frontend_thinking"]),
        preset=str(source["frontend_preset"] or ""),
        mods=list(source["frontend_mods"] or []),
    )
    backend = StageSettings(
        platform=str(source["backend_platform"] or ""),
        model=source["backend_model"] or None,
        thinking=bool(source["backend_thinking"]),
        preset=str(source["backend_preset"] or ""),
        mods=list(source["backend_mods"] or []),
    )
    return SessionSettings(
        frontend=_resolved_stage(config, frontend),
        backend=_resolved_stage(config, backend),
        backend_agents_enabled=bool(source["backend_agents_enabled"]),
        nickname=str(source["nickname"] or "Assistant"),
        streaming=bool(source["streaming"]),
    )


def settings_tabs(
    config: AppConfig,
    values: Mapping[str, object] | None = None,
    *,
    reset_platform: bool = False,
) -> list[Tab]:
    settings = session_settings(config, values)
    frontend_models = model_choices(config, settings.frontend.platform)
    backend_models = model_choices(config, settings.backend.platform)
    frontend_mods = sorted(discover_frontend_mods(FRONTEND_MODS_PATH, {}))
    backend_mods = _file_names(BACKEND_MODS_PATH)
    frontend_inputs = [
        TextInput(id="nickname", label="昵称", initial=settings.nickname),
        Switch(id="streaming", label="流式输出", initial=settings.streaming),
        Select(
            id="frontend_platform",
            label="前端平台",
            values=_select_values(platform_choices(config)),
            initial_value=settings.frontend.platform or _UNCONFIGURED,
        ),
        Select(
            id="frontend_model",
            label="前端模型",
            values=_select_values(frontend_models),
            initial_value=settings.frontend.model or _UNCONFIGURED,
        ),
        Switch(
            id="frontend_thinking",
            label="前端思考模式",
            initial=settings.frontend.thinking,
        ),
        PresetTextInput(
            id="frontend_preset",
            label="前端预设文本",
            multiline=True,
            initial=settings.frontend.preset,
        ),
    ]
    backend_inputs = [
        Select(
            id="backend_platform",
            label="后端平台",
            values=_select_values(platform_choices(config)),
            initial_value=settings.backend.platform or _UNCONFIGURED,
        ),
        Select(
            id="backend_model",
            label="后端模型",
            values=_select_values(backend_models),
            initial_value=settings.backend.model or _UNCONFIGURED,
        ),
        Switch(
            id="backend_thinking",
            label="后端思考模式",
            initial=settings.backend.thinking,
        ),
        PresetTextInput(
            id="backend_preset",
            label="后端预设文本",
            multiline=True,
            initial=settings.backend.preset,
        ),
    ]
    if frontend_mods:
        frontend_inputs.append(
            MultiSelect(
                id="frontend_mods",
                label="前端 Mods",
                values=frontend_mods,
                initial=[name for name in settings.frontend.mods if name in frontend_mods],
            )
        )
    if backend_mods:
        backend_inputs.append(
            MultiSelect(
                id="backend_mods",
                label="后端 Mods",
                values=backend_mods,
                initial=[name for name in settings.backend.mods if name in backend_mods],
            )
        )
    return [
        Tab(id="frontend", label="前台配置", inputs=frontend_inputs),
        Tab(id="backend", label="后台配置", inputs=backend_inputs),
        Tab(
            id="backend_agents",
            label="是否开启后台agent",
            inputs=[
                Switch(
                    id="backend_agents_enabled",
                    label="启用后端 Agent",
                    initial=settings.backend_agents_enabled,
                )
            ],
        ),
        platform_tab(config, values, reset=reset_platform),
    ]


def _session_defaults(config: AppConfig) -> dict[str, object]:
    settings = config.session
    return {
        "nickname": settings.nickname,
        "streaming": settings.streaming,
        "frontend_platform": settings.frontend.platform,
        "frontend_model": settings.frontend.model,
        "frontend_thinking": settings.frontend.thinking,
        "frontend_preset": settings.frontend.preset,
        "frontend_mods": settings.frontend.mods,
        "backend_agents_enabled": settings.backend_agents_enabled,
        "backend_platform": settings.backend.platform,
        "backend_model": settings.backend.model,
        "backend_thinking": settings.backend.thinking,
        "backend_preset": settings.backend.preset,
        "backend_mods": settings.backend.mods,
    }


def _resolved_stage(config: AppConfig, settings: StageSettings) -> StageSettings:
    selected = resolve_model(config, settings.platform, settings.model) or first_model(config)
    if selected is None:
        return settings.model_copy(update={"platform": "", "model": None})
    platform, model = selected
    return settings.model_copy(update={"platform": platform, "model": model})


def _file_names(directory: Path) -> list[str]:
    if not directory.exists():
        return []
    return [path.name for path in sorted(directory.iterdir()) if path.is_file()]
