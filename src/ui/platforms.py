from __future__ import annotations

from collections.abc import Mapping

from chainlit.input_widget import Checkbox, InputWidget, Select, Tab, Tags, TextInput

from src.core.turns import JsonObject, JsonValue
from src.infrastructure.config import AppConfig, PlatformSettings


def platform_tab(
    config: AppConfig,
    values: Mapping[str, JsonValue] | None = None,
    *,
    reset: bool = False,
) -> Tab:
    return Tab(
        id="platform",
        label="平台管理",
        inputs=_platform_inputs(config, platform_settings(config, values, reset=reset)),
    )


def platform_settings(
    config: AppConfig,
    values: Mapping[str, JsonValue] | None = None,
    *,
    reset: bool = False,
) -> PlatformSettings:
    if values is None:
        action = "add" if not config.platforms else "edit"
        return PlatformSettings.model_validate(_platform_defaults(config, action))
    normalized_values = dict(values)
    for key in ("admin_name", "admin_base_url", "admin_api_key"):
        if normalized_values.get(key) is None:
            normalized_values[key] = ""
    settings = PlatformSettings.model_validate(normalized_values)
    if reset or (settings.action != "add" and settings.platform not in config.platforms):
        return PlatformSettings.model_validate(
            _platform_defaults(config, settings.action, settings.platform)
        )
    return settings


def _platform_inputs(config: AppConfig, settings: PlatformSettings) -> list[InputWidget]:
    inputs: list[InputWidget] = [
        Select(
            id="admin_action",
            label="操作",
            items={"编辑平台": "edit", "添加平台": "add", "删除平台": "delete"},
            initial_value=settings.action,
        )
    ]
    if settings.action == "add":
        inputs.extend(
            [
                TextInput(id="admin_name", label="新平台名称", initial=settings.name),
                Select(
                    id="admin_channel",
                    label="通道",
                    values=["openai", "gemini", "claude"],
                    initial_value=settings.channel,
                ),
                Tags(id="admin_models", label="模型", initial=settings.models),
                TextInput(id="admin_base_url", label="Base URL", initial=settings.base_url),
                TextInput(
                    id="admin_api_key",
                    label="API Key",
                    placeholder="留空则不设置",
                ),
            ]
        )
        return inputs
    inputs.append(
        Select(
            id="admin_platform",
            label="平台",
            values=list(config.platforms),
            initial_value=settings.platform or "",
        )
    )
    if settings.action == "delete":
        inputs.append(
            Checkbox(
                id="admin_confirm_delete",
                label="确认删除该平台",
                initial=settings.confirm_delete,
            )
        )
        return inputs
    inputs.extend(
        [
            Select(
                id="admin_channel",
                label="通道",
                values=["openai", "gemini", "claude"],
                initial_value=settings.channel,
            ),
            Tags(id="admin_models", label="模型", initial=settings.models),
            TextInput(id="admin_base_url", label="Base URL", initial=settings.base_url),
            TextInput(
                id="admin_api_key",
                label="API Key",
                placeholder="留空则保持原样",
            ),
        ]
    )
    return inputs


def _platform_defaults(
    config: AppConfig, action: str = "edit", name: str | None = None
) -> JsonObject:
    if action == "add":
        return {
            "admin_action": "add",
            "admin_platform": None,
            "admin_name": "",
            "admin_channel": "openai",
            "admin_models": [],
            "admin_base_url": "",
            "admin_api_key": "",
            "admin_confirm_delete": False,
        }
    selected = name if name in config.platforms else next(iter(config.platforms), None)
    platform = config.platforms.get(selected) if selected else None
    return {
        "admin_action": action,
        "admin_platform": selected,
        "admin_name": "",
        "admin_channel": platform.channel if platform else "openai",
        "admin_models": platform.models if platform else [],
        "admin_base_url": platform.base_url if platform else "",
        "admin_api_key": "",
        "admin_confirm_delete": False,
    }
