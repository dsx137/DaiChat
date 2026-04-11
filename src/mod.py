import json
import os
from typing import Dict, List, Optional
import logging
from src.misc.util import replace_placeholder


class Mod:
    def __init__(
        self, name: str, content: str, version: str = "", description: str = ""
    ):
        self.name = name
        self.content = content
        self.version = version
        self.description = description


def load_mods(mods_dir: str = "mods") -> Dict[str, Mod]:
    """Load all mod JSON files from the mods directory."""
    mods = {}
    if not os.path.exists(mods_dir):
        return mods

    for filename in os.listdir(mods_dir):
        if filename.endswith(".json"):
            filepath = os.path.join(mods_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    entry: Dict

                    if data.get("name"):
                        entry = data
                    elif data.get("entries"):
                        entries: Dict[str, Dict] = data.get("entries", {})
                        entry = entries.get("0")

                    mod = Mod(
                        name=entry.get("name", filename),
                        content=entry.get("content", ""),
                        version=entry.get("version", ""),
                        description=entry.get("description", ""),
                    )
                    mods[mod.name] = mod
            except (json.JSONDecodeError, IOError) as e:
                print(f"Warning: Failed to load mod {filename}: {e}")
        elif filename.endswith(".txt"):
            filepath = os.path.join(mods_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    mods[filename] = Mod(
                        name=filename,
                        content=content,
                        version="",
                        description="",
                    )
            except (json.JSONDecodeError, IOError) as e:
                print(f"Warning: Failed to load mod {filename}: {e}")
    return mods


def get_mod_names(mods_dir: str = "mods") -> List[str]:
    """Get list of available mod names."""
    mods = load_mods(mods_dir)
    return list(mods.keys())


def get_mod_content(name: str, mods_dir: str = "mods") -> Optional[str]:
    """Get content of a specific mod by name."""
    mods = load_mods(mods_dir)
    if name in mods:
        return mods[name].content
    return None


def apply_mods(
    preset_text: str, selected_mods: List[str], mods_dir: str = "mods"
) -> str:
    """Inject selected mods into preset text via format placeholder {mod}."""
    if not selected_mods:
        return replace_placeholder(preset_text, {"mod": ""})

    mods = load_mods(mods_dir)
    mod_parts = []

    for mod_name in selected_mods:
        if mod_name in mods:
            mod_parts.append(f"{mod_name}:{{{mods[mod_name].content}}}")
    combined = f"mods:[{','.join(mod_parts)}]"
    return replace_placeholder(preset_text, {"mod": combined})
