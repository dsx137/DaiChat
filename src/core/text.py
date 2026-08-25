from __future__ import annotations

import re
from collections.abc import Mapping


_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def replace_placeholder(text: str, values: Mapping[str, str]) -> str:
    return _PLACEHOLDER.sub(
        lambda match: values.get(match.group(1), match.group(0)),
        text,
    )
