"""Versioned prompt files: load, inspect and render safely."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_PLACEHOLDER_RE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
_VERSION_RE = re.compile(r"_v(\d+)")


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    text: str
    path: str

    def placeholders(self) -> list[str]:
        """Return lowercase placeholder names used in the template (ignores JSON braces)."""
        return sorted(set(_PLACEHOLDER_RE.findall(self.text)))

    def render(self, **kwargs) -> str:
        """Replace {placeholder} tokens. Missing placeholders raise KeyError."""
        out = self.text
        for key, value in kwargs.items():
            out = out.replace("{" + key + "}", str(value))
        missing = [p for p in _PLACEHOLDER_RE.findall(out)]
        if missing:
            raise KeyError(f"Missing prompt values: {sorted(set(missing))}")
        return out


def load_prompt(path: str | Path, name: str | None = None) -> PromptTemplate:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Prompt file not found: {p}")
    text = p.read_text(encoding="utf-8")
    m = _VERSION_RE.search(p.stem)
    version = f"v{m.group(1)}" if m else "v0"
    return PromptTemplate(name=name or p.stem, version=version, text=text, path=str(p))
