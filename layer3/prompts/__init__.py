"""Versioned prompt templates. Each file starts with ``# version: x.y.z``; ``{name}`` placeholders are
filled by the inspectors (missing names stay visible as ``{name}`` instead of failing)."""
from __future__ import annotations

import os
import re

HERE = os.path.dirname(__file__)


class _Safe(dict):
    def __missing__(self, key):
        return "{" + key + "}"


class Prompt:
    def __init__(self, name: str, text: str, version: str):
        self.name, self.text, self.version = name, text, version

    def render(self, **values) -> str:
        return self.text.format_map(_Safe(**{k: v for k, v in values.items()}))


def load(name: str, directory: str | None = None) -> Prompt:
    path = os.path.join(directory or HERE, f"{name}.txt")
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    m = re.match(r"#\s*version:\s*([\w.\-]+)\s*\n", raw)
    version = m.group(1) if m else "0"
    body = raw[m.end():] if m else raw
    return Prompt(name, body.strip() + "\n", version)


def versions(directory: str | None = None) -> dict[str, str]:
    d = directory or HERE
    return {f[:-4]: load(f[:-4], d).version for f in sorted(os.listdir(d)) if f.endswith(".txt")}
