"""Layer 3 configuration: defaults (YAML) <- local file <- environment <- explicit overrides."""
from __future__ import annotations

import copy
import json
import os
from typing import Any

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "layer3_config.yaml")
LOCAL_NAMES = ("layer3.local.yaml", "layer3.local.yml", "layer3.local.json")
ENV = {
    "LAYER3_PROVIDER": ("model", "provider", str),
    "LAYER3_BASE_URL": ("model", "base_url", str),
    "LAYER3_MODEL": ("model", "model", str),
    "LAYER3_API_KEY": ("model", "api_key", str),
    "LAYER3_TIMEOUT_S": ("model", "timeout_s", float),
    "LAYER3_MODE": ("mode", None, str),
}


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        if path.endswith(".json"):
            return json.load(fh)
        import yaml  # PyYAML (optional extra "layer3")
        return yaml.safe_load(fh) or {}


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Layer3Config:
    """Dict-like configuration. ``cfg["model"]["base_url"]`` or ``cfg.get("model.base_url")``."""

    def __init__(self, overrides: dict | None = None, local_path: str | None = None, use_env: bool = True):
        data = _load(DEFAULT_PATH)
        self.sources = [DEFAULT_PATH]
        path = local_path or os.environ.get("LAYER3_CONFIG")
        if not path:
            path = next((p for p in LOCAL_NAMES if os.path.exists(p)), None)
        if path and os.path.exists(path):
            data = deep_merge(data, _load(path))
            self.sources.append(path)
        if use_env:
            for var, (sec, key, typ) in ENV.items():
                val = os.environ.get(var)
                if val in (None, ""):
                    continue
                if key is None:
                    data[sec] = typ(val)
                else:
                    data.setdefault(sec, {})[key] = typ(val)
                self.sources.append(f"env:{var}")
        self.data = deep_merge(data, overrides or {})
        if self.data.get("mode") not in ("suggest", "auto", "manual"):
            raise ValueError(f"mode must be suggest | auto | manual, got {self.data.get('mode')!r}")

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def redacted(self) -> dict:
        """Configuration safe to write into reports (API key removed)."""
        d = copy.deepcopy(self.data)
        if d.get("model", {}).get("api_key"):
            d["model"]["api_key"] = "***"
        return d
