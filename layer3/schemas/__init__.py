"""JSON schemas (model outputs and internal records)."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(__file__)


def load(name: str) -> dict:
    with open(os.path.join(HERE, f"{name}.schema.json"), encoding="utf-8") as fh:
        return json.load(fh)
