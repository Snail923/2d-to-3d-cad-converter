"""Architectural symbol reference catalog.

Every ``*.json`` file in ``catalog/`` (or an extra directory, e.g. a project's own symbols) holds
``{"symbols": [...]}``. Adding a symbol needs no code change: the inspectors pick entries by
``category`` for their prompts and reference images, and the geometric candidate search reads
the optional ``deterministic`` ranges.

Descriptions come from ``web/validation_guideline.md`` (the guideline the browser room check
also uses) when the entry names a ``guideline_term``, so drawing conventions are written once.
Reference images are rendered from the built-in vector examples (``web/validation_examples.json``)
named by ``reference_example``, or loaded from ``reference_image`` (a PNG path next to the JSON)."""
from __future__ import annotations

import glob
import json
import os
import re

from PIL import Image, ImageDraw

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(os.path.dirname(HERE))
GUIDELINE = os.path.join(ROOT, "web", "validation_guideline.md")
EXAMPLES = os.path.join(ROOT, "web", "validation_examples.json")
REQUIRED = ("symbol_id", "category")


def _guideline_terms(path: str) -> dict[str, str]:
    """'- **Term** — text' bullets (continuation lines joined)."""
    if not os.path.exists(path):
        return {}
    out, cur = {}, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r"^- \*\*(.+?)\*\*\s*[—-]+\s*(.*)$", line.rstrip())
            if m:
                cur = m.group(1).strip()
                out[cur] = m.group(2).strip()
            elif cur and line.startswith("  ") and line.strip():
                out[cur] += " " + line.strip()
            else:
                cur = None
    return out


class SymbolCatalog:
    def __init__(self, dirs: list[str] | None = None, guideline: str | None = GUIDELINE, examples: str | None = EXAMPLES):
        self.symbols: dict[str, dict] = {}
        self.errors: list[str] = []
        self._terms = _guideline_terms(guideline) if guideline else {}
        self._examples_path = examples
        self._examples = None
        for d in [os.path.join(HERE, "catalog")] + list(dirs or []):
            for path in sorted(glob.glob(os.path.join(d, "*.json"))):
                self._load(path)

    def _load(self, path: str) -> None:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as e:
            self.errors.append(f"{path}: {e}")
            return
        for s in data.get("symbols", []):
            missing = [k for k in REQUIRED if k not in s]
            if missing:
                self.errors.append(f"{path}: symbol without {missing}")
                continue
            s = dict(s)
            s["_file"] = os.path.basename(path)
            s["_dir"] = os.path.dirname(path)
            term = s.get("guideline_term")
            if term and term in self._terms:
                s["description_source"] = "web/validation_guideline.md"
                s["description_full"] = self._terms[term]
            else:
                s["description_full"] = s.get("description", "")
            self.symbols[s["symbol_id"]] = s      # later files override earlier ones (project symbols)

    def by_category(self, *cats: str) -> list[dict]:
        return [s for s in self.symbols.values() if s["category"] in cats]

    def prompt_text(self, *cats: str, max_chars: int = 3500) -> str:
        """Compact catalog section for a prompt."""
        lines = []
        for s in self.by_category(*cats):
            tp = s.get("typical_proportions")
            alt = s.get("alternative_interpretations") or []
            lines.append(f"- {s['symbol_id']} ({s['category']}): {s['description_full']}"
                         + (f" Typical: {json.dumps(tp)}." if tp else "")
                         + (f" Can be confused with: {', '.join(alt)}." if alt else ""))
        text = "\n".join(lines)
        return text[:max_chars]

    def deterministic(self, symbol_id: str) -> dict:
        return dict(self.symbols.get(symbol_id, {}).get("deterministic") or {})

    # ------------------------------------------------------------------ reference images
    def _vector_examples(self) -> list[dict]:
        if self._examples is None:
            try:
                with open(self._examples_path, encoding="utf-8") as fh:
                    self._examples = json.load(fh)
            except (OSError, ValueError, TypeError):
                self._examples = []
        return self._examples

    def reference_image(self, symbol_id: str, size: int = 384) -> Image.Image | None:
        s = self.symbols.get(symbol_id)
        if s is None:
            return None
        if s.get("reference_image"):
            p = os.path.join(s["_dir"], s["reference_image"])
            return Image.open(p).convert("RGB") if os.path.exists(p) else None
        kind = s.get("reference_example")
        ex = next((e for e in self._vector_examples() if e.get("kind") == kind), None)
        if ex is None:
            return None
        x0, y0, x1, y1 = ex["bb"]
        k = size / max(x1 - x0, y1 - y0)
        img = Image.new("RGB", (size, size), "white")
        d = ImageDraw.Draw(img)
        P = lambda p: ((p[0] - x0) * k, (y1 - p[1]) * k)  # noqa: E731  (y up -> image y down)
        for pts in ex["lines"]:
            if len(pts) >= 2:
                d.line([P(p) for p in pts], fill=(0, 0, 0), width=2)
        a, b, c, e = ex["hl"]
        d.rectangle([P((a, e)), P((c, b))], outline=(224, 0, 0), width=2)
        return img

    def reference_images(self, *cats: str, limit: int = 3) -> list[tuple[str, Image.Image]]:
        out = []
        for s in self.by_category(*cats):
            im = self.reference_image(s["symbol_id"])
            if im is not None:
                out.append((s["symbol_id"], im))
            if len(out) >= limit:
                break
        return out
