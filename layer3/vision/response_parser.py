"""Turn a model's text answer into validated JSON.

Local models often wrap JSON in prose or code fences, use trailing commas, smart quotes or
Python literals. ``extract_json`` repairs only these *syntactic* problems; it never invents
content. ``validate`` checks the result against a JSON schema (``jsonschema`` if installed,
otherwise a small built-in subset validator that covers the schemas used here)."""
from __future__ import annotations

import json
import re
from typing import Any


class ResponseParseError(ValueError):
    pass


_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def _balanced_objects(text: str):
    """Yield every top-level balanced {...} substring (string-aware)."""
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start:i + 1]
                start = None


def _repair(s: str) -> str:
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)                       # trailing commas
    s = re.sub(r"(?<![\w\"])True(?![\w\"])", "true", s)
    s = re.sub(r"(?<![\w\"])False(?![\w\"])", "false", s)
    s = re.sub(r"(?<![\w\"])None(?![\w\"])", "null", s)
    s = re.sub(r"//[^\n\"]*\n", "\n", s)                        # line comments outside strings (best effort)
    return s


def extract_json(text: str) -> dict:
    if text is None:
        raise ResponseParseError("empty response")
    text = text.strip()
    # some reasoning models emit <think>...</think> before the answer
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    candidates = []
    if text.startswith("{"):
        candidates.append(text)
    candidates += [m.group(1).strip() for m in _FENCE.finditer(text)]
    candidates += sorted(_balanced_objects(text), key=len, reverse=True)
    errors = []
    for c in candidates:
        for variant in (c, _repair(c)):
            try:
                val = json.loads(variant)
            except json.JSONDecodeError as e:
                errors.append(str(e))
                continue
            if isinstance(val, dict):
                return val
    raise ResponseParseError("no JSON object found in the response" + (f" ({errors[0]})" if errors else ""))


# ---------------------------------------------------------------------- validation
def _mini_validate(inst: Any, schema: dict, path: str, errs: list[str], root: dict) -> None:
    if "$ref" in schema:
        ref = schema["$ref"]
        node: Any = root
        for part in ref.lstrip("#/").split("/"):
            node = node[part]
        schema = node
    if "anyOf" in schema or "oneOf" in schema:
        opts = schema.get("anyOf") or schema.get("oneOf")
        for o in opts:
            e2: list[str] = []
            _mini_validate(inst, o, path, e2, root)
            if not e2:
                break
        else:
            errs.append(f"{path}: does not match any allowed form")
        return
    t = schema.get("type")
    types = t if isinstance(t, list) else ([t] if t else [])
    pyt = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if types:
        ok = False
        for tt in types:
            if tt in ("number", "integer"):
                ok |= isinstance(inst, (int, float)) and not isinstance(inst, bool) and (tt == "number" or float(inst).is_integer())
            else:
                ok |= isinstance(inst, pyt[tt])
        if not ok:
            errs.append(f"{path}: expected {t}, got {type(inst).__name__}")
            return
    if "enum" in schema and inst not in schema["enum"]:
        errs.append(f"{path}: {inst!r} is not one of {schema['enum']}")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            errs.append(f"{path}: {inst} < minimum {schema['minimum']}")
        if "maximum" in schema and inst > schema["maximum"]:
            errs.append(f"{path}: {inst} > maximum {schema['maximum']}")
    if isinstance(inst, str) and "maxLength" in schema and len(inst) > schema["maxLength"]:
        errs.append(f"{path}: string longer than {schema['maxLength']}")
    if isinstance(inst, dict):
        for k in schema.get("required", []):
            if k not in inst:
                errs.append(f"{path}: missing required property '{k}'")
        props = schema.get("properties", {})
        for k, v in inst.items():
            if k in props:
                _mini_validate(v, props[k], f"{path}.{k}", errs, root)
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected property '{k}'")
    if isinstance(inst, list):
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            errs.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, v in enumerate(inst):
                _mini_validate(v, schema["items"], f"{path}[{i}]", errs, root)


def validate(instance: Any, schema: dict) -> list[str]:
    """List of validation error messages (empty when valid)."""
    try:
        import jsonschema
    except ImportError:  # pragma: no cover - exercised when the extra is not installed
        errs: list[str] = []
        _mini_validate(instance, schema, "$", errs, schema)
        return errs
    v = jsonschema.Draft202012Validator(schema)
    out = []
    for e in sorted(v.iter_errors(instance), key=lambda e: list(e.absolute_path)):
        loc = "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in e.absolute_path)
        out.append(f"{loc}: {e.message}")
    return out


def parse_and_validate(text: str, schema: dict | None) -> tuple[dict, list[str]]:
    data = extract_json(text)
    return data, (validate(data, schema) if schema else [])
