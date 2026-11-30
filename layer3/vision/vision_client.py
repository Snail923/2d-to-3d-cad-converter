"""Provider-independent interface to a locally hosted vision-language model.

Adapters implement two primitives: ``_list_models`` / ``_probe`` for capability detection and
``_chat(messages, images, response_schema)`` for one request. Everything else (image encoding,
JSON parsing, schema validation, controlled retries, transport retries) lives here, so a new
local server needs only a small adapter.

The model is an *inspection* component: callers get validated JSON back and decide what to do
with it. Nothing in this module can change the building model."""
from __future__ import annotations

import base64
import io
import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .response_parser import ResponseParseError, extract_json, validate

log = logging.getLogger("layer3.vision")


class VisionUnavailable(RuntimeError):
    """The configured endpoint / model cannot serve the request (down, no vision, disabled)."""


class TransportError(RuntimeError):
    pass


@dataclass
class Capabilities:
    provider: str
    base_url: str
    reachable: bool = False
    model: str | None = None
    available_models: list[str] = field(default_factory=list)
    vision_models: list[str] | None = None     # models the server marks as vision models (None: it does not say)
    vision: bool | None = None                 # None: the server does not say
    vision_probe_passed: bool | None = None    # result of an actual test image, if probed
    structured_output: str = "prompt_only"     # json_schema | json_object | prompt_only
    context_window: int | None = None
    server_version: str | None = None
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    probe: dict | None = None                  # details of the vision probe (answer, seconds, tokens, cut off?)

    @property
    def usable(self) -> bool:
        return self.reachable and bool(self.model) and self.vision is not False and self.vision_probe_passed is not False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usable"] = self.usable
        return d


@dataclass
class StructuredResult:
    data: dict | None
    valid: bool
    raw_text: str | None
    attempts: int
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0
    model: str | None = None
    cached: bool = False
    usage: dict | None = None      # prompt / output / thinking tokens summed over the attempts (if the server reports them)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------- images
def encode_image(img: Any, max_side: int | None = None) -> str:
    """PIL image, PNG/JPEG bytes or a file path -> base64 PNG (downscaled to ``max_side``)."""
    from PIL import Image
    if isinstance(img, (bytes, bytearray)):
        im = Image.open(io.BytesIO(img))
    elif isinstance(img, str):
        im = Image.open(img)
    else:
        im = img
    if max_side and max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.LANCZOS)
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def http_json(method: str, url: str, payload: dict | None = None, headers: dict | None = None,
              timeout: float = 60.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500] if e.fp else ""
        err = TransportError(f"HTTP {e.code} from {url}: {detail}")
        err.status = e.code  # type: ignore[attr-defined]
        raise err from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise TransportError(f"cannot reach {url}: {getattr(e, 'reason', e)}") from None
    try:
        return json.loads(body) if body else {}
    except json.JSONDecodeError:
        raise TransportError(f"non-JSON reply from {url}: {body[:200]}") from None


# ---------------------------------------------------------------------- base client
class VisionModelClient:
    provider = "base"

    def __init__(self, model_cfg: dict):
        self.cfg = dict(model_cfg)
        self.base_url = (self.cfg.get("base_url") or "").rstrip("/")
        self.model = self.cfg.get("model") or None
        self.timeout = float(self.cfg.get("timeout_s", 180))
        self.max_retries = int(self.cfg.get("max_retries", 2))
        self.temperature = float(self.cfg.get("temperature", 0.1))
        self.max_tokens = int(self.cfg.get("max_output_tokens", 2048))
        self.no_think = bool(self.cfg.get("no_think", False))
        self._tok_override: int | None = None
        self.last_usage: dict | None = None      # set by the adapters after each request
        self.last_finish: dict | None = None     # finish reason, answer / thinking length of the last request
        self.max_side = int(self.cfg.get("max_image_side_px", 1280))
        self.detail = self.cfg.get("image_detail", "high")
        self.context_window = self.cfg.get("context_window")
        self.backoff = float(self.cfg.get("retry_backoff_s", 2.0))
        self._caps: Capabilities | None = None
        self.stats = {"requests": 0, "failures": 0, "retries": 0, "seconds": 0.0}

    # ---- adapter primitives -------------------------------------------------------
    def _headers(self) -> dict:
        k = self.cfg.get("api_key")
        return {"Authorization": f"Bearer {k}"} if k else {}

    def _detect(self, caps: Capabilities) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _chat(self, system: str | None, prompt: str, images_b64: list[str], schema: dict | None,
              mode: str, history: list[dict] | None = None) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    # ---- public API ---------------------------------------------------------------
    def check_capabilities(self, refresh: bool = False) -> Capabilities:
        if self._caps is not None and not refresh:
            return self._caps
        caps = Capabilities(provider=self.provider, base_url=self.base_url)
        try:
            self._detect(caps)
        except TransportError as e:
            caps.errors.append(str(e))
        if caps.model:
            self.model = caps.model
        self._caps = caps                      # stored first: the probe itself goes through _require()
        if caps.reachable and caps.model and self.cfg.get("probe_vision") and caps.vision is not False:
            self._probe_vision(caps)
        return caps

    def _probe_vision(self, caps: Capabilities) -> None:
        """Ask about a tiny synthetic image whose answer is known (a red square on white)."""
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (96, 96), "white")
        ImageDraw.Draw(im).rectangle([24, 24, 72, 72], fill=(220, 0, 0))
        schema = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
        try:
            r = self.analyze_structured([im], "What colour is the filled square in this image? "
                                              'Answer as JSON: {"color": "<one word>"}.', schema,
                                        max_tokens=max(self.max_tokens, 256))
            caps.vision_probe_passed = bool(r.valid and "red" in str(r.data.get("color", "")).lower())
            caps.probe = {"passed": caps.vision_probe_passed, "json_ok": r.valid, "answer": r.data,
                          "raw": (r.raw_text or "")[:600], "seconds": r.seconds, "attempts": r.attempts,
                          "usage": r.usage, "errors": r.errors[:3]}
            if not caps.vision_probe_passed:
                caps.notes.append(f"vision probe answered {r.data if r.valid else r.errors}")
        except (TransportError, VisionUnavailable) as e:
            caps.vision_probe_passed = False
            caps.errors.append(f"vision probe failed: {e}")

    def explain_empty(self, raw: str | None) -> str | None:
        """Why an answer held no JSON, in words a person can act on (from the server's finish information)."""
        fin = self.last_finish or {}
        self.last_finish = None
        cut = fin.get("finish_reason") in ("length", "max_tokens")
        think = fin.get("thinking_chars") or 0
        empty = not (raw or "").strip()
        if cut and (empty or think):
            return (f"the answer was cut off at the {self.out_tokens()}-token limit"
                    + (f" after {think} characters of hidden thinking" if think else "")
                    + ": raise 'max answer tokens', or tick 'short answers: no hidden thinking', or use a non-reasoning model")
        if cut:
            return f"the answer was cut off at the {self.out_tokens()}-token limit: raise 'max answer tokens'"
        if empty and think:
            return f"the model wrote {think} characters of thinking but an empty answer"
        if empty:
            return "the model returned an empty answer (is it a vision model? images may be refused silently)"
        return None

    def _require(self) -> Capabilities:
        caps = self.check_capabilities()
        if not caps.reachable:
            raise VisionUnavailable("; ".join(caps.errors) or f"{self.provider} endpoint not reachable")
        if not caps.model:
            raise VisionUnavailable(f"no model available on {self.base_url} (set model.model)")
        if caps.vision is False:
            raise VisionUnavailable(f"model {caps.model} does not accept images")
        return caps

    def analyze_image(self, image: Any, prompt: str, system: str | None = None) -> str:
        return self.analyze_images([image], prompt, system)

    def analyze_images(self, images: list[Any], prompt: str, system: str | None = None) -> str:
        self._require()
        b64 = [encode_image(i, self.max_side) for i in images]
        return self._timed(lambda: self._chat(system, prompt, b64, None, "prompt_only"))

    def out_tokens(self) -> int:
        return self._tok_override or self.max_tokens

    def analyze_structured(self, images: list[Any], prompt: str, schema: dict, system: str | None = None,
                           extra_check: Callable[[dict], list[str]] | None = None,
                           max_tokens: int | None = None) -> StructuredResult:
        """Ask for JSON matching ``schema``; re-ask with the error on invalid output.

        ``extra_check`` adds semantic validation (e.g. "element ids must be from the supplied list")."""
        caps = self._require()
        b64 = [encode_image(i, self.max_side) for i in images]
        if self.no_think:   # Qwen3-style switch: skip the hidden reasoning (other models ignore the line)
            prompt = prompt + "\n/no_think"
        self._tok_override = max_tokens
        usage = {"prompt_tokens": 0, "output_tokens": 0, "thinking_chars": 0, "reported": False}

        def add_usage():
            u = self.last_usage
            self.last_usage = None
            if u:
                usage["reported"] = True
                for k in ("prompt_tokens", "output_tokens", "thinking_chars"):
                    usage[k] += int(u.get(k) or 0)
        mode = caps.structured_output
        pref = self.cfg.get("structured_output", "auto")
        if pref != "auto":
            mode = pref
        errors: list[str] = []
        history: list[dict] = []
        raw = None
        t0 = time.perf_counter()
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            if attempt:
                self.stats["retries"] += 1
            try:
                raw = self._timed(lambda: self._chat(system, prompt, b64, schema, mode, history))
                add_usage()
            except TransportError as e:
                status = getattr(e, "status", None)
                if status == 400 and mode in ("json_schema", "json_object"):
                    # the server refused structured output: degrade and remember
                    errors.append(f"structured output '{mode}' refused: {e}")
                    mode = "json_object" if mode == "json_schema" else "prompt_only"
                    caps.structured_output = mode
                    continue
                errors.append(str(e))
                self.stats["failures"] += 1
                if attempt < self.max_retries:
                    time.sleep(min(self.backoff * (attempt + 1), 6.0))
                continue
            try:
                data = extract_json(raw)
            except ResponseParseError as e:
                why = self.explain_empty(raw)
                errors.append(f"attempt {attempts}: {e}" + (f" — {why}" if why else ""))
                if why and "cut off" in why:
                    break        # the same token limit gives the same cut-off answer: no point asking again
                history = [{"role": "assistant", "content": raw[:4000]},
                           {"role": "user", "content": "Your answer was not a valid JSON object. Reply again with "
                                                       "ONLY one JSON object that matches the schema. No prose."}]
                continue
            problems = validate(data, schema)
            if extra_check is not None and not problems:
                problems = extra_check(data)
            if not problems:
                self._tok_override = None
                return StructuredResult(data, True, raw, attempts, errors, round(time.perf_counter() - t0, 3), self.model,
                                        usage=usage if usage["reported"] else None)
            errors.append(f"attempt {attempts}: " + "; ".join(problems[:8]))
            history = [{"role": "assistant", "content": raw[:4000]},
                       {"role": "user", "content": "Your JSON did not pass validation:\n- " + "\n- ".join(problems[:8])
                                                   + "\nReply again with ONLY the corrected JSON object."}]
        self._tok_override = None
        return StructuredResult(None, False, raw, attempts, errors, round(time.perf_counter() - t0, 3), self.model,
                                usage=usage if usage["reported"] else None)

    def _timed(self, fn):
        t0 = time.perf_counter()
        self.stats["requests"] += 1
        try:
            return fn()
        finally:
            self.stats["seconds"] = round(self.stats["seconds"] + time.perf_counter() - t0, 3)


class NullClient(VisionModelClient):
    """Provider "none": deterministic-only operation. Every model call raises VisionUnavailable."""
    provider = "none"

    def _detect(self, caps: Capabilities) -> None:
        caps.notes.append("vision model disabled (provider: none)")

    def _chat(self, *a, **k) -> str:  # pragma: no cover
        raise VisionUnavailable("vision model disabled")
