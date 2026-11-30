"""Ollama (native API).

* ``GET /api/version``  - server version (JSON-schema ``format`` needs >= 0.5.0; older: "json")
* ``GET /api/tags``     - installed models
* ``POST /api/show``    - ``capabilities`` (contains ``"vision"`` on recent versions); older
                          versions expose a ``projector_info`` / clip keys for vision models
* ``POST /api/chat``    - images are base64 strings in ``messages[].images``"""
from __future__ import annotations

import json

from .vision_client import Capabilities, TransportError, VisionModelClient, http_json


def _ver(s: str | None) -> tuple:
    try:
        return tuple(int(x) for x in (s or "0").split("-")[0].split(".")[:3])
    except ValueError:
        return (0,)


class OllamaClient(VisionModelClient):
    provider = "ollama"

    def __init__(self, model_cfg: dict):
        model_cfg = dict(model_cfg)
        if not model_cfg.get("base_url") or model_cfg.get("base_url") == "http://localhost:1234":
            model_cfg["base_url"] = "http://localhost:11434"
        super().__init__(model_cfg)

    def _show(self, name: str) -> dict:
        return http_json("POST", f"{self.base_url}/api/show", {"model": name}, self._headers(), min(self.timeout, 30))

    @staticmethod
    def _has_vision(info: dict) -> bool | None:
        caps = info.get("capabilities")
        if isinstance(caps, list):
            return "vision" in caps
        if info.get("projector_info"):
            return True
        mi = info.get("model_info") or {}
        if any(".vision." in k or k.startswith("clip.") for k in mi):
            return True
        return None

    def _detect(self, caps: Capabilities) -> None:
        try:
            caps.server_version = http_json("GET", f"{self.base_url}/api/version", headers=self._headers(),
                                            timeout=min(self.timeout, 15)).get("version")
        except TransportError as e:
            if getattr(e, "status", None) is None:
                raise
        tags = http_json("GET", f"{self.base_url}/api/tags", headers=self._headers(), timeout=min(self.timeout, 15))
        caps.reachable = True
        names = [m.get("name") or m.get("model") for m in tags.get("models", [])]
        caps.available_models = [n for n in names if n]
        caps.structured_output = "json_schema" if _ver(caps.server_version) >= (0, 5, 0) else "json_object"
        candidates = [self.model] if self.model else caps.available_models
        if self.model and self.model not in caps.available_models and f"{self.model}:latest" not in caps.available_models:
            caps.errors.append(f"model '{self.model}' is not installed (ollama pull {self.model})")
            return
        for name in candidates:
            try:
                info = self._show(name)
            except TransportError as e:
                caps.errors.append(f"/api/show {name}: {e}")
                continue
            v = self._has_vision(info)
            if self.model or v:
                caps.model = name
                caps.vision = v
                mi = info.get("model_info") or {}
                ctx = next((val for k, val in mi.items() if k.endswith(".context_length")), None)
                caps.context_window = int(ctx) if ctx else None
                if v is False:
                    caps.errors.append(f"model {name} does not report the 'vision' capability")
                elif v is None:
                    caps.notes.append(f"Ollama {caps.server_version} does not report capabilities; vision unknown")
                if not self.model:
                    caps.notes.append(f"no model configured: using vision model {name}")
                return
        if not caps.model:
            caps.errors.append("no installed Ollama model reports vision (e.g. ollama pull qwen2.5vl:7b)")

    def _chat(self, system, prompt, images_b64, schema, mode, history=None) -> str:
        text = prompt
        if schema is not None and mode != "json_schema":
            text += "\n\nReturn ONLY one JSON object matching this JSON schema:\n" + json.dumps(schema)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": text, "images": images_b64})
        msgs += history or []
        opts = {"temperature": self.temperature, "num_predict": self.out_tokens()}
        if self.context_window:
            opts["num_ctx"] = int(self.context_window)
        payload = {"model": self.model, "messages": msgs, "stream": False, "options": opts}
        if schema is not None and mode == "json_schema":
            payload["format"] = schema
        elif schema is not None and mode == "json_object":
            payload["format"] = "json"
        data = http_json("POST", f"{self.base_url}/api/chat", payload, self._headers(), self.timeout)
        msg = data.get("message") or {}
        self.last_usage = {"prompt_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count"),
                           "thinking_chars": len(msg.get("thinking") or "")}
        self.last_finish = {"finish_reason": data.get("done_reason"), "content_chars": len(msg.get("content") or ""),
                            "thinking_chars": len(msg.get("thinking") or ""), "thinking_tail": (msg.get("thinking") or "")[-300:]}
        try:
            return data["message"]["content"] or ""
        except (KeyError, TypeError):
            raise TransportError(f"unexpected Ollama reply: {str(data)[:200]}") from None
