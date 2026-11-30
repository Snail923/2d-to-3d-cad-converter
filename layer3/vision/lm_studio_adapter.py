"""OpenAI-compatible chat completions (llama.cpp server, vLLM, LocalAI, ...) and LM Studio.

Capabilities are read from the server rather than assumed:

* ``GET /v1/models`` lists model ids (no vision information in the OpenAI format);
* LM Studio additionally serves ``GET /api/v0/models`` with ``type`` (``vlm`` = vision model),
  ``state`` (loaded / not-loaded) and ``max_context_length``.

Structured output starts with ``response_format: json_schema``; if the server answers 400 the
client falls back to ``json_object`` and then to schema-in-prompt (see VisionModelClient)."""
from __future__ import annotations

import json

from .vision_client import Capabilities, TransportError, VisionModelClient, http_json


class OpenAICompatibleClient(VisionModelClient):
    provider = "openai_compatible"
    default_structured = "json_schema"

    def _v1(self, path: str) -> str:
        base = self.base_url
        return f"{base}{path}" if base.endswith("/v1") else f"{base}/v1{path}"

    def _detect(self, caps: Capabilities) -> None:
        data = http_json("GET", self._v1("/models"), headers=self._headers(), timeout=min(self.timeout, 15))
        caps.reachable = True
        ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
        caps.available_models = ids
        if self.model:
            if ids and self.model not in ids:
                caps.errors.append(f"model '{self.model}' is not served by {self.base_url} (available: {ids[:10]})")
                caps.model = None
            else:
                caps.model = self.model
        elif ids:
            caps.model = ids[0]
            caps.notes.append("no model configured: using the first one listed")
        caps.vision = None      # the OpenAI model list does not say; a probe can establish it
        caps.structured_output = self.default_structured
        caps.notes.append("vision support is not reported by /v1/models; enable model.probe_vision to test it")

    def _messages(self, system, prompt, images_b64, schema, mode, history):
        text = prompt
        if schema is not None and mode != "json_schema":
            text += "\n\nReturn ONLY one JSON object matching this JSON schema:\n" + json.dumps(schema)
        content = [{"type": "text", "text": text}]
        for b in images_b64:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}",
                                                               "detail": self.detail}})
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": content})
        msgs += history or []
        return msgs

    def _chat(self, system, prompt, images_b64, schema, mode, history=None) -> str:
        payload = {"model": self.model, "messages": self._messages(system, prompt, images_b64, schema, mode, history),
                   "temperature": self.temperature, "max_tokens": self.out_tokens(), "stream": False}
        if schema is not None and mode == "json_schema":
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "layer3_result", "strict": False, "schema": schema}}
        elif schema is not None and mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        data = http_json("POST", self._v1("/chat/completions"), payload, self._headers(), self.timeout)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise TransportError(f"unexpected completion format: {str(data)[:200]}") from None
        u = data.get("usage") or {}
        think = msg.get("reasoning_content") or msg.get("reasoning") or ""
        self.last_usage = {"prompt_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                           "thinking_chars": len(think)}
        content = msg.get("content")
        self.last_finish = {"finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
                            "content_chars": len(content) if isinstance(content, str) else None,
                            "thinking_chars": len(think), "thinking_tail": think[-300:]}
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content or ""


class LMStudioClient(OpenAICompatibleClient):
    provider = "lmstudio"

    def _detect(self, caps: Capabilities) -> None:
        base = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            data = http_json("GET", f"{base}/api/v0/models", headers=self._headers(), timeout=min(self.timeout, 15))
        except TransportError as e:
            if getattr(e, "status", None) in (404, 405):
                caps.notes.append("LM Studio REST API (/api/v0) not available; using the OpenAI-compatible list")
                return super()._detect(caps)
            raise
        caps.reachable = True
        models = [m for m in data.get("data", []) if m.get("type") != "embeddings"]
        caps.available_models = [m["id"] for m in models]
        vlms = [m for m in models if m.get("type") == "vlm"]
        caps.vision_models = [m["id"] for m in vlms]
        chosen = None
        if self.model:
            chosen = next((m for m in models if m["id"] == self.model), None)
            if chosen is None:
                caps.errors.append(f"model '{self.model}' is not available in LM Studio "
                                   f"(available: {caps.available_models[:10]})")
        else:
            loaded = [m for m in vlms if m.get("state") == "loaded"]
            chosen = (loaded or vlms or [None])[0]
            if chosen is not None:
                caps.notes.append(f"no model configured: using vision model {chosen['id']}"
                                  + (" (loaded)" if chosen.get("state") == "loaded" else " (not loaded yet: JIT load)"))
            else:
                caps.errors.append("LM Studio lists no vision (vlm) model; download one, e.g. a Qwen2.5-VL / Gemma 3 build")
        if chosen is not None:
            caps.model = chosen["id"]
            caps.vision = chosen.get("type") == "vlm"
            caps.context_window = chosen.get("loaded_context_length") or chosen.get("max_context_length")
            if not caps.vision:
                caps.errors.append(f"model {chosen['id']} is type '{chosen.get('type')}', not a vision model (vlm)")
        caps.structured_output = "json_schema"   # LM Studio supports response_format json_schema
