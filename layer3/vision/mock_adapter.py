"""Deterministic stand-in for a vision model (tests, dry runs, replay of recorded answers).

``responder(request) -> str | dict`` receives ``{"task", "prompt", "system", "n_images",
"schema", "attempt"}``; ``task`` is read from the ``TASK:`` line every Layer 3 prompt starts
with. Without a responder every inspection returns an empty, "completed" result."""
from __future__ import annotations

import json
import re
from typing import Callable

from .vision_client import Capabilities, TransportError, VisionModelClient


class MockVisionClient(VisionModelClient):
    provider = "mock"

    def __init__(self, model_cfg: dict | None = None, responder: Callable[[dict], str | dict] | None = None,
                 vision: bool = True, reachable: bool = True):
        cfg = {"retry_backoff_s": 0, **(model_cfg or {})}
        cfg["base_url"] = "mock://"
        cfg["model"] = cfg.get("model") or "mock-vlm"
        super().__init__(cfg)
        self.responder = responder
        self._vision = vision
        self._reachable = reachable
        self.requests: list[dict] = []
        self.task = None
        self.usage: dict | None = None      # token usage to report for every request (tests)
        self.finish: dict | None = None     # finish information to report (tests: cut-off answers)

    def set_task(self, task) -> None:
        """Called by the InspectionManager before each request (lets a responder see the task context)."""
        self.task = task

    def _detect(self, caps: Capabilities) -> None:
        if not self._reachable:
            raise TransportError("cannot reach mock://: connection refused")
        caps.reachable = True
        caps.model = self.model
        caps.available_models = [self.model]
        caps.vision = self._vision
        caps.structured_output = "json_schema"

    def _chat(self, system, prompt, images_b64, schema, mode, history=None) -> str:
        m = re.search(r"^TASK:\s*(\S+)", prompt, re.M)
        req = {"task": m.group(1) if m else None, "prompt": prompt, "system": system, "n_images": len(images_b64),
               "schema": schema, "attempt": 1 + len(history or []) // 2, "task_obj": self.task,
               "max_tokens": self.out_tokens()}
        if self.usage is not None:
            self.last_usage = dict(self.usage)
        if self.finish is not None:
            self.last_finish = dict(self.finish)
        self.requests.append(req)
        if self.responder is None:
            return json.dumps({"status": "completed", "summary": "mock", "findings": [], "regions": []})
        out = self.responder(req)
        return out if isinstance(out, str) else json.dumps(out)


def _kind_from_question(text: str) -> str:
    t = text.upper()
    for word, kind in (("WINDOW", "window"), ("DOOR", "door"), ("WALL", "wall"), ("OPENING", "window")):
        if word in t:
            return kind
    return "other"


def scripted_answer(req: dict) -> dict:
    """Self-test answers: confirm every question, saying the element is what the question names. Not a model:
    it exercises the whole path (chunk -> verdict -> correction -> validation -> application) on the user's drawing."""
    import re
    lines = re.findall(r"^(Q\d+):(.*)$", req["prompt"], re.M)
    if req["task"] == "chunk":
        return {"checks": [{"q": q, "answer": "confirm", "is": _kind_from_question(t), "confidence": 0.97,
                            "seen": "self-test answer"} for q, t in lines], "findings": [],
                "notes": "self-test: scripted answers, no model"}
    if req["task"] in ("door", "window", "candidate"):
        return {"analysis": "self-test", "decision": "confirm", "element_type": _kind_from_question(req["prompt"]),
                "observed_evidence": ["self-test answer"], "confidence": 0.97, "requires_manual_review": False,
                "explanation": "self-test: scripted answer, no model"}
    if req["task"] is None:      # the vision probe
        return {"color": "red"}
    return {"status": "completed", "analysis": "self-test", "findings": [], "regions": []}


class SelfTestClient(MockVisionClient):
    """Provider "selftest": scripted answers so a person can check that corrections reach the model end to end."""
    provider = "selftest"

    def __init__(self, model_cfg: dict | None = None):
        super().__init__({**(model_cfg or {}), "model": "self-test (no model)"}, responder=scripted_answer)
