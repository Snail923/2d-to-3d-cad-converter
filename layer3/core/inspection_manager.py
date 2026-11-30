"""Runs model requests: caching, semantic validation, failure isolation, concurrency, timing.

One ``InspectionTask`` = one request (images + prompt + schema). Results are cached on disk under
a key built from the model id, the prompt name / version / text, the schema and the SHA-256 of
every image: a region whose rendered geometry did not change is not sent again. A failed or
invalid request is recorded with its errors and the pipeline continues (partial report)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ..vision.vision_client import VisionUnavailable

log = logging.getLogger("layer3.inspection")


@dataclass
class InspectionTask:
    inspection_id: str
    inspection_type: str               # overview | room | wall | door | window | candidate
    prompt_name: str
    prompt_version: str
    prompt: str
    system: str
    images: list                       # PIL images (order as described in the prompt)
    image_digest: str
    schema: dict
    schema_name: str
    extra_check: Callable[[dict], list[str]] | None = None
    context: dict = field(default_factory=dict)     # crop set, region ids, ... (not sent)
    max_tokens: int | None = None                   # output-token cap of this request (None: model default)


@dataclass
class InspectionRecord:
    inspection_id: str
    inspection_type: str
    status: str                        # completed | invalid | failed | skipped | cached
    prompt: str
    prompt_version: str
    seconds: float = 0.0
    attempts: int = 0
    cached: bool = False
    errors: list = field(default_factory=list)
    answer: dict | None = None
    raw_text: str | None = None
    crop_ids: list = field(default_factory=list)
    usage: dict | None = None          # prompt / output tokens, thinking characters (when the server reports them)

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["raw_text"] and len(d["raw_text"]) > 6000:
            d["raw_text"] = d["raw_text"][:6000] + "…"
        return d


class InspectionManager:
    def __init__(self, client, cfg, cache_dir: str | None = None, stop_event=None):
        self.client = client
        self.cfg = cfg
        self.cache_dir = cache_dir if cfg.get("cache.enabled", True) else None
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        self.records: list[InspectionRecord] = []
        self.workers = max(1, int(cfg.get("model.max_concurrent_requests", 1)))
        self.unavailable: str | None = None
        self.stop_event = stop_event
        self.planned = 0                        # requests queued so far (progress display)
        self.on_start: Callable[[InspectionTask], Any] | None = None     # live progress hooks (web panel / CLI)
        self.on_record: Callable[[InspectionTask, InspectionRecord], Any] | None = None

    def _key(self, t: InspectionTask) -> str:
        h = hashlib.sha256()
        for part in (getattr(self.client, "model", None) or "", self.client.provider, t.prompt_name, t.prompt_version,
                     t.system, t.prompt, t.schema_name, json.dumps(t.schema, sort_keys=True), t.image_digest,
                     str(self.cfg.get("model.temperature")), str(self.cfg.get("model.max_image_side_px")),
                     str(self.cfg.get("model.no_think"))):
            h.update(str(part).encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()[:32]

    def _cache_get(self, key: str) -> dict | None:
        if not self.cache_dir:
            return None
        p = os.path.join(self.cache_dir, f"{key}.json")
        try:
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def _cache_put(self, key: str, rec: InspectionRecord) -> None:
        if not self.cache_dir or rec.status != "completed":
            return
        with open(os.path.join(self.cache_dir, f"{key}.json"), "w", encoding="utf-8") as fh:
            json.dump({"answer": rec.answer, "raw_text": rec.raw_text, "attempts": rec.attempts}, fh)

    def run_one(self, t: InspectionTask) -> InspectionRecord:
        rec = InspectionRecord(t.inspection_id, t.inspection_type, "failed", t.prompt_name, t.prompt_version,
                               crop_ids=list(t.context.get("crop_ids", [])))
        if self.unavailable:
            rec.status, rec.errors = "skipped", [self.unavailable]
            return rec
        if self.stop_event is not None and self.stop_event.is_set():
            rec.status, rec.errors = "skipped", ["stopped by the user"]
            return rec
        key = self._key(t)
        hit = self._cache_get(key)
        if hit is not None:
            rec.status, rec.cached, rec.answer, rec.raw_text = "completed", True, hit["answer"], hit.get("raw_text")
            rec.attempts = 0
            return rec
        t0 = time.perf_counter()
        if hasattr(self.client, "set_task"):      # test / oracle clients only (real adapters never see the context)
            self.client.set_task(t)
        try:
            res = self.client.analyze_structured(t.images, t.prompt, t.schema, t.system, t.extra_check,
                                                 max_tokens=t.max_tokens)
        except VisionUnavailable as e:
            self.unavailable = f"vision model unavailable: {e}"
            rec.status, rec.errors = "skipped", [self.unavailable]
            log.warning(self.unavailable)
            return rec
        except Exception as e:  # noqa: BLE001  (one request must never stop the inspection run)
            rec.errors = [f"{type(e).__name__}: {e}"]
            rec.seconds = round(time.perf_counter() - t0, 3)
            return rec
        rec.seconds = round(time.perf_counter() - t0, 3)
        rec.attempts, rec.errors, rec.raw_text = res.attempts, list(res.errors), res.raw_text
        rec.usage = res.usage
        if res.valid:
            rec.status, rec.answer = "completed", res.data
            self._cache_put(key, rec)
        else:
            rec.status = "invalid"
        return rec

    def run_many(self, tasks: list[InspectionTask], on_done: Callable[[InspectionTask, InspectionRecord], Any] | None = None
                 ) -> list[InspectionRecord]:
        out: list[InspectionRecord] = []
        self.planned += len(tasks)
        if self.workers == 1 or len(tasks) <= 1:
            for t in tasks:
                self._hook(self.on_start, t)
                r = self.run_one(t)
                self._hook(self.on_record, t, r)
                out.append(r)
                self.records.append(r)
                if on_done:
                    on_done(t, r)
            return out
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for t, r in zip(tasks, ex.map(self.run_one, tasks)):
                self._hook(self.on_record, t, r)
                out.append(r)
                self.records.append(r)
                if on_done:
                    on_done(t, r)
        return out

    @staticmethod
    def _hook(fn, *args) -> None:
        if fn is not None:
            try:
                fn(*args)
            except Exception:  # noqa: BLE001  (a display hook must never stop the run)
                log.exception("progress hook failed")

    def summary(self) -> dict:
        by: dict[str, dict] = {}
        for r in self.records:
            d = by.setdefault(r.inspection_type, {"requests": 0, "completed": 0, "cached": 0, "invalid": 0, "failed": 0,
                                                  "skipped": 0, "seconds": 0.0})
            d["requests"] += 1
            d[r.status if r.status in d else "failed"] += 1
            d["cached"] += int(r.cached)
            d["seconds"] = round(d["seconds"] + r.seconds, 3)
        return by
