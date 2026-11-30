"""Local HTTP API for the web app's Layer 3 panel (served by ``python -m sympoint_converter web``).

The browser engine (Pyodide) cannot run Layer 3 (Pillow, HTTP calls to the model server, long jobs),
so the page sends the drawing, the method and its current corrections to this API on the same
local server (127.0.0.1 only). A job re-runs Layer 1 + 2 in CPython exactly as the page did
(same engine, same corrections, so the same element ids), runs Layer 3 in a background thread and
exposes its progress and findings while it runs. Approved corrections come back as a complete
corrections file that the page loads and re-runs itself.

    GET  /api/layer3/ping                      availability (dependencies installed?)
    POST /api/layer3/check   {model}           capabilities / model list of the local model server
    POST /api/layer3/start   {...}             -> {job}
    GET  /api/layer3/status?job=ID&log=N       stage, log lines from N, requests, live findings, result
    POST /api/layer3/stop    {job}             stop sending requests (the run ends with a partial report)
    POST /api/layer3/approve {job, ids}        apply with validation -> {results, corrections}
    GET  /api/layer3/file/ID/<path>            crops and the HTML report of a job
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import tempfile
import threading
import time
import traceback
import uuid
from urllib.parse import parse_qs, unquote, urlparse

PREFIX = "/api/layer3/"
JOBS: dict[str, "Job"] = {}
_LOCK = threading.Lock()


def work_dir() -> str:
    d = os.environ.get("LAYER3_WEB_DIR") or os.path.join(tempfile.gettempdir(), "layer3_web")
    os.makedirs(d, exist_ok=True)
    return d


def deps_problem() -> str | None:
    for mod, pkg in (("PIL", "Pillow"), ("yaml", "PyYAML")):
        try:
            __import__(mod)
        except ImportError:
            return f"{pkg} is not installed: pip install -r requirements-layer3.txt (then restart the web server)"
    return None


# ---------------------------------------------------------------------- jobs
class Job:
    def __init__(self, req: dict):
        self.id = uuid.uuid4().hex[:12]
        self.req = req
        self.dir = os.path.join(work_dir(), self.id)
        os.makedirs(self.dir, exist_ok=True)
        self.state = "queued"           # queued | layer2 | running | done | failed
        self.log: list[str] = []
        self.t0 = time.time()
        self.vp = None
        self.report: dict | None = None
        self.error: str | None = None
        self.corrections_full: dict | None = None
        self.stop_requested = False

    def say(self, msg: str) -> None:
        self.log.append(f"[{time.time() - self.t0:6.1f}s] {msg}")

    def stop(self) -> None:
        self.stop_requested = True
        if self.vp is not None:
            self.vp.stop_event.set()
        self.say("stop requested: no more model requests are sent")

    # ---- run -----------------------------------------------------------------------
    def run(self) -> None:
        from .config import Layer3Config
        from .core.verification_pipeline import VerificationPipeline, run_layer2
        r = self.req
        try:
            name = os.path.basename(r.get("file_name") or "drawing.dxf")
            name = re.sub(r"[^\w.\-]+", "_", name) or "drawing.dxf"
            path = os.path.join(self.dir, name)
            with open(path, "wb") as fh:
                fh.write(base64.b64decode(r["dxf_b64"]))
            method = "sympoint" if r.get("method") == "sympoint" else "rules"
            l2 = {}
            if method == "sympoint" and r.get("sympoint"):
                sp = {k: v for k, v in r["sympoint"].items() if k in ("tile_m", "use_reasoning") and v is not None}
                if sp:
                    l2["_sympoint"] = sp
            self.state = "layer2"
            self.say(f"Layer 1 + 2 ({'approach 2 · SymPointV2' if method == 'sympoint' else 'approach 1 · rules'}) "
                     f"on {name} with the page's corrections")
            pipe, st = run_layer2(path, method, r.get("corrections") or None, l2 or None,
                                  sympoint_url=(r.get("sympoint") or {}).get("url"), progress=lambda m: None)
            if self.stop_requested:
                raise RuntimeError("stopped before the inspection started")
            cfg = Layer3Config(_config_overrides(r.get("config") or {}))
            self.vp = VerificationPipeline(cfg, progress=self.say)
            self.state = "running"
            self.say(f"Layer 3 · mode {cfg['mode']} · model {cfg['model']['provider']} {cfg['model'].get('model') or '(auto)'} "
                     f"at {cfg['model']['base_url']}")
            rep = self.vp.run(pipe, st, self.dir, name=os.path.splitext(name)[0], layer2_config=l2 or None)
            rep.pop("_state", None)
            self.report = rep
            with open(rep["outputs"]["corrections_full"], encoding="utf-8") as fh:
                self.corrections_full = json.load(fh)
            s = rep["summary"]
            self.say(f"done: {s['findings']} findings, {s['corrections_validated']} corrections validated, "
                     f"{s['corrections_applied']} applied" + (f"; errors: {'; '.join(rep['errors'])}" if rep["errors"] else ""))
            self.state = "done"
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            self.say("failed: " + self.error)
            self.log.append(traceback.format_exc(limit=4))
            self.state = "failed"

    # ---- status --------------------------------------------------------------------
    def url(self, path: str | None) -> str | None:
        if not path:
            return None
        rel = os.path.relpath(path, self.dir).replace(os.sep, "/")
        return f"{PREFIX}file/{self.id}/{rel}"

    def findings(self) -> list[dict]:
        if self.report is not None:
            src = self.report["findings"]
            corr = {c["correction_id"]: c for c in self.report["corrections"]}
        elif self.vp is not None and self.vp.live.get("findings") is not None:
            src = [f.to_dict() for f in list(self.vp.live["findings"].findings)]
            corr = {}
        else:
            return []
        out = []
        for f in src:
            pc = f.get("proposed_correction") or {}
            c = corr.get(pc.get("correction_id"))
            loc = f.get("location") or {}
            out.append({
                "id": f["finding_id"], "verdict": f["verdict"], "issue": f["issue_type"], "category": f["category"],
                "origin": f["origin"], "stage": f["inspection_type"], "description": f["description"],
                "decision": f.get("decision"), "element_type": f.get("element_type"),
                "confidence": f.get("confidence"), "combined": f.get("combined_confidence"),
                "elements": f["reconstructed_element_ids"], "bbox": loc.get("model_bbox"), "xy": loc.get("model_xy"),
                "dxf": [loc.get("x"), loc.get("y")], "precision": loc.get("precision"),
                "model_evidence": f.get("model_evidence") or [], "cad_evidence": f.get("original_cad_evidence") or [],
                "handles": [s.get("handle") for s in f.get("source_entities") or []][:8],
                "explanation": f.get("explanation") or "", "review": f.get("requires_manual_review"),
                "images": {k: self.url(v) for k, v in (f.get("images") or {}).items()},
                "correction": None if c is None else {
                    "id": c["correction_id"], "operation": c["operation"], "targets": c["target_element_ids"],
                    "status": c["status"], "reason": c.get("status_reason"), "band": c.get("decision_band"),
                    "combined": (c.get("confidence") or {}).get("combined"), "geometry": c["geometry_status"],
                    "value": (c.get("parameters") or {}).get("type") or (c.get("parameters") or {}).get("name"),
                    "action": c.get("action")},
                "proposed_operation": pc.get("operation"),
            })
        return out

    def status(self, log_from: int = 0) -> dict:
        mgr = self.vp.live.get("manager") if self.vp is not None else None
        req = None
        if mgr is not None:
            recs = list(mgr.records)
            req = {"planned": mgr.planned, "done": len(recs),
                   "completed": sum(1 for x in recs if x.status == "completed"),
                   "cached": sum(1 for x in recs if x.cached), "invalid": sum(1 for x in recs if x.status == "invalid"),
                   "failed": sum(1 for x in recs if x.status == "failed"),
                   "skipped": sum(1 for x in recs if x.status == "skipped")}
        ctx = self.vp.live.get("context") if self.vp is not None else None
        chunks = [dict(c) for c in (getattr(ctx, "chunks", None) or [])]
        out = {"job": self.id, "state": self.state, "elapsed_s": round(time.time() - self.t0, 1), "chunks": chunks,
               "stage": (self.vp.live.get("stage") if self.vp is not None else None), "requests": req,
               "log": self.log[log_from:], "log_next": len(self.log), "error": self.error,
               "findings": self.findings()}
        if self.report is not None:
            rep = self.report
            out.update(summary=rep["summary"], vision_used=rep["vision_used"], model=(rep.get("model") or {}).get("model"),
                       errors=rep["errors"], mode=rep["mode"], report_url=self.url(rep["outputs"]["report_html"]),
                       corrections_full=self.corrections_full,
                       applied=rep["summary"]["corrections_applied"],
                       overview=self.url(((rep.get("overview") or {}).get("images") or {}).get("overlay")))
        return out


def _config_overrides(c: dict) -> dict:
    """Only the settings the panel may change (no file paths, no cache directory)."""
    ov: dict = {}
    m = {k: v for k, v in (c.get("model") or {}).items()
         if k in ("provider", "base_url", "model", "api_key", "timeout_s", "max_image_side_px", "temperature",
                  "max_output_tokens", "context_window", "probe_vision", "structured_output", "max_retries",
                  "no_think")
         and v not in (None, "")}
    if m:
        ov["model"] = m
    if c.get("mode") in ("suggest", "auto", "manual"):
        ov["mode"] = c["mode"]
    for sec, keys in (("limits", ("max_rooms", "max_wall_tiles", "max_door_candidates", "max_window_candidates",
                                  "inspect_all_walls")),
                      ("stages", ("overview", "chunks", "rooms", "walls", "doors", "windows", "consistency")),
                      ("chunks", ("size_m", "overlap_m", "max_chunks", "skip_clean", "max_questions", "max_output_tokens",
                                  "px", "images"))):
        d = {k: v for k, v in (c.get(sec) or {}).items() if k in keys and v is not None}
        if d:
            ov[sec] = d
    return ov


# ---------------------------------------------------------------------- dispatch
def _json(handler, code: int, obj) -> None:
    body = json.dumps(obj, default=str).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _body(handler) -> dict:
    n = int(handler.headers.get("Content-Length") or 0)
    if n > 600 * 1024 * 1024:
        raise ValueError("request too large")
    raw = handler.rfile.read(n) if n else b"{}"
    return json.loads(raw or b"{}")


def handle(handler, method: str) -> bool:
    """Serve /api/layer3/* on a BaseHTTPRequestHandler. Returns False for other paths."""
    u = urlparse(handler.path)
    if not u.path.startswith(PREFIX):
        return False
    route = u.path[len(PREFIX):]
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    try:
        if route == "ping":
            prob = deps_problem()
            return _json(handler, 200, {"ok": prob is None, "problem": prob, "work_dir": work_dir()}) or True
        if deps_problem():
            return _json(handler, 503, {"error": deps_problem()}) or True
        if route == "check" and method == "POST":
            from .config import Layer3Config
            from .vision import create_client
            b = _body(handler)
            caps = create_client(Layer3Config(_config_overrides(b))).check_capabilities()
            return _json(handler, 200, caps.to_dict()) or True
        if route == "probe" and method == "POST":
            # "Test model": one tiny image, a two-word JSON answer: can it see, does it answer JSON, how long, cut off?
            from .config import Layer3Config
            from .vision import create_client
            b = _body(handler)
            ov = _config_overrides(b)
            ov.setdefault("model", {})["probe_vision"] = True
            caps = create_client(Layer3Config(ov)).check_capabilities()
            return _json(handler, 200, caps.to_dict()) or True
        if route == "start" and method == "POST":
            b = _body(handler)
            if not b.get("dxf_b64"):
                return _json(handler, 400, {"error": "no drawing"}) or True
            with _LOCK:
                running = [j for j in JOBS.values() if j.state in ("queued", "layer2", "running")]
                if running:
                    return _json(handler, 409, {"error": "a Layer 3 run is already going", "job": running[0].id}) or True
                job = Job(b)
                JOBS[job.id] = job
            threading.Thread(target=job.run, daemon=True, name=f"layer3-{job.id}").start()
            return _json(handler, 200, {"job": job.id}) or True
        if route == "status":
            job = JOBS.get(q.get("job", ""))
            if job is None:
                return _json(handler, 404, {"error": "unknown job"}) or True
            return _json(handler, 200, job.status(int(q.get("log", 0) or 0))) or True
        if route == "stop" and method == "POST":
            job = JOBS.get(_body(handler).get("job", ""))
            if job is None:
                return _json(handler, 404, {"error": "unknown job"}) or True
            job.stop()
            return _json(handler, 200, {"ok": True}) or True
        if route == "approve" and method == "POST":
            from .config import Layer3Config
            from .core.verification_pipeline import approve
            b = _body(handler)
            job = JOBS.get(b.get("job", ""))
            if job is None or job.report is None:
                return _json(handler, 404, {"error": "unknown or unfinished job"}) or True
            ids = [str(x) for x in b.get("ids") or []]
            job.say(f"applying {len(ids)} approved correction(s) with validation")
            res = approve(job.report["outputs"]["report_json"], ids, Layer3Config(_config_overrides(job.req.get("config") or {})),
                          sympoint_url=(job.req.get("sympoint") or {}).get("url"))
            res.pop("state", None)
            with open(res["corrections_file"], encoding="utf-8") as fh:
                full = json.load(fh)
            by = {c["correction_id"]: c for c in job.report["corrections"]}
            for r in res["results"]:
                if r["correction_id"] in by:
                    by[r["correction_id"]]["status"] = r["status"]
                    by[r["correction_id"]]["status_reason"] = r.get("reason")
            job.say("approved: " + ", ".join(f"{r['correction_id']} {r['status']}" for r in res["results"]))
            return _json(handler, 200, {"results": res["results"], "corrections": full}) or True
        if route.startswith("file/") and method == "GET":
            parts = route.split("/", 2)
            job = JOBS.get(parts[1]) if len(parts) == 3 else None
            if job is None:
                return _json(handler, 404, {"error": "unknown job"}) or True
            p = os.path.realpath(os.path.join(job.dir, unquote(parts[2])))
            if not p.startswith(os.path.realpath(job.dir) + os.sep) or not os.path.isfile(p):
                return _json(handler, 404, {"error": "not found"}) or True
            with open(p, "rb") as fh:
                data = fh.read()
            handler.send_response(200)
            handler.send_header("Content-Type", mimetypes.guess_type(p)[0] or "application/octet-stream")
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
            return True
        return _json(handler, 404, {"error": f"unknown endpoint {route}"}) or True
    except Exception as e:  # noqa: BLE001
        return _json(handler, 500, {"error": f"{type(e).__name__}: {e}"}) or True
