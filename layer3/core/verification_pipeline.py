"""Layer 3 orchestration.

    Layer 1+2 result (PipelineState, either approach)
      -> PlanView (read-only adapter)                       core/layer2_adapter.py
      -> deterministic discrepancy regions                  preprocessing/discrepancy_detector.py
      -> Stage A overview -> B rooms -> C walls -> D doors / windows -> geometric candidates
         (each stage isolated: a failure is recorded, the rest continues)
      -> findings (DXF-world locations, real handles)       core/finding_manager.py
      -> correction proposals (CAD geometry only)           corrections/correction_engine.py
      -> static validation, and in "auto" mode trial application with rollback
      -> report (JSON + HTML), correction history, Layer 2 corrections file

Modes: ``suggest`` (default) never changes the model; ``auto`` applies corrections in the
``strong`` band that pass static and trial validation; ``manual`` validates and waits for
``approve()`` (CLI ``layer3 approve`` or the HTML report's approval file)."""
from __future__ import annotations

import json
import logging
import os
import time

from .. import prompts as P
from ..config import Layer3Config
from ..corrections.correction_engine import CorrectionEngine
from ..corrections.correction_executor import CorrectionExecutor
from ..corrections.correction_history import CorrectionHistory
from ..corrections.correction_validator import CorrectionValidator
from ..inspection import (chunk_inspector, consistency_inspector, door_inspector, overview_inspector, room_inspector,
                          wall_inspector, window_inspector)
from ..inspection.base import InspectorContext
from ..preprocessing.crop_generator import CropGenerator
from ..preprocessing.discrepancy_detector import DiscrepancyDetector
from ..preprocessing.geometry_renderer import Annotations
from ..symbols.symbol_catalog import SymbolCatalog
from ..vision import create_client
from .confidence_manager import ConfidenceManager
from .finding_manager import FindingManager
from .inspection_manager import InspectionManager
from .layer2_adapter import PlanView

log = logging.getLogger("layer3")
REPORT_FORMAT = "layer3-inspection-report"
REPORT_VERSION = 1


def run_layer2(path: str, method: str = "rules", corrections: dict | None = None, config_overrides: dict | None = None,
               sympoint_url: str | None = None, sympoint_response: dict | None = None, progress=None):
    """Run Layer 1 + 2 with either approach; returns (pipeline, state).

    ``config_overrides``: approach 1 engine overrides; for approach 2, its own settings go under the
    key ``"_sympoint"`` (e.g. ``{"_sympoint": {"use_reasoning": False}}``)."""
    ov = dict(config_overrides or {})
    sp_over = ov.pop("_sympoint", None)
    if method == "sympoint":
        from sympoint_converter import load_config  # approach 2 (optional)
        from sympoint_converter.pipeline import SymPointPipeline
        pipe = SymPointPipeline(load_config(sp_over) if sp_over else None, engine_overrides=ov or None, progress=progress,
                                url=sympoint_url, response=sympoint_response,
                                labels_progress=progress or (lambda *_: None))
    else:
        from architectural_converter.pipeline.extraction_pipeline import ExtractionPipeline
        from architectural_converter.pipeline.pipeline_config import PipelineConfig
        pipe = ExtractionPipeline(PipelineConfig(ov), progress=progress)
    return pipe, pipe.process(path, corrections=corrections)


class VerificationPipeline:
    def __init__(self, cfg: Layer3Config | None = None, client=None, catalog: SymbolCatalog | None = None,
                 progress=None):
        self.cfg = cfg or Layer3Config()
        self.client = client if client is not None else create_client(self.cfg)
        self.catalog = catalog or SymbolCatalog(self.cfg.get("symbols.extra_dirs") or [])
        self.progress = progress
        import threading
        self.stop_event = threading.Event()      # set() stops sending requests; the run ends with a partial report
        self.live: dict = {}                     # findings / requests / stage while the run is going (web panel)

    def _say(self, msg):
        log.info(msg)
        if self.progress:
            try:
                self.progress(msg)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ main entry
    def run(self, pipeline, state, out_dir: str, name: str | None = None, layer2_config: dict | None = None) -> dict:
        """``layer2_config``: the configuration overrides Layer 2 ran with (stored so that ``approve``
        can reproduce exactly the same Layer 2 result and element ids)."""
        cfg = self.cfg
        name = name or os.path.splitext(os.path.basename(state.input_file))[0]
        out = os.path.join(out_dir, f"{name}.layer3")
        img_dir = os.path.join(out, "images")
        os.makedirs(img_dir, exist_ok=True)
        timings: dict[str, float] = {}
        errors: list[str] = []
        t_all = time.perf_counter()

        def timed(stage, fn):
            self.live["stage"] = stage
            t0 = time.perf_counter()
            try:
                return fn()
            except Exception as e:  # noqa: BLE001  (a failing stage must not lose the other results)
                log.exception("stage %s failed", stage)
                errors.append(f"{stage}: {type(e).__name__}: {e}")
                return None
            finally:
                timings[stage] = round(time.perf_counter() - t0, 3)

        import copy
        base_corrections = copy.deepcopy(state.corrections)
        view = PlanView(state, pipeline)
        det = DiscrepancyDetector(view, cfg)
        regions = timed("discrepancy_detection", det.run) or []
        fm = FindingManager(view)
        region_findings = {r.id: fm.from_region(r, f"geometry_{r.id}") for r in regions}
        self.live.update(view=view, findings=fm, stage="geometry checks")

        caps = timed("model_capabilities", lambda: self.client.check_capabilities())
        vision_on = bool(caps and caps.usable and cfg["model"]["provider"] != "none")
        if not vision_on:
            why = "; ".join((caps.errors if caps else []) or (caps.notes if caps else []) or ["no capabilities"])
            self._say(f"vision model not used ({why}): deterministic findings only")
        cache_dir = cfg.get("cache.dir") or os.path.join(out, "cache")
        mgr = InspectionManager(self.client, cfg, cache_dir, stop_event=self.stop_event)
        self.live["manager"] = mgr
        crops = CropGenerator(view, cfg, Annotations(det.missing_lines, det.conflict_ids, det.uncertain_ids), img_dir)
        ctx = InspectorContext(view, cfg, self.client, mgr, fm, crops, self.catalog, regions, region_findings,
                               progress=self.progress)
        self.live["context"] = ctx

        def logged(t, rec):          # one line per request: where the time goes
            u = rec.usage or {}
            tok = (f" · {u.get('prompt_tokens')} in / {u.get('output_tokens')} out tokens"
                   + (f" · {u['thinking_chars']} chars of hidden thinking" if u.get("thinking_chars") else "")) if u else ""
            self._say(f"{t.inspection_id}: {rec.status}{' (cached)' if rec.cached else ''} in {rec.seconds:.1f} s{tok}"
                      + (f" · {rec.errors[-1][:120]}" if rec.status != "completed" and rec.errors else ""))
        mgr.on_record = logged
        counts = {}
        st = cfg["stages"]
        overview_cs = timed("render_overview", lambda: crops.render(crops.overview_spec()))
        ctx.overview = overview_cs
        if vision_on:
            if st.get("overview"):
                timed("stage_a_overview", lambda: overview_inspector.run(ctx))
            if st.get("chunks"):
                counts["chunks"] = (timed("stage_b_chunks", lambda: chunk_inspector.run(ctx)) or (0,))[0]
            if st.get("rooms"):
                counts["rooms"] = (timed("stage_b_rooms", lambda: room_inspector.run(ctx)) or (0,))[0]
            if st.get("walls"):
                counts["wall_tiles"] = (timed("stage_c_walls", lambda: wall_inspector.run(ctx)) or (0,))[0]
            if st.get("doors"):
                counts["door_candidates"] = (timed("stage_d_doors", lambda: door_inspector.run(ctx)) or (0,))[0]
            if st.get("windows"):
                counts["window_candidates"] = (timed("stage_d_windows", lambda: window_inspector.run(ctx)) or (0,))[0]
            if st.get("consistency"):
                counts["geometric_candidates"] = (timed("geometric_candidates", lambda: consistency_inspector.run(ctx))
                                                  or (0,))[0]
        else:
            # deterministic-only: still render the evidence crops for the regions so a person can review them
            def crops_only():
                for r in regions[: cfg["limits"]["max_door_candidates"] + cfg["limits"]["max_window_candidates"]]:
                    cs = crops.render(crops.candidate_spec(f"region_{r.id}", r.bbox, r.element_ids, [r.id]))
                    region_findings[r.id].images = dict(cs.paths)
            timed("render_region_crops", crops_only)

        # ---------------------------------------------------------------- corrections
        hist = CorrectionHistory(cfg.get("corrections.history_file") or os.path.join(out, "correction_history.jsonl"))
        cm = ConfidenceManager(cfg, os.path.join(out, "calibration_log.jsonl"))
        engine = CorrectionEngine(view, det, cm, regions)
        proposals = timed("correction_proposals", lambda: engine.build(fm.findings)) or []
        validator = CorrectionValidator(view, det, cfg)
        for p in proposals:
            p["validation"] = {"static": validator.static(p)}
            if p["validation"]["static"]["passed"]:
                p["status"] = "validated"
            else:
                p["status"] = "rejected" if p["geometry_status"] != "needs_refinement" else "proposed"
                p["status_reason"] = (p.get("status_reason") or "") + " | " + "; ".join(
                    f"{c['name']} ({c['detail']})" for c in p["validation"]["static"]["checks"] if not c["passed"])
            hist.record(p["status"], p, validation=p["validation"])
        applied = {}
        if cfg["mode"] == "auto":
            def auto():
                ex = CorrectionExecutor(pipeline, state, CorrectionValidator(view, det, cfg), hist,
                                        cfg["corrections"]["trial_rerun"])
                for p in proposals:
                    if p["status"] == "validated" and p["action"] == "auto_eligible":
                        ok = ex.apply(p)
                        cm.record_outcome(p, "applied" if ok else p["status"])
                return ex
            ex = timed("auto_apply", auto)
            if ex is not None:
                applied = ex.layer3_only()
                state = ex.st
        report = self._report(name, view, det, fm, ctx, mgr, proposals, counts, timings, errors, caps, vision_on,
                              overview_cs, state)
        report["timings_s"]["total"] = round(time.perf_counter() - t_all, 3)
        report["layer2_config"] = layer2_config or {}
        fv = fm.validate_all()
        report["schema_problems"] = fv[:50]
        report["applied_corrections_layer2"] = applied
        paths = self._write(report, out, name, applied, base_corrections)
        report["outputs"] = paths
        with open(paths["report_json"], "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
        report["_state"] = state
        return report

    # ------------------------------------------------------------------ report
    def _report(self, name, view, det, fm, ctx, mgr, proposals, counts, timings, errors, caps, vision_on, overview_cs,
                state) -> dict:
        cfg = self.cfg
        F = fm.findings
        cat = lambda *c: [f for f in F if f.category in c]  # noqa: E731
        live_walls = sum(1 for e in view.elements.values() if e.category == "wall" and e.live)
        rooms = sum(1 for e in view.elements.values() if e.category == "room" and e.live)
        summary = {
            "chunks_total": len(ctx.chunks), "chunks_inspected": counts.get("chunks", 0),
            "chunk_findings_dropped_outside_core": ctx.dropped_outside_core,
            "rooms_total": rooms, "rooms_inspected": counts.get("rooms", 0),
            "walls_total": live_walls, "wall_tiles_inspected": counts.get("wall_tiles", 0),
            "door_candidates": len(cat("door")), "window_candidates": len(cat("window")),
            "potential_missing_elements": sum(1 for f in F if f.issue_type.startswith("missing_")),
            "potential_duplicates": sum(1 for f in F if f.issue_type in ("duplicate_wall",)),
            "geometric_inconsistencies": len(det.regions),
            "findings": len(F), "findings_confirmed_by_model": sum(1 for f in F if f.decision == "confirm"),
            "findings_dismissed_by_model": sum(1 for f in F if f.verdict == "intentional"),
            "confirmed_correct_answers": dict(ctx.confirmations),
            "corrections_proposed": len(proposals),
            "corrections_validated": sum(1 for p in proposals if p["status"] == "validated"),
            "corrections_applied": sum(1 for p in proposals if p["status"] == "applied"),
            "corrections_rejected": sum(1 for p in proposals if p["status"] in ("rejected", "rolled_back")),
            "manual_review_items": sum(1 for f in F if f.requires_manual_review and f.verdict != "intentional"),
        }
        return {
            "format": REPORT_FORMAT, "version": REPORT_VERSION, "drawing": name, "input_file": state.input_file,
            "method": "sympoint" if getattr(state, "sp_labels", None) is not None else "rules",
            "mode": cfg["mode"], "vision_used": vision_on,
            "model": caps.to_dict() if caps else None, "prompt_versions": P.versions(),
            "config": cfg.redacted(), "base_corrections": state.corrections if cfg["mode"] != "auto" else None,
            "units": view.units, "dxf_to_model": view.dxf_tf.to_list(), "bounds_model_m": list(view.bounds),
            "summary": summary, "discrepancy": det.summary(), "regions": [r.to_dict() for r in det.regions],
            "overview": overview_cs.to_dict() if overview_cs else None,
            "vision_regions": ctx.vision_regions, "chunks": ctx.chunks,
            "findings": [f.to_dict() for f in F], "corrections": proposals,
            "inspections": [r.to_dict() for r in mgr.records], "inspection_summary": mgr.summary(),
            "client_stats": dict(getattr(self.client, "stats", {})),
            "timings_s": timings, "errors": errors, "catalog_errors": self.catalog.errors,
        }

    def _write(self, report, out, name, applied, base_corrections) -> dict:
        from ..corrections.correction_schemas import merge_fragments
        from ..reporting.html_report import write_html
        paths = {"dir": out, "report_json": os.path.join(out, "report.json"),
                 "report_html": os.path.join(out, "report.html"),
                 "corrections_layer2": os.path.join(out, "layer3.corrections.json"),
                 "corrections_full": os.path.join(out, f"{name}.corrected.corrections.json"),
                 "history": os.path.join(out, "correction_history.jsonl")}
        with open(paths["corrections_layer2"], "w", encoding="utf-8") as fh:
            json.dump(applied or {}, fh, indent=1)
        # complete corrections (the user's own + Layer 3's): for --corrections or the web app's "Load corrections"
        with open(paths["corrections_full"], "w", encoding="utf-8") as fh:
            json.dump(merge_fragments(base_corrections or {}, [applied] if applied else []), fh, indent=1)
        write_html(report, paths["report_html"])
        return paths


# ---------------------------------------------------------------------- manual approval
def approve(report_path: str, correction_ids: list[str], cfg: Layer3Config | None = None, out_dir: str | None = None,
            progress=None, sympoint_url: str | None = None) -> dict:
    """Mode 3: apply the corrections a person approved, with full validation, on a fresh Layer 2 run.

    Writes ``layer3.corrections.json`` (only the approved, applied changes) and
    ``<drawing>.corrected.corrections.json`` (base + approved: ready for ``--corrections`` or the web app)."""
    cfg = cfg or Layer3Config()
    with open(report_path, encoding="utf-8") as fh:
        rep = json.load(fh)
    if rep.get("format") != REPORT_FORMAT:
        raise ValueError(f"{report_path} is not a Layer 3 inspection report")
    pipe, st = run_layer2(rep["input_file"], rep.get("method", "rules"), rep.get("base_corrections"),
                          rep.get("layer2_config") or None, sympoint_url=sympoint_url, progress=progress)
    view = PlanView(st, pipe)
    det = DiscrepancyDetector(view, cfg)
    det.run()
    out = out_dir or os.path.dirname(report_path)
    hist = CorrectionHistory(os.path.join(out, "correction_history.jsonl"))
    ex = CorrectionExecutor(pipe, st, CorrectionValidator(view, det, cfg), hist, cfg["corrections"]["trial_rerun"])
    by_id = {p["correction_id"]: p for p in rep["corrections"]}
    results = []
    for cid in correction_ids:
        p = by_id.get(cid)
        if p is None:
            results.append({"correction_id": cid, "status": "unknown id"})
            continue
        hist.record("approved", p)
        ok = ex.apply(p)
        results.append({"correction_id": cid, "status": p["status"], "reason": p.get("status_reason")})
        if not ok:
            log.warning("%s not applied: %s", cid, p.get("status_reason"))
    with open(os.path.join(out, "layer3.corrections.json"), "w", encoding="utf-8") as fh:
        json.dump(ex.layer3_only(), fh, indent=1)
    full = os.path.join(out, f"{rep['drawing']}.corrected.corrections.json")
    with open(full, "w", encoding="utf-8") as fh:
        json.dump(ex.corrections(), fh, indent=1)
    from architectural_converter.pipeline.database_exporter import export_json
    export_json(ex.st.model, os.path.join(out, f"{rep['drawing']}.corrected.model.json"))
    return {"results": results, "corrections_file": full, "state": ex.st}
