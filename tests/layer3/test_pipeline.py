"""Layer 3 on real pipeline results (benchmark drawing 02, with injected faults). No model needed:
answers come from a scripted mock."""
import copy
import json
import os

import numpy as np
import pytest

from architectural_converter.benchmark.generate import DEFAULT_DIR
from layer3.config import Layer3Config
from layer3.core.layer2_adapter import PlanView
from layer3.core.verification_pipeline import VerificationPipeline, approve, run_layer2
from layer3.corrections.correction_engine import CorrectionEngine
from layer3.corrections.correction_executor import CorrectionExecutor
from layer3.corrections.correction_history import CorrectionHistory
from layer3.corrections.correction_validator import CorrectionValidator
from layer3.core.confidence_manager import ConfidenceManager
from layer3.preprocessing.crop_generator import CropGenerator
from layer3.preprocessing.discrepancy_detector import DiscrepancyDetector
from layer3.preprocessing.geometry_renderer import Annotations
from layer3.vision import MockVisionClient

DXF = os.path.join(DEFAULT_DIR, "02_multi_room_residential.dxf")
NO_WINDOWS = {"runtime": {"disabled_detectors": ["window_detector"]}}
NO_DOORS = {"runtime": {"disabled_detectors": ["door_detector"]}}


def cfg(**ov):
    base = {"model": {"provider": "mock", "retry_backoff_s": 0}, "limits": {"max_rooms": 2, "max_wall_tiles": 3}}
    from layer3.config import deep_merge
    return Layer3Config(deep_merge(base, ov), use_env=False)


@pytest.fixture(scope="module")
def no_windows():
    return run_layer2(DXF, config_overrides=NO_WINDOWS)


def chunk_answer(req, answer="confirm", is_="window", conf=0.97):
    import re
    qs = re.findall(r"^(Q\d+):", req["prompt"], re.M)
    return {"checks": [{"q": q, "answer": answer, "is": is_, "confidence": conf, "seen": "thin parallel lines in the wall"}
                       for q in qs], "findings": []}


def confirm_all(req):
    t = req["task"]
    if t == "chunk":
        return chunk_answer(req)
    if t in ("door", "window", "candidate"):
        return {"analysis": "a", "decision": "confirm", "element_type": "window" if t == "window" else "door",
                "observed_evidence": ["thin parallel lines in the wall", "wall faces stop"], "confidence": 0.97,
                "requires_manual_review": False, "explanation": "e"}
    return {"status": "completed", "analysis": "a", "findings": [], "regions": []}


# ---------------------------------------------------------------------- rendering / crops
def test_renders_and_wall_tiles_cover_every_wall(no_windows, tmp_path):
    pipe, st = no_windows
    v = PlanView(st)
    c = Layer3Config(use_env=False)
    det = DiscrepancyDetector(v, c)
    det.run()
    gen = CropGenerator(v, c, Annotations(det.missing_lines, det.conflict_ids, det.uncertain_ids), str(tmp_path))
    ov = gen.render(gen.overview_spec())
    assert max(ov.frame.width, ov.frame.height) == c["rendering"]["overview_px"]
    assert all(os.path.exists(p) for p in ov.paths.values())
    red = np.array(ov.images["overlay"])
    assert ((red[..., 0] > 200) & (red[..., 1] < 60) & (red[..., 2] < 60)).sum() > 50     # unexplained lines drawn red
    for w in [e for e in v.elements.values() if e.category == "wall" and e.live][:10]:
        specs = gen.wall_tile_specs(w)
        iv = [s.meta["interval_m"] for s in specs]
        assert iv[0][0] == 0 and iv[-1][1] == pytest.approx(round(w.axis.length, 3), abs=1e-3)
        for (a0, a1), (b0, b1) in zip(iv, iv[1:]):
            assert b0 < a1                                          # consecutive tiles overlap
    cs = gen.render(gen.wall_tile_specs(max((e for e in v.elements.values() if e.category == "wall" and e.live),
                                            key=lambda e: e.axis.length))[0])
    assert cs.tags.resolve("W1") == cs.spec.focus_ids[0]               # the inspected wall is always W1


# ---------------------------------------------------------------------- discrepancy detection
def test_detector_finds_the_injected_faults(no_windows):
    v = PlanView(no_windows[1])
    det = DiscrepancyDetector(v, Layer3Config(use_env=False))
    regs = det.run()
    glazing = [r for r in regs if r.code == "glazing_in_wall"]
    assert len(glazing) == 11                                           # the 11 windows of the drawing
    assert all(r.candidate and r.candidate["host_wall"] in v.elements for r in glazing)
    assert all(r.raw_ids and all(rid in v.drawing.raw_entities for rid in r.raw_ids) for r in glazing)
    pipe, st = run_layer2(DXF, config_overrides=NO_DOORS)
    det = DiscrepancyDetector(PlanView(st), Layer3Config(use_env=False))
    codes = [r.code for r in det.run()]
    assert codes.count("door_arc_on_non_door") + codes.count("unexplained_door_arc") == 12


# ---------------------------------------------------------------------- validation / execution / rollback
def _props(st, pipe, regions_filter=None):
    v = PlanView(st, pipe)
    c = Layer3Config(use_env=False)
    det = DiscrepancyDetector(v, c)
    regs = det.run()
    from layer3.core.finding_manager import FindingManager
    fm = FindingManager(v)
    for r in regs:
        if regions_filter is None or r.code in regions_filter:
            fm.from_region(r, "t")
    eng = CorrectionEngine(v, det, ConfidenceManager(c), regs)
    return v, det, c, eng.build(fm.findings)


def test_validator_rejects_bad_corrections(no_windows):
    pipe, st = no_windows
    v, det, c, props = _props(st, pipe, {"glazing_in_wall"})
    val = CorrectionValidator(v, det, c)
    good = next(p for p in props if p["operation"] == "ADD_WINDOW")
    assert val.static(good)["passed"]
    off = copy.deepcopy(good)
    off["parameters"]["start"] = [off["parameters"]["start"][0] + 3, off["parameters"]["start"][1] + 3]
    assert not val.static(off)["passed"]                                 # not along the host wall
    wide = copy.deepcopy(good)
    a, b = np.array(wide["parameters"]["start"]), np.array(wide["parameters"]["end"])
    wide["parameters"]["end"] = list(a + (b - a) * 10)
    assert any(c_["name"] == "width_plausible" and not c_["passed"] for c_ in val.static(wide)["checks"])
    wall = next(e for e in v.elements.values() if e.category == "wall" and e.live and e.data.get("thickness"))
    dup = {"operation": "ADD_WALL", "parameters": {"start": list(wall.axis.coords[0]), "end": list(wall.axis.coords[-1]),
                                                   "thickness": wall.data["thickness"]},
           "target_element_ids": [], "geometry_status": "exact_cad", "layer2_corrections": {"added_walls": [{}]}}
    assert any(c_["name"] == "not_duplicate" and not c_["passed"] for c_ in val.static(dup)["checks"])
    gone = {"operation": "REMOVE_FALSE_WALL", "parameters": {}, "target_element_ids": ["wall_9999"],
            "geometry_status": "element", "layer2_corrections": {"status_overrides": {"wall_9999": "REJECTED"}}}
    assert not val.static(gone)["passed"]
    vague = {"operation": "ADD_DOOR", "parameters": {}, "target_element_ids": [], "geometry_status": "needs_refinement",
             "layer2_corrections": None, "status_reason": "no CAD symbol"}
    assert not val.static(vague)["passed"]


def test_apply_and_rollback_restore_the_exact_model(tmp_path):
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    v, det, c, props = _props(st, pipe, {"glazing_in_wall"})
    before = json.dumps(st.model["openings"], sort_keys=True, default=str)
    hist = CorrectionHistory(str(tmp_path / "h.jsonl"))
    ex = CorrectionExecutor(pipe, st, CorrectionValidator(v, det, c), hist)
    win = [p for p in props if p["operation"] == "ADD_WINDOW"][:2]
    assert all(ex.apply(p) for p in win), [p["status_reason"] for p in win]
    assert sum(1 for o in ex.st.model["openings"] if o["id"].startswith("manual_window")) == 2
    assert ex.layer3_only()["added_openings"][0]["type"] == "window"
    assert ex.rollback(win[0]["correction_id"], win[0]) and ex.rollback(win[1]["correction_id"], win[1])
    assert json.dumps(ex.st.model["openings"], sort_keys=True, default=str) == before
    events = [e["event"] for e in CorrectionHistory.load(str(tmp_path / "h.jsonl"))]
    assert events == ["applied", "applied", "rolled_back", "rolled_back"]


def test_failed_trial_is_rolled_back(tmp_path):
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    v, det, c, props = _props(st, pipe, {"glazing_in_wall"})
    val = CorrectionValidator(v, det, c)
    val.trial = lambda *a: {"passed": False, "checks": [{"name": "forced", "passed": False, "detail": "test"}]}
    ex = CorrectionExecutor(pipe, st, val, CorrectionHistory(str(tmp_path / "h.jsonl")))
    p = next(p for p in props if p["operation"] == "ADD_WINDOW")
    assert not ex.apply(p) and p["status"] == "rolled_back" and "forced" in p["status_reason"]
    assert not any(o["id"].startswith("manual_window") for o in ex.st.model["openings"])


# ---------------------------------------------------------------------- full pipeline
def test_full_pipeline_auto_mode_with_mock_model(tmp_path):
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    rep = VerificationPipeline(cfg(mode="auto"), client=MockVisionClient(responder=confirm_all)).run(pipe, st, str(tmp_path))
    s = rep["summary"]
    assert rep["vision_used"] and not rep["errors"] and rep["schema_problems"] == []
    assert s["corrections_applied"] >= 10                       # the missing windows were re-added and hosted
    windows = [o for o in rep["_state"].model["openings"] if o["type"] == "window" and o["status"] != "REJECTED"]
    assert len(windows) >= 10 and all(o["host_wall"] for o in windows)
    for f in rep["findings"]:
        assert f["location"]["coordinate_system"] == "dxf_world"
        known = {r.handle for r in st.drawing.raw_entities.values()}
        assert all(se["handle"] in known for se in f["source_entities"])          # only real handles
    assert os.path.exists(rep["outputs"]["report_html"])
    applied = json.load(open(rep["outputs"]["corrections_layer2"]))
    n_open = sum(1 for p in rep["corrections"] if p["status"] == "applied" and p["operation"] in ("ADD_WINDOW", "ADD_DOOR"))
    assert len(applied["added_openings"]) == n_open >= 10


def test_suggest_mode_never_changes_the_model(tmp_path):
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    before = json.dumps(st.model["openings"], sort_keys=True, default=str)
    rep = VerificationPipeline(cfg(), client=MockVisionClient(responder=confirm_all)).run(pipe, st, str(tmp_path))
    assert rep["summary"]["corrections_validated"] > 0 and rep["summary"]["corrections_applied"] == 0
    assert json.dumps(rep["_state"].model["openings"], sort_keys=True, default=str) == before


def test_failures_are_isolated_and_reported(tmp_path):
    def flaky(req):
        if req["task"] == "chunk":
            raise RuntimeError("model crashed")
        if req["task"] == "window":
            return "I am not sure what this is."                   # never valid JSON
        return confirm_all(req)
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    rep = VerificationPipeline(cfg(model={"max_retries": 1}), client=MockVisionClient(responder=flaky)).run(pipe, st, str(tmp_path))
    by = rep["inspection_summary"]
    assert by["chunk"]["failed"] == by["chunk"]["requests"] > 0
    assert all(c["state"] == "failed" for c in rep["chunks"] if c["state"] not in ("clean", "empty"))
    # the questions of failed chunks are NOT re-asked one by one (that would multiply the time of a failing model)
    assert set(by) - {"overview"} == {"chunk"}
    assert rep["summary"]["findings"] > 0 and os.path.exists(rep["outputs"]["report_html"])   # deterministic part kept
    assert os.path.exists(rep["outputs"]["report_html"])


def test_unreachable_model_gives_a_deterministic_partial_report(tmp_path):
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    rep = VerificationPipeline(cfg(), client=MockVisionClient(reachable=False)).run(pipe, st, str(tmp_path))
    assert not rep["vision_used"] and rep["summary"]["findings"] > 0
    assert all(f["origin"] == "deterministic" and f["requires_manual_review"] for f in rep["findings"])
    assert rep["summary"]["corrections_applied"] == 0
    assert all(p["confidence"]["combined"] <= 0.8 for p in rep["corrections"])


def test_cache_skips_unchanged_regions(tmp_path):
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    m1 = MockVisionClient(responder=confirm_all)
    VerificationPipeline(cfg(), client=m1).run(pipe, st, str(tmp_path))
    m2 = MockVisionClient(responder=confirm_all)
    rep = VerificationPipeline(cfg(), client=m2).run(pipe, st, str(tmp_path))
    assert len(m1.requests) > 0 and len(m2.requests) == 0
    assert all(r["cached"] for r in rep["inspections"])


def test_manual_approval_flow(tmp_path):
    pipe, st = run_layer2(DXF, config_overrides=NO_WINDOWS)
    rep = VerificationPipeline(cfg(mode="manual"), client=MockVisionClient(responder=confirm_all)).run(
        pipe, st, str(tmp_path), layer2_config=NO_WINDOWS)
    ids = [p["correction_id"] for p in rep["corrections"] if p["status"] == "validated" and p["operation"] == "ADD_WINDOW"][:3]
    assert rep["summary"]["corrections_applied"] == 0 and len(ids) == 3
    assert json.load(open(rep["outputs"]["report_json"]))["layer2_config"] == NO_WINDOWS   # approval reproduces Layer 2
    res = approve(rep["outputs"]["report_json"], ids + ["correction_9999"], cfg())
    st_ = [r["status"] for r in res["results"]]
    assert st_[:3] == ["applied"] * 3 and st_[3] == "unknown id"
    corr = json.load(open(res["corrections_file"]))
    assert len(corr["added_openings"]) == 3
