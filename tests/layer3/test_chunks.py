"""Chunk inspection: coverage, ownership of questions, skipping, compact requests, core-only findings,
merged opening questions, retries for unanswered questions, token usage."""
import os
import re

import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from architectural_converter.benchmark.generate import DEFAULT_DIR
from layer3.config import Layer3Config, deep_merge
from layer3.core.layer2_adapter import PlanView
from layer3.core.verification_pipeline import VerificationPipeline, run_layer2
from layer3.preprocessing.crop_generator import CropGenerator
from layer3.preprocessing.discrepancy_detector import DiscrepancyDetector
from layer3.preprocessing.geometry_renderer import Annotations
from layer3.vision import MockVisionClient

D02 = os.path.join(DEFAULT_DIR, "02_multi_room_residential.dxf")
D01 = os.path.join(DEFAULT_DIR, "01_residential_apartment.dxf")
NO_WINDOWS = {"runtime": {"disabled_detectors": ["window_detector"]}}
CHUNKS_ONLY = {"model": {"provider": "mock", "retry_backoff_s": 0},
               "stages": {"overview": False, "chunks": True, "rooms": False, "walls": False,
                          "doors": False, "windows": False, "consistency": False}}


def cfg(**ov):
    return Layer3Config(deep_merge(CHUNKS_ONLY, ov), use_env=False)


def qs(req):
    return re.findall(r"^(Q\d+):", req["prompt"], re.M)


@pytest.fixture(scope="module")
def no_windows():
    return run_layer2(D02, config_overrides=NO_WINDOWS)


def test_chunk_grid_covers_the_building_and_owns_each_region_once(no_windows):
    v = PlanView(no_windows[1])
    c = Layer3Config(use_env=False)
    det = DiscrepancyDetector(v, c)
    regs = det.run()
    gen = CropGenerator(v, c, Annotations())
    specs = gen.chunk_specs(regs)
    cores = [box(*s.meta["core"]) for s in specs]
    assert unary_union(cores).contains(box(*gen.building_extent(regs)).buffer(-1e-6))
    assert all(a.intersection(b).area < 1e-9 for i, a in enumerate(cores) for b in cores[i + 1:])
    for s in specs:
        x0, y0, x1, y1 = s.meta["core"]
        assert x1 - x0 == pytest.approx(5.0) and s.bounds[0] == pytest.approx(x0 - 0.8)
    from layer3.inspection.chunk_inspector import _in_core
    for r in regs:
        assert sum(_in_core(s.meta["core"], r.center) for s in specs) == 1


def test_one_compact_request_per_chunk(no_windows, tmp_path):
    pipe, st = no_windows
    m = MockVisionClient(responder=lambda req: {"checks": [{"q": q, "answer": "uncertain", "is": "other", "confidence": 0.3}
                                                           for q in qs(req)], "findings": []})
    rep = VerificationPipeline(cfg(), client=m).run(pipe, st, str(tmp_path))
    reqs = [r for r in m.requests if r["task"] == "chunk"]
    sent = [c for c in rep["chunks"] if c["state"] not in ("clean", "empty")]
    assert len(reqs) == len(sent) == rep["summary"]["chunks_inspected"] > 0
    assert any(c["state"] == "clean" for c in rep["chunks"])                    # nothing to check: not sent
    assert {r["n_images"] for r in reqs} == {2}
    assert len({r["system"] for r in reqs}) == 1                               # identical prefix: prompt cache
    assert "symbol reference" in reqs[0]["system"]
    assert {r["max_tokens"] for r in reqs} == {700}
    assert max(len(r["prompt"]) for r in reqs) < 6000
    from PIL import Image
    img = Image.open(os.path.join(rep["outputs"]["dir"], "images", f"{sent[0]['id']}.overlay.png"))
    assert img.size == (672, 672)
    # every geometric question was asked exactly once, in its chunk, and answered
    nq = sum(len(qs(r)) for r in reqs)
    assert nq == sum(c["questions"] for c in sent) > 0
    assert all(f["inspection_type"] == "chunk" for f in rep["findings"] if f["origin"] == "vision+deterministic")


def test_skip_clean_off_sends_every_non_empty_chunk(no_windows, tmp_path):
    pipe, st = no_windows
    m = MockVisionClient(responder=lambda req: {"checks": [{"q": q, "answer": "uncertain", "is": "other", "confidence": 0.3}
                                                           for q in qs(req)], "findings": []})
    rep = VerificationPipeline(cfg(chunks={"skip_clean": False}), client=m).run(pipe, st, str(tmp_path))
    assert not any(c["state"] == "clean" for c in rep["chunks"])
    assert len([r for r in m.requests if r["task"] == "chunk"]) == sum(1 for c in rep["chunks"] if c["state"] != "empty")


def test_findings_are_located_inside_their_chunk_and_merged_across_chunks(no_windows, tmp_path):
    """A long wall crosses several chunks: each chunk's finding is placed on the part inside its core, and the
    same problem reported by two chunks is one finding."""
    pipe, st = no_windows
    v = PlanView(st)
    long_wall = max((e for e in v.elements.values() if e.category == "wall" and e.live), key=lambda e: e.axis.length)
    cores = []

    def answer(req):
        t = req["task_obj"]
        tags = t.context["cropset"].tags
        out = []
        tag = tags.tag_of.get(long_wall.id)
        if tag:
            cores.append(t.context["core"])
            out.append({"issue_type": "wrong_thickness", "category": "wall", "target_tags": [tag], "location_cells": [],
                        "evidence": f"faces in {t.inspection_id}", "verdict": "possible_error", "confidence": 0.6,
                        "proposed_operation": "NONE"})
        return {"checks": [{"q": q, "answer": "uncertain", "is": "other", "confidence": 0.3} for q in qs(req)],
                "findings": out}
    rep = VerificationPipeline(cfg(chunks={"skip_clean": False}), client=MockVisionClient(responder=answer)).run(
        pipe, st, str(tmp_path))
    assert len(cores) >= 2                                          # the wall was seen by several chunks
    vis = [f for f in rep["findings"] if f["origin"] == "vision" and f["issue_type"] == "wrong_thickness"]
    assert len(vis) == 1 and len(vis[0]["model_evidence"]) == len(cores)
    x, y = vis[0]["location"]["model_xy"]
    assert any(c[0] - 1e-6 <= x <= c[2] + 1e-6 and c[1] - 1e-6 <= y <= c[3] + 1e-6 for c in cores)
    assert long_wall.geometry.buffer(0.05).contains(box(x - 1e-6, y - 1e-6, x + 1e-6, y + 1e-6))


def test_merged_question_per_opening(tmp_path):
    pipe, st = run_layer2(D01, config_overrides=NO_WINDOWS)       # gaps typed "unidentified" + glazing inside them
    m = MockVisionClient(responder=lambda req: {"checks": [{"q": q, "answer": "confirm", "is": "window", "confidence": 0.96,
                                                            "seen": "glass lines"} for q in qs(req)], "findings": []})
    rep = VerificationPipeline(cfg(), client=m).run(pipe, st, str(tmp_path))
    prompts = "\n".join(r["prompt"] for r in m.requests if r["task"] == "chunk")
    assert "What is opening" in prompts                            # one typed question for the two checks
    re_typed = [p for p in rep["corrections"] if p["operation"] == "RECLASSIFY_OPENING" and p["parameters"].get("type") == "window"]
    assert len(re_typed) >= 5
    assert not [p for p in rep["corrections"] if p["operation"] == "REMOVE_FALSE_OPENING"]


def test_unanswered_question_is_asked_again(no_windows, tmp_path):
    pipe, st = no_windows
    calls = []

    def lazy(req):
        calls.append(req["attempt"])
        q = qs(req)
        given = q[:1] if req["attempt"] == 1 else q                 # first answer forgets all but Q1
        return {"checks": [{"q": x, "answer": "uncertain", "is": "other", "confidence": 0.3} for x in given], "findings": []}
    rep = VerificationPipeline(cfg(), client=MockVisionClient(responder=lazy)).run(pipe, st, str(tmp_path))
    multi = [r for r in rep["inspections"] if r["inspection_type"] == "chunk" and r["attempts"] == 2]
    assert multi and all(r["status"] == "completed" for r in multi)
    assert any("missing" in e for r in multi for e in r["errors"])


def test_token_usage_is_logged(no_windows, tmp_path):
    pipe, st = no_windows
    m = MockVisionClient(responder=lambda req: {"checks": [{"q": q, "answer": "uncertain", "is": "other", "confidence": 0.3}
                                                           for q in qs(req)], "findings": []})
    m.usage = {"prompt_tokens": 1800, "output_tokens": 120, "thinking_chars": 0}
    log = []
    rep = VerificationPipeline(cfg(), client=m, progress=log.append).run(pipe, st, str(tmp_path))
    rec = next(r for r in rep["inspections"] if r["inspection_type"] == "chunk")
    assert rec["usage"]["prompt_tokens"] == 1800 and rec["usage"]["output_tokens"] == 120
    assert any(re.search(r"chunk_\d+: completed in [\d.]+ s · 1800 in / 120 out tokens", x) for x in log)


def test_no_think_switch(no_windows, tmp_path):
    pipe, st = no_windows
    m = MockVisionClient({"no_think": True}, responder=lambda req: {"checks": [{"q": q, "answer": "uncertain", "is": "other",
                                                                               "confidence": 0.3} for q in qs(req)], "findings": []})
    VerificationPipeline(cfg(model={"no_think": True}), client=m).run(pipe, st, str(tmp_path))
    assert all(r["prompt"].rstrip().endswith("/no_think") for r in m.requests)


def test_max_chunks_one_sends_one_request(no_windows, tmp_path):
    """A quick test run: one chunk, one request. The questions of the other chunks are not asked one by one."""
    pipe, st = no_windows
    m = MockVisionClient(responder=lambda req: {"checks": [{"q": q, "answer": "uncertain", "is": "other", "confidence": 0.3}
                                                           for q in qs(req)], "findings": []})
    c = Layer3Config({"model": {"provider": "mock", "retry_backoff_s": 0}, "chunks": {"max_chunks": 1},
                      "stages": {"overview": False}}, use_env=False)
    rep = VerificationPipeline(c, client=m).run(pipe, st, str(tmp_path))
    assert [r["task"] for r in m.requests] == ["chunk"]          # leftover stages do not ask the other chunks' questions
    assert any(ch["state"] == "over_limit" for ch in rep["chunks"])


def test_answer_wall_closes_a_gap_that_is_not_an_opening(tmp_path):
    """A gap with lines in it that the model says is just wall: the proposal is to close it, not to re-type it."""
    pipe, st = run_layer2(D01, config_overrides=NO_WINDOWS)
    m = MockVisionClient(responder=lambda req: {"checks": [{"q": q, "answer": "reject", "is": "wall", "confidence": 0.95,
                                                            "seen": "wall lines continue"} for q in qs(req)], "findings": []})
    rep = VerificationPipeline(cfg(), client=m).run(pipe, st, str(tmp_path))
    ops = {p["operation"] for p in rep["corrections"]}
    assert "REMOVE_FALSE_OPENING" in ops and "RECLASSIFY_OPENING" not in ops
    p = next(p for p in rep["corrections"] if p["operation"] == "REMOVE_FALSE_OPENING")
    assert p["layer2_corrections"] == {"status_overrides": {p["target_element_ids"][0]: "REJECTED"}}
