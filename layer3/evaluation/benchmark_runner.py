"""Does Layer 3 improve Layer 1 + 2? Fault-injection benchmark on drawings with exact references.

The benchmark drawings of the repository are reconstructed almost perfectly by Layer 2, so
Layer 3 is measured on *degraded* Layer 2 results with known faults:

    clean          nothing injected (measures false alarms / false corrections)
    no_windows     window detector disabled (windows missing)
    no_doors       door detector disabled (doors missing, gaps typed as unidentified openings)
    dropped_walls  20 % of the correct walls rejected (walls missing)

For each drawing x scenario:

    A  Layer 1+2 (clean)                    reference level
    B  Layer 1+2 (degraded)                 before Layer 3
    C  + Layer 3 suggestions                which missed elements Layer 3 FLAGS (detection rate)
    D  + Layer 3 corrections applied        validated corrections of band "probable" or better applied
                                            (same policy for every answer source)

Answers come from the configured local model, from nobody (``--no-vision``: deterministic checks
only), or from the reference geometry (``--oracle``: an upper bound of the pipeline, NOT a model).
Metrics are reported per element category; nothing here supports an accuracy claim beyond what
the table shows."""
from __future__ import annotations

import glob
import json
import os
import random
import time

from architectural_converter.benchmark.generate import DEFAULT_DIR

from ..config import Layer3Config
from ..core.layer2_adapter import PlanView
from ..core.verification_pipeline import VerificationPipeline, run_layer2
from ..corrections.correction_executor import CorrectionExecutor
from ..corrections.correction_history import CorrectionHistory
from ..corrections.correction_validator import CorrectionValidator
from ..preprocessing.discrepancy_detector import DiscrepancyDetector
from .metrics import ReferenceIndex, correction_truth, fault_detection, missed_reference_items, scores

SCENARIOS = {
    "clean": {},
    "no_windows": {"config": {"runtime": {"disabled_detectors": ["window_detector"]}}},
    "no_doors": {"config": {"runtime": {"disabled_detectors": ["door_detector"]}}},
    "dropped_walls": {"drop_walls": 0.2},
}


def _drop_walls(path, ref, share, seed=7):
    """Corrections that reject a share of the CORRECT live walls (simulated misses)."""
    pipe, st = run_layer2(path)
    refx = ReferenceIndex(ref, st.model)
    v = PlanView(st)
    good = [e for e in v.elements.values() if e.category == "wall" and e.live and refx.wall_along(e.axis)]
    rng = random.Random(seed)
    k = max(1, int(round(share * len(good))))
    pick = sorted(rng.sample(sorted(good, key=lambda e: e.id), min(k, len(good))), key=lambda e: e.id)
    return {"status_overrides": {e.id: "REJECTED" for e in pick}}


def run_case(path, ref, scenario, cfg_overrides, out, mode_label, use_oracle, no_vision):
    sc = SCENARIOS[scenario]
    corr = _drop_walls(path, ref, sc["drop_walls"]) if sc.get("drop_walls") else None
    t0 = time.perf_counter()
    pipe, st = run_layer2(path, "rules", corr, sc.get("config"))
    before = scores(st.model, ref)
    refx = ReferenceIndex(ref, st.model)
    missed = missed_reference_items(st.model, refx)
    view_before = PlanView(st, pipe)
    ov = dict(cfg_overrides)
    ov["mode"] = "suggest"
    if no_vision:
        ov.setdefault("model", {})["provider"] = "none"
    cfg = Layer3Config(ov, use_env=not (no_vision or use_oracle))
    client = None
    if use_oracle:
        from .oracle import OracleVisionClient
        client = OracleVisionClient(ref, st.model, view_before)
    rep = VerificationPipeline(cfg, client=client).run(pipe, st, out, name=f"{os.path.basename(path)[:-4]}__{scenario}",
                                                            layer2_config=sc.get("config"))
    st_after = rep.pop("_state")
    truths = {}
    for p in rep["corrections"]:
        truths[p["correction_id"]] = correction_truth(p, refx, view_before)
    # the same acceptance policy for every answer source: validated proposals of band "probable" or better
    # ("strong" is what auto mode applies on its own; "probable" is what a reviewer would approve after validation)
    det = DiscrepancyDetector(view_before, cfg)
    det.run()
    ex = CorrectionExecutor(pipe, st_after, CorrectionValidator(view_before, det, cfg),
                            CorrectionHistory(os.path.join(rep["outputs"]["dir"], "benchmark_history.jsonl")),
                            cfg["corrections"]["trial_rerun"])
    for p in rep["corrections"]:
        if p["status"] == "validated" and p["decision_band"] in ("strong", "probable"):
            ex.apply(p)
    st_after = ex.st
    after = scores(st_after.model, ref)
    applied = [p for p in rep["corrections"] if p["status"] == "applied"]
    validated = [p for p in rep["corrections"] if p["status"] in ("validated", "applied", "rolled_back")]
    return {
        "scenario": scenario, "mode": mode_label, "before": before, "after": after,
        "detection": fault_detection(missed, rep["findings"]),
        "corrections": {"proposed": len(rep["corrections"]), "passed_static_validation": len(validated),
                        "applied": len(applied),
                        "rolled_back": sum(1 for p in rep["corrections"] if p["status"] == "rolled_back"),
                        "rejected": sum(1 for p in rep["corrections"] if p["status"] == "rejected"),
                        "applied_correct": sum(1 for p in applied if truths[p["correction_id"]] == "correct"),
                        "applied_wrong": sum(1 for p in applied if truths[p["correction_id"]] == "wrong"),
                        "proposed_wrong": sum(1 for t in truths.values() if t == "wrong"),
                        "by_operation": _by_op(rep["corrections"], truths)},
        "findings": rep["summary"]["findings"], "manual_review_items": rep["summary"]["manual_review_items"],
        "seconds": round(time.perf_counter() - t0, 2), "report": rep["outputs"]["report_html"],
    }


def _by_op(props, truths):
    out = {}
    for p in props:
        d = out.setdefault(p["operation"], {"proposed": 0, "applied": 0, "correct": 0, "wrong": 0})
        d["proposed"] += 1
        d["applied"] += int(p["status"] == "applied")
        t = truths[p["correction_id"]]
        d["correct"] += int(t == "correct")
        d["wrong"] += int(t == "wrong")
    return out


def aggregate(results: list[dict]) -> dict:
    by: dict[str, dict] = {}
    for r in results:
        if "error" in r:
            continue
        a = by.setdefault(r["scenario"], {"cases": 0, "before": {}, "after": {}, "detection": {}, "corrections": {}})
        a["cases"] += 1
        for when in ("before", "after"):
            for k, v in r[when].items():
                if isinstance(v, (int, float)):
                    a[when][k] = a[when].get(k, 0) + v
        for kind, d in r["detection"].items():
            x = a["detection"].setdefault(kind, {"missed_by_layer2": 0, "flagged_by_layer3": 0})
            x["missed_by_layer2"] += d["missed_by_layer2"]
            x["flagged_by_layer3"] += d["flagged_by_layer3"]
        for k, v in r["corrections"].items():
            if isinstance(v, int):
                a["corrections"][k] = a["corrections"].get(k, 0) + v
    for a in by.values():
        n = a["cases"]
        for when in ("before", "after"):
            for k in list(a[when]):
                if any(s in k for s in ("precision", "recall", "iou")):
                    a[when][k] = round(a[when][k] / n, 4)
        for d in a["detection"].values():
            d["detection_rate"] = round(d["flagged_by_layer3"] / d["missed_by_layer2"], 3) if d["missed_by_layer2"] else None
        c = a["corrections"]
        c["false_correction_rate"] = round(c.get("applied_wrong", 0) / c["applied"], 3) if c.get("applied") else None
    return by


def to_markdown(agg: dict, mode: str) -> str:
    keys = ["wall_recall", "wall_precision", "door_recall", "door_precision", "window_recall", "window_precision",
            "room_recall", "room_boundary_iou", "manual_corrections_required"]
    lines = [f"Layer 3 benchmark - answers: **{mode}**; applied: validated corrections of band probable or better", "",
             "| scenario | stage | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 2)]
    for sc, a in agg.items():
        for when, label in (("before", "Layer 1+2"), ("after", "+ Layer 3 applied")):
            lines.append(f"| {sc} | {label} | " + " | ".join(str(a[when].get(k, "")) for k in keys) + " |")
    lines += ["", "| scenario | missed doors flagged | missed windows flagged | missed walls flagged | corrections applied "
              "| applied wrong | false correction rate | rolled back | rejected |", "|---|---|---|---|---|---|---|---|---|"]
    for sc, a in agg.items():
        d = a["detection"]
        cell = lambda k: f"{d[k]['flagged_by_layer3']}/{d[k]['missed_by_layer2']}" if k in d else "-"  # noqa: E731
        c = a["corrections"]
        lines.append(f"| {sc} | {cell('door')} | {cell('window')} | {cell('wall')} | {c.get('applied', 0)} | "
                     f"{c.get('applied_wrong', 0)} | {c.get('false_correction_rate')} | {c.get('rolled_back', 0)} | {c.get('rejected', 0)} |")
    return "\n".join(lines) + "\n"


def main(a) -> int:
    out = a.out
    os.makedirs(out, exist_ok=True)
    drawings = sorted(glob.glob(os.path.join(DEFAULT_DIR, "*.dxf")))
    if a.drawings:
        drawings = [d for d in drawings if os.path.basename(d)[:-4] in a.drawings or os.path.basename(d)[:2] in a.drawings]
    scenarios = a.scenarios or list(SCENARIOS)
    use_oracle, no_vision = bool(a.oracle), bool(a.no_vision)
    mode = "oracle (reference geometry; upper bound, not a model)" if use_oracle else (
        "none (deterministic checks only)" if no_vision else "configured local model")
    ov: dict = {}
    if use_oracle:   # free-form stages get no answers from the oracle: skip their rendering cost
        ov["stages"] = {"overview": False, "rooms": False, "walls": False}
    model_ov = {k: getattr(a, k) for k in ("provider", "base_url", "model") if getattr(a, k, None)}
    if model_ov:
        ov["model"] = model_ov
    results = []
    for path in drawings:
        refp = path[:-4] + ".reference.json"
        if not os.path.exists(refp):
            continue
        with open(refp, encoding="utf-8") as fh:
            ref = json.load(fh)
        for sc in scenarios:
            print(f"{os.path.basename(path)} / {sc} ...", flush=True)
            try:
                r = run_case(path, ref, sc, ov, os.path.join(out, "runs"), mode, use_oracle, no_vision)
            except Exception as e:  # noqa: BLE001
                import traceback
                r = {"scenario": sc, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
            r["drawing"] = os.path.basename(path)[:-4]
            results.append(r)
    agg = aggregate(results)
    with open(os.path.join(out, "layer3_benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump({"mode": mode, "aggregate": agg, "results": results}, fh, indent=1, default=str)
    md = to_markdown(agg, mode)
    with open(os.path.join(out, "layer3_benchmark.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    errs = [r for r in results if "error" in r]
    for r in errs:
        print(f"ERROR {r['drawing']} / {r['scenario']}: {r['error']}")
    return 1 if errs else 0
