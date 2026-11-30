"""Layer 3 command line.

    python -m layer3 check-model                               # what the configured local server / model can do
    python -m layer3 run plan.dxf -o out/                      # suggestion-only inspection (default)
    python -m layer3 run plan.dxf --method sympoint --mode auto
    python -m layer3 approve out/plan.layer3/report.json --ids correction_0003,correction_0007
    python -m layer3 benchmark -o out/bench                    # does Layer 3 improve Layer 1+2? (fault injection)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys


def _cfg(a):
    from .config import Layer3Config
    ov: dict = {"model": {}}
    for k, dest in (("provider", "provider"), ("base_url", "base_url"), ("model", "model")):
        v = getattr(a, k, None)
        if v:
            ov["model"][dest] = v
    if getattr(a, "probe", False):
        ov["model"]["probe_vision"] = True
    if getattr(a, "no_vision", False):
        ov["model"]["provider"] = "none"
    if getattr(a, "mode", None):
        ov["mode"] = a.mode
    if getattr(a, "all_walls", False):
        ov.setdefault("limits", {})["inspect_all_walls"] = True
    for k in ("max_rooms", "max_wall_tiles"):
        if getattr(a, k, None) is not None:
            ov.setdefault("limits", {})[k] = getattr(a, k)
    if getattr(a, "no_cache", False):
        ov["cache"] = {"enabled": False}
    return Layer3Config(ov, local_path=getattr(a, "config", None))


def cmd_check(a):
    from .vision import create_client
    cfg = _cfg(a)
    caps = create_client(cfg).check_capabilities()
    print(json.dumps(caps.to_dict(), indent=1))
    return 0 if caps.usable else 1


def cmd_run(a):
    from .core.verification_pipeline import VerificationPipeline, run_layer2
    cfg = _cfg(a)
    corr = None
    if a.corrections:
        with open(a.corrections, encoding="utf-8") as fh:
            corr = json.load(fh)
    say = (lambda m: print(m, file=sys.stderr)) if not a.quiet else None
    pipe, st = run_layer2(a.input, a.method, corr, sympoint_url=a.sympoint_url, progress=say)
    rep = VerificationPipeline(cfg, progress=say).run(pipe, st, a.out)
    s = rep["summary"]
    print(f"vision model used: {rep['vision_used']}  findings: {s['findings']}  corrections: {s['corrections_proposed']} "
          f"proposed, {s['corrections_validated']} validated, {s['corrections_applied']} applied, "
          f"{s['corrections_rejected']} rejected  manual review: {s['manual_review_items']}")
    if rep["errors"]:
        print("stages with errors: " + "; ".join(rep["errors"]), file=sys.stderr)
    print(f"report: {rep['outputs']['report_html']}")
    return 0


def cmd_approve(a):
    from .core.verification_pipeline import approve
    ids = [x for x in (a.ids or "").split(",") if x]
    if a.approvals:
        with open(a.approvals, encoding="utf-8") as fh:
            ids += json.load(fh).get("approve", [])
    if not ids:
        print("nothing to approve (--ids or --approvals)", file=sys.stderr)
        return 2
    res = approve(a.report, ids, _cfg(a))
    for r in res["results"]:
        print(f"{r['correction_id']}: {r['status']}" + (f" ({r['reason']})" if r.get("reason") and r["status"] != "applied" else ""))
    print(f"corrections for Layer 2 (--corrections / web app): {res['corrections_file']}")
    return 0


def cmd_benchmark(a):
    from .evaluation.benchmark_runner import main as bench
    return bench(a)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="layer3", description="Layer 3: local vision-based verification and correction")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p):
        p.add_argument("--config", help="Layer 3 YAML / JSON overrides (default: ./layer3.local.yaml if present)")
        p.add_argument("--provider", choices=["lmstudio", "ollama", "openai_compatible", "mock", "none"])
        p.add_argument("--base-url")
        p.add_argument("--model")

    c = sub.add_parser("check-model", help="check the local vision model endpoint")
    model_args(c)
    c.add_argument("--probe", action="store_true", help="also send a tiny test image")

    r = sub.add_parser("run", help="inspect a floor plan")
    r.add_argument("input", help="DXF (or DWG with ODA) file")
    r.add_argument("-o", "--out", default="out")
    model_args(r)
    r.add_argument("--method", choices=["rules", "sympoint"], default="rules", help="Layer 2 approach")
    r.add_argument("--sympoint-url", help="SymPointV2 service (approach 2)")
    r.add_argument("--mode", choices=["suggest", "auto", "manual"])
    r.add_argument("--corrections", help="existing manual corrections (Layer 2 format)")
    r.add_argument("--no-vision", action="store_true", help="deterministic checks only")
    r.add_argument("--all-walls", action="store_true", help="inspect every wall, not only prioritised ones")
    r.add_argument("--max-rooms", type=int)
    r.add_argument("--max-wall-tiles", type=int)
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("-q", "--quiet", action="store_true")

    p = sub.add_parser("approve", help="apply approved corrections (manual mode) with validation")
    p.add_argument("report", help="report.json of a run")
    p.add_argument("--ids", help="comma-separated correction ids")
    p.add_argument("--approvals", help="approvals.json downloaded from the HTML report")
    p.add_argument("--config")

    b = sub.add_parser("benchmark", help="Layer 1+2 vs +Layer 3 on benchmark drawings with injected faults")
    b.add_argument("-o", "--out", default="out/layer3_benchmark")
    model_args(b)
    b.add_argument("--drawings", nargs="*", help="benchmark drawing names (default: all)")
    b.add_argument("--scenarios", nargs="*", help="fault scenarios (default: all)")
    b.add_argument("--no-vision", action="store_true")
    b.add_argument("--oracle", action="store_true",
                   help="answer candidate checks from the reference geometry (upper bound of the pipeline, NOT a model)")

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return {"check-model": cmd_check, "run": cmd_run, "approve": cmd_approve, "benchmark": cmd_benchmark}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
