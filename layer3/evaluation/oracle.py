"""An ORACLE stand-in for the vision model, for benchmarking the pipeline (not a model result).

It answers the closed candidate questions from the benchmark's reference geometry, so it shows
the upper bound of what Layer 3's plumbing (detection -> question -> refined geometry ->
validation -> application) can achieve when every answer is right. Free-form stages (overview,
room, wall strips) get an empty answer. ``noise`` flips a share of the answers to measure how
validation copes with a wrong model."""
from __future__ import annotations

import random

from shapely.geometry import LineString

from ..vision.mock_adapter import MockVisionClient
from .metrics import ReferenceIndex

EMPTY = {"status": "completed", "analysis": "oracle: free-form stages are not simulated", "findings": [], "regions": []}


def _answer(decision, etype, conf=0.95):
    return {"analysis": "oracle (reference geometry)", "decision": decision, "element_type": etype,
            "observed_evidence": ["reference geometry", "benchmark oracle"], "confidence": conf,
            "requires_manual_review": False, "explanation": "answered from the benchmark reference"}


class OracleVisionClient(MockVisionClient):
    provider = "oracle"

    def __init__(self, ref: dict, model: dict, view, noise: float = 0.0, seed: int = 0):
        super().__init__({"model": "benchmark-oracle"}, responder=self._respond)
        self.refx = ReferenceIndex(ref, model)
        self.view = view
        self.noise = noise
        self.rng = random.Random(seed)

    def _respond(self, req):
        t = req.get("task_obj")
        if t is None or "region" not in t.context:
            return EMPTY
        a = self._judge(t.context["region"])
        if self.noise and self.rng.random() < self.noise:
            a["decision"] = {"confirm": "reject", "reject": "confirm"}.get(a["decision"], a["decision"])
        return a

    def _judge(self, r):
        v, rx = self.view, self.refx
        c = r.candidate or {}
        el = [v.elements[e] for e in r.element_ids if e in v.elements]
        if r.code in ("unexplained_wall_linework",):
            line = LineString([c["start"], c["end"]])
            return _answer("confirm", "wall") if rx.wall_along(line) else _answer("reject", "furniture")
        if r.code in ("rejected_wall_with_support", "missing_boundary_hypothesis"):
            line = el[0].axis if el else None
            ok = line is not None and rx.wall_along(line)
            return _answer("confirm" if ok else "reject", "wall" if ok else "furniture")
        if r.code in ("unexplained_door_arc", "door_arc_on_non_door", "glazing_in_wall", "unidentified_opening",
                      "door_window_conflict", "window_on_interior_wall", "no_host_wall", "door_not_connecting", "glazing_in_opening",
                      "unsupported_wall_interval"):
            if c.get("start"):
                p = LineString([c["start"], c["end"]]).interpolate(0.5, normalized=True)
            elif el:
                op = next((e for e in el if e.category in ("door", "window", "opening")), el[0])
                p = op.axis.interpolate(0.5, normalized=True)
            else:
                return _answer("uncertain", "other", 0.3)
            o = rx.opening_near((p.x, p.y))
            etype = {"door": "door", "window": "window", "opening": "passage"}.get(o["kind"], "other") if o else "nothing"
            if r.code == "unexplained_door_arc":
                return _answer("confirm" if etype == "door" else "reject", etype)
            if r.code == "door_arc_on_non_door":
                return _answer("confirm" if etype == "door" else "reject", etype)
            if r.code == "glazing_in_wall":
                return _answer("confirm" if etype == "window" else "reject", etype if etype != "door" else "sliding_door")
            if r.code == "glazing_in_opening":
                return _answer("confirm", etype) if o else _answer("reject", "nothing")
            if r.code == "unidentified_opening":
                return _answer("reject", "nothing") if o is None else _answer("confirm", etype)
            if r.code in ("door_window_conflict", "window_on_interior_wall"):
                cur = el[0].category if el else None
                return _answer("confirm" if o and o["kind"] == cur else "reject", etype)
            if r.code in ("no_host_wall", "door_not_connecting"):
                return _answer("confirm" if o else "reject", etype)
            if r.code == "unsupported_wall_interval":
                return _answer("reject", etype if o else "wall") if o else _answer("confirm", "wall")
        if r.code in ("uncertain_wall", "unsupported_wall", "implausible_thickness", "duplicate_wall", "overlapping_walls"):
            w = next((e for e in el if e.category == "wall"), None)
            if w is None:
                return _answer("uncertain", "other", 0.3)
            ok = rx.wall_along(w.axis, 0.5)
            return _answer("confirm" if ok else "reject", "wall" if ok else "furniture")
        return _answer("uncertain", "other", 0.3)
