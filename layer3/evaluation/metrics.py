"""Ground-truth matching for Layer 3 evaluation (benchmark drawings with exact reference geometry).

* ``ReferenceIndex``: reference walls / doors / windows in the MODEL frame of a run.
* ``correction_truth``: is a proposed correction right, wrong, or not decidable from the reference?
* ``fault_detection``: of the reference elements that Layer 2 misses (after fault injection),
  how many does Layer 3 flag (a finding nearby) and how many does it fix?
* element metrics come from the repository's benchmark (``architectural_converter.benchmark.metrics``),
  kept per category so a good wall score cannot hide a poor window score."""
from __future__ import annotations

import math

from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from architectural_converter.benchmark.metrics import evaluate, ref_to_model

KEYS = ["wall_precision", "wall_recall", "door_precision", "door_recall", "window_precision", "window_recall",
        "room_precision", "room_recall", "room_boundary_iou", "false_positive_walls", "missed_walls", "door_fp",
        "door_missed", "window_fp", "window_missed", "manual_corrections_required"]


class ReferenceIndex:
    def __init__(self, ref: dict, model: dict):
        f = ref_to_model(ref, model)
        self.walls = [(LineString([f(p) for p in (w.get("axis") or [w["start"], w["end"]])]), w["thickness"])
                      for w in ref["walls"]]
        self.wtree = STRtree([w[0] for w in self.walls])
        self.openings = []
        for kind in ("doors", "windows", "openings"):
            for o in ref.get(kind, []):
                self.openings.append({"kind": o.get("kind") or kind[:-1], "center": f(o["center"]),
                                      "chord": LineString([f(o["start"]), f(o["end"])]), "width": o.get("width")})

    def wall_along(self, line: LineString, min_share: float = 0.6) -> bool:
        if line.length <= 0:
            return False
        n = max(3, int(line.length / 0.1))
        ok = 0
        for k in range(n):
            p = line.interpolate((k + 0.5) / n, normalized=True)
            for i in self.wtree.query(p.buffer(0.6)):
                rl, rt = self.walls[int(i)]
                if rl.distance(p) <= max(0.6 * rt, 0.08) and _parallel(rl, line):
                    ok += 1
                    break
        return ok / n >= min_share

    def opening_near(self, pt, radius: float = 0.6):
        best = None
        for o in self.openings:
            d = o["chord"].distance(Point(pt))
            if d <= radius and (best is None or d < best[0]):
                best = (d, o)
        return best[1] if best else None


def _parallel(a: LineString, b: LineString, tol_deg: float = 15) -> bool:
    def ang(L):
        (x0, y0), (x1, y1) = L.coords[0], L.coords[-1]
        return math.atan2(y1 - y0, x1 - x0) % math.pi
    d = abs(ang(a) - ang(b)) % math.pi
    return min(d, math.pi - d) <= math.radians(tol_deg)


def element_line(view_or_none, e) -> LineString | None:
    return e.axis if e is not None and e.axis is not None and e.axis.geom_type == "LineString" else None


def correction_truth(p: dict, refx: ReferenceIndex, view) -> str:
    """correct | wrong | unknown, judged against the reference geometry."""
    op, prm, tg = p["operation"], p["parameters"], p["target_element_ids"]
    if op in ("ADD_WALL", "RECONNECT_WALL", "MERGE_WALL_SEGMENTS", "MOVE_WALL"):
        if prm.get("restore_element"):
            e = view.elements.get(prm["restore_element"])
            line = element_line(view, e)
        elif prm.get("start") and prm.get("end"):
            line = LineString([prm["start"], prm["end"]])
        else:
            return "unknown"
        return "correct" if line is not None and refx.wall_along(line) else "wrong"
    if op == "REMOVE_FALSE_WALL":
        e = view.elements.get(tg[0]) if tg else None
        line = element_line(view, e)
        return "unknown" if line is None else ("wrong" if refx.wall_along(line, 0.5) else "correct")
    if op in ("ADD_DOOR", "ADD_WINDOW"):
        if not prm.get("start"):
            return "unknown"
        mid = LineString([prm["start"], prm["end"]]).interpolate(0.5, normalized=True)
        o = refx.opening_near((mid.x, mid.y))
        want = "door" if op == "ADD_DOOR" else "window"
        return "correct" if o is not None and o["kind"] == want else "wrong"
    if op == "RECLASSIFY_OPENING":
        e = view.elements.get(tg[0]) if tg else None
        if e is None:
            return "unknown"
        c = e.axis.interpolate(0.5, normalized=True)
        o = refx.opening_near((c.x, c.y))
        want = {"sliding_or_closet": "door"}.get(prm["type"], prm["type"])
        if o is None:
            return "wrong"
        return "correct" if o["kind"] == want else "wrong"
    if op == "REMOVE_FALSE_OPENING":
        e = view.elements.get(tg[0]) if tg else None
        if e is None:
            return "unknown"
        c = e.axis.interpolate(0.5, normalized=True)
        return "wrong" if refx.opening_near((c.x, c.y), 0.3) is not None else "correct"
    if op == "SPLIT_WALL":
        mid = LineString([prm["start"], prm["end"]]).interpolate(0.5, normalized=True)
        return "correct" if refx.opening_near((mid.x, mid.y), 0.4) is not None else "unknown"
    return "unknown"


def missed_reference_items(model: dict, refx: ReferenceIndex) -> dict[str, list]:
    """Reference doors / windows with no detected opening of the same kind nearby, and reference walls
    not covered by any detected live wall."""
    dets = [o for o in model["openings"] if o["status"] != "REJECTED" and not o.get("is_hypothesis")]
    out = {"door": [], "window": [], "wall": []}
    for o in refx.openings:
        kind = o["kind"] if o["kind"] in ("door", "window") else None
        if kind is None:
            continue
        hit = any(d["type"] == kind and Point(d["position"]["center"]).distance(Point(o["center"])) <= max(0.5, (o["width"] or 1) / 2)
                  for d in dets)
        if not hit:
            out[kind].append(o)
    lines = []
    for w in model["walls"]:
        if w["status"] == "REJECTED" or w.get("is_hypothesis"):
            continue
        g = w["geometry"]
        lines.append(LineString([g["start"], g["end"]]) if g.get("start") else LineString(g["axis"]))
    tree = STRtree(lines) if lines else None
    for rl, rt in refx.walls:
        n = max(3, int(rl.length / 0.1))
        cov = 0
        for k in range(n):
            p = rl.interpolate((k + 0.5) / n, normalized=True)
            if tree is not None and any(lines[int(i)].distance(p) <= max(0.6 * rt, 0.08) for i in tree.query(p.buffer(0.6))):
                cov += 1
        if cov / n < 0.5:
            out["wall"].append({"line": rl, "center": (rl.interpolate(0.5, normalized=True).x,
                                                       rl.interpolate(0.5, normalized=True).y)})
    return out


def fault_detection(missed: dict, findings: list[dict], radius: float = 1.0) -> dict:
    """Share of missed reference items that have a Layer 3 finding of the right category nearby."""
    cats = {"door": ("door", "opening"), "window": ("window", "opening"), "wall": ("wall",)}
    out = {}
    for kind, items in missed.items():
        found = 0
        for it in items:
            c = Point(it["center"])
            for f in findings:
                mx = (f.get("location") or {}).get("model_xy")
                if mx and f["category"] in cats[kind] and f.get("verdict") != "intentional":
                    target = it["line"] if kind == "wall" else c
                    if target.distance(Point(mx)) <= radius:
                        found += 1
                        break
        out[kind] = {"missed_by_layer2": len(items), "flagged_by_layer3": found,
                     "detection_rate": round(found / len(items), 3) if items else None}
    return out


def scores(model: dict, ref: dict) -> dict:
    m = evaluate(model, ref)
    return {k: (round(m[k], 4) if isinstance(m.get(k), float) else m.get(k)) for k in KEYS}
