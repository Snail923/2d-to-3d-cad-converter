"""Findings -> correction proposals (geometry refined from the CAD, never from the model).

Where the coordinates of a proposal come from:

* ``exact_cad``        a deterministic candidate measured on the original linework (wall pair,
                       swing arc + host wall, glazing interval, hypothesis axis, extension to a wall)
* ``element``          the operation only names existing elements (reject, re-type, merge rooms)
* ``needs_refinement`` the model says something is wrong but no CAD geometry defines the fix
                       (e.g. "a door is missing" with no arc / gap found there): kept as a
                       manual-review item with its candidate area, never compiled or applied

Proposals for the same change are merged (evidence accumulates); contradictory proposals for one
element are all sent to manual review."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from ..inspection.base import TYPE_TO_OPENING
from .correction_schemas import OPENING_CATS, OPENING_TYPES, compile_fragment

DET_OPS = {"wall": "ADD_WALL", "restore_wall": "ADD_WALL", "door": "ADD_DOOR", "retype_opening": "RECLASSIFY_OPENING",
           "window": "ADD_WINDOW"}
NOT_AN_OPENING = ("nothing", "furniture", "wall", "annotation", "stair", "railing", "column")


class CorrectionEngine:
    def __init__(self, view, detector, confidence, regions):
        self.v = view
        self.det = detector
        self.cm = confidence
        self.regions = {r.id: r for r in regions}
        self.proposals: list[dict] = []
        self._n = 0
        self.notes: list[str] = []

    # ------------------------------------------------------------------ helpers
    def _region_candidates(self, f, kinds):
        """Exact CAD candidates of the wanted kinds: the finding's own regions first, then regions near it."""
        out = [self.regions[r].candidate for r in f.region_ids if r in self.regions and self.regions[r].candidate
               and self.regions[r].candidate.get("kind") in kinds]
        if out or not f.location.get("model_xy"):
            return out
        x, y = f.location["model_xy"]
        b = box(x - 1.0, y - 1.0, x + 1.0, y + 1.0)
        near = [r for r in self.regions.values() if r.candidate and r.candidate.get("kind") in kinds
                and b.intersects(box(*r.bbox))]
        near.sort(key=lambda r: Point(r.center).distance(Point(x, y)))
        return [r.candidate for r in near[:1]]

    def _targets(self, f, cats):
        return [e for e in f.reconstructed_element_ids if e in self.v.elements and self.v.elements[e].category in cats]

    def _support_wall_absent(self, wid) -> float:
        w = self.v.elements.get(wid)
        if w is None or not w.data.get("thickness"):
            return 0.5
        return round(1.0 - self.det.face_support(w), 3)

    def _reconnect(self, wid, f):
        """Extend the wall's free end (the one nearest the finding) along its axis to the nearest wall."""
        w = self.v.elements.get(wid)
        if w is None or w.data.get("kind") not in ("straight", "centerline"):
            return None
        u = np.array(w.data["u"])
        a, b = np.array(w.axis.coords[0]), np.array(w.axis.coords[-1])
        ref = np.array(f.location.get("model_xy") or b)
        end_is_b = np.linalg.norm(b - ref) <= np.linalg.norm(a - ref)
        p, d = (b, u) if end_is_b else (a, -u)
        reach = max(1.5, 4 * (w.data.get("thickness") or 0.2))
        ray = LineString([tuple(p + d * 0.01), tuple(p + d * reach)])
        best = None
        for o in self.v.elements_in(ray.bounds, categories=("wall",)):
            if o.id == wid:
                continue
            hit = ray.intersection(o.axis)
            if hit.is_empty:
                hit = ray.intersection(o.geometry)
                if hit.is_empty:
                    continue
            q = min((np.array(c) for g in getattr(hit, "geoms", [hit]) for c in g.coords),
                    key=lambda c: float(np.linalg.norm(c - p)))
            dist = float(np.linalg.norm(q - p))
            # reach the other wall's axis (a T / L junction), so the bodies overlap
            if best is None or dist < best[0]:
                best = (dist, o)
        if best is None:
            return None
        dist, o = best
        cand = ray.intersection(o.axis)
        if cand.is_empty:
            return None
        q = np.array(cand.coords[0]) if cand.geom_type == "Point" else np.array(cand.interpolate(0).coords[0])
        new_a, new_b = (a, q) if end_is_b else (q, b)
        return {"start": [float(new_a[0]), float(new_a[1])], "end": [float(new_b[0]), float(new_b[1])],
                "gap_m": round(dist, 3), "meets": o.id, "support": 0.7}

    def _merge_walls(self, ids):
        a, b = (self.v.elements[i] for i in ids)
        if a.data.get("kind") != "straight" or b.data.get("kind") != "straight":
            return None
        ua, ub = np.array(a.data["u"]), np.array(b.data["u"])
        if abs(float(np.dot(ua, ub))) < math.cos(math.radians(2)) or abs(a.data["c"] - b.data["c"] * float(np.dot(ua, ub))) > 0.05:
            return None
        ss = [float(np.dot(p, ua)) for p in list(a.axis.coords) + list(b.axis.coords)]
        nrm = np.array([-ua[1], ua[0]])
        s0, s1 = min(ss), max(ss)
        return {"start": list(map(float, ua * s0 + nrm * a.data["c"])), "end": list(map(float, ua * s1 + nrm * a.data["c"])),
                "support": 0.6}

    # ------------------------------------------------------------------ one finding -> proposal
    def _plan(self, f) -> tuple[str | None, list, dict, str, float, str]:
        """(operation, targets, parameters, geometry_status, deterministic support, note)."""
        pc = f.proposed_correction or {}
        op = pc.get("operation")
        value = pc.get("value")
        cand = f.candidate or {}
        region = self.regions.get(f.region_ids[0]) if f.region_ids else None
        code = region.code if region is not None else None
        # deterministic-only finding (no model answer): only exact CAD candidates become suggestions
        if f.origin == "deterministic":
            kind = cand.get("kind")
            if kind == "opening_inside_wall" or kind not in DET_OPS:
                return None, [], {}, "none", 0.0, "no deterministic proposal"
            op = DET_OPS[kind]
        if op in (None, "NONE", "CONFIRM"):
            return None, [], {}, "none", 0.0, "no change proposed"
        # "by_type": decided by what the model says the linework is
        if op == "by_type":
            et = f.element_type or ""
            if code == "unsupported_wall_interval":
                if et in ("passage", "nothing", "opening"):
                    op = "SPLIT_WALL"
                elif et in ("door", "double_door", "sliding_door"):
                    op = "ADD_DOOR"
                elif et in ("window", "curtain_wall"):
                    op = "ADD_WINDOW"
                else:
                    return None, [], {}, "none", 0.0, f"wall kept ({et})"
            elif et in NOT_AN_OPENING:
                op = "REMOVE_FALSE_OPENING"
            elif et in TYPE_TO_OPENING:
                op, value = "RECLASSIFY_OPENING", TYPE_TO_OPENING[et]
            else:
                return None, [], {}, "none", 0.0, f"unclear element type {et!r}"
        support = float(cand.get("support", 0.0))
        if op == "ADD_WALL":
            if cand.get("kind") == "restore_wall":
                return op, [cand["element_id"]], {"restore_element": cand["element_id"]}, "exact_cad", support, ""
            if code == "missing_boundary_hypothesis":
                h = next((self.v.elements[e] for e in f.reconstructed_element_ids
                          if e in self.v.elements and self.v.elements[e].category == "hypothesis_wall"), None)
                if h is not None:
                    c = list(h.axis.coords)
                    return op, [h.id], {"start": list(c[0]), "end": list(c[-1]), "note": f"Layer 3: hypothesis {h.id}"}, \
                        "exact_cad", 0.5, "axis of the Layer 2 hypothesis"
            cs = [cand] if cand.get("kind") == "wall" else self._region_candidates(f, ("wall", "restore_wall"))
            if cs:
                c = cs[0]
                if c["kind"] == "restore_wall":
                    return op, [c["element_id"]], {"restore_element": c["element_id"]}, "exact_cad", c["support"], ""
                return op, [], {"start": c["start"], "end": c["end"], "thickness": c.get("thickness")}, "exact_cad", \
                    c.get("support", 0.8), ""
            return op, [], {}, "needs_refinement", 0.0, "no CAD wall pair found at the reported place"
        if op in ("ADD_DOOR", "ADD_WINDOW"):
            kinds = ("door", "window", "opening_inside_wall", "gap_in_wall")
            cs = [cand] if cand.get("kind") in kinds else self._region_candidates(f, kinds)
            if cs and cs[0].get("start"):
                c = cs[0]
                typ = "window" if op == "ADD_WINDOW" else ("opening" if f.element_type == "passage" else "door")
                return op, [c["host_wall"]] if c.get("host_wall") else [], \
                    {"start": c["start"], "end": c["end"], "host_wall": c.get("host_wall"), "type": typ,
                     "width": c.get("width")}, "exact_cad", c.get("support", 0.7), ""
            return op, self._targets(f, ("wall", "room")), {}, "needs_refinement", 0.0, \
                "no CAD symbol / gap found to place it"
        if op == "SPLIT_WALL":
            if cand.get("kind") == "gap_in_wall":
                return op, [cand["host_wall"]], {"start": cand["start"], "end": cand["end"]}, "exact_cad", \
                    cand.get("support", 0.7), ""
            return op, self._targets(f, ("wall",)), {}, "needs_refinement", 0.0, "split position not defined by CAD"
        if op == "REMOVE_FALSE_WALL":
            t = self._targets(f, ("wall",))
            return (op, t[:1], {}, "element", self._support_wall_absent(t[0]), "") if t else \
                (op, [], {}, "needs_refinement", 0.0, "no wall named")
        if op == "REMOVE_FALSE_OPENING":
            t = self._targets(f, OPENING_CATS)
            return (op, t[:1], {}, "element", 0.6, "") if t else (op, [], {}, "needs_refinement", 0.0, "no opening named")
        if op == "RECLASSIFY_OPENING":
            t = self._targets(f, OPENING_CATS)
            if cand.get("kind") == "retype_opening":
                t, value = [cand["element_id"]], value if value in OPENING_TYPES else cand.get("type")
            value = TYPE_TO_OPENING.get(value, value)
            if not t or value not in OPENING_TYPES:
                return op, t, {}, "needs_refinement", 0.0, f"target or type missing ({value!r})"
            cur = self.v.elements[t[0]]
            if (value == cur.category and value != "door") or (value == "door" and cur.category == "door"
                                                                and cur.data.get("subtype") != "sliding_or_closet"):
                return None, [], {}, "none", 0.0, "already of that type"
            return op, t[:1], {"type": value}, "element", max(support, 0.5), ""
        if op == "RECONNECT_WALL":
            t = self._targets(f, ("wall",))
            r = self._reconnect(t[0], f) if t else None
            if r:
                return op, t[:1], r, "exact_cad", r["support"], f"extended {r['gap_m']} m to {r['meets']}"
            return op, t[:1], {}, "needs_refinement", 0.0, "no wall to connect to along the axis"
        if op == "MERGE_WALL_SEGMENTS":
            t = self._targets(f, ("wall",))
            r = self._merge_walls(t[:2]) if len(t) >= 2 else None
            return (op, t[:2], r, "exact_cad", r["support"], "") if r else (op, t, {}, "needs_refinement", 0.0, "not collinear")
        if op == "RECLASSIFY_ROOM":
            t = self._targets(f, ("room",))
            if t and value:
                g = self.v.elements[t[0]].geometry
                return op, t[:1], {"polygon": [list(c) for c in g.exterior.coords], "name": str(value)}, "element", 0.5, ""
            return op, t, {}, "needs_refinement", 0.0, "room or type missing"
        if op == "MERGE_ROOM":
            t = self._targets(f, ("room",))
            if len(t) >= 2:
                u = unary_union([self.v.elements[i].geometry.buffer(0.15) for i in t[:2]]).buffer(-0.15)
                if u.geom_type == "Polygon":
                    return op, t[:2], {"polygon": [list(c) for c in u.exterior.coords],
                                       "name": self.v.elements[t[0]].data.get("name")}, "element", 0.4, ""
            return op, t, {}, "needs_refinement", 0.0, "rooms not adjacent"
        # MOVE_*, RESIZE_OPENING, SPLIT_ROOM, REPAIR_ROOM_BOUNDARY, MOVE_WALL: CAD does not define the target
        return op, f.reconstructed_element_ids[:2], {}, "needs_refinement", 0.0, "exact geometry needs a person"

    # ------------------------------------------------------------------ all findings
    def build(self, findings) -> list[dict]:
        merged: dict[tuple, dict] = {}
        for f in findings:
            if f.verdict in ("intentional",) or f.decision == "reject" and (f.proposed_correction or {}).get("operation") in (None, "NONE"):
                continue
            op, targets, params, gstat, support, note = self._plan(f)
            if op is None:
                continue
            n_obs = len(f.model_evidence)
            n_cad = len([e for e in f.original_cad_evidence if e])
            conf = self.cm.combine(None if f.origin == "deterministic" else f.confidence, support, n_obs, n_cad,
                                   f.decision)
            f.combined_confidence = conf["combined"]
            geo_key = tuple(round(float(x), 2) for k in ("start", "end") for x in (params.get(k) or []))
            key = (op, tuple(sorted(targets)), geo_key, params.get("restore_element"), params.get("type"))
            if key in merged:
                p = merged[key]
                p["source_finding_ids"].append(f.finding_id)
                p["evidence"] += [e for e in f.model_evidence + f.original_cad_evidence if e not in p["evidence"]][:6]
                if conf["combined"] > p["confidence"]["combined"]:
                    p["confidence"] = conf
                    p["decision_band"] = conf["band"]
                    p["action"] = self.cm.action(conf["band"], p["geometry_status"])
                f.proposed_correction = dict(f.proposed_correction or {}, correction_id=p["correction_id"],
                                             operation=op, geometry_status=gstat)
                continue
            self._n += 1
            p = {"correction_id": f"correction_{self._n:04d}", "operation": op, "target_element_ids": list(targets),
                 "parameters": {k: v for k, v in params.items() if v is not None}, "parameters_dxf": None,
                 "geometry_status": gstat, "source_finding_ids": [f.finding_id],
                 "evidence": (f.model_evidence + f.original_cad_evidence)[:8], "confidence": conf,
                 "decision_band": conf["band"], "action": self.cm.action(conf["band"], gstat),
                 "validation": None, "layer2_corrections": None, "status": "proposed",
                 "status_reason": note or None, "original_elements": {}}
            if f.requires_manual_review and p["action"] == "auto_eligible":
                p["action"] = "validate_then_review"
            if gstat != "needs_refinement":
                try:
                    p["layer2_corrections"] = compile_fragment(op, p["parameters"], targets)
                except ValueError as e:
                    p["geometry_status"], p["status_reason"] = "needs_refinement", str(e)
            p["parameters_dxf"] = self._to_dxf(p["parameters"])
            for t in targets:
                e = self.v.elements.get(t)
                if e is not None:
                    p["original_elements"][t] = {"category": e.category, "status": e.status, "bbox": [round(x, 4) for x in e.bbox()],
                                                 **self.v.describe(e)}
            merged[key] = p
            f.proposed_correction = dict(f.proposed_correction or {}, correction_id=p["correction_id"],
                                         operation=op, geometry_status=gstat)
        props = list(merged.values())
        # contradictions: different operations on one element -> manual review for all of them
        by_target: dict[str, list[dict]] = {}
        for p in props:
            for t in p["target_element_ids"]:
                by_target.setdefault(t, []).append(p)
        for t, ps in by_target.items():
            ops = {(p["operation"], p["parameters"].get("type")) for p in ps}
            if len(ops) > 1:
                for p in ps:
                    p["action"] = "manual_review"
                    p["status_reason"] = (p["status_reason"] or "") + f" conflicting proposals for {t}"
        self.proposals = props
        return props

    def _to_dxf(self, params: dict) -> dict:
        inv = self.v.dxf_tf.inverse()
        out = {}
        for k, val in params.items():
            if k in ("start", "end") and val:
                out[k] = [round(float(x), 4) for x in inv.apply(val)]
            elif k == "polygon" and val:
                out[k] = [[round(float(x), 4) for x in q] for q in inv.apply(val)]
        return out
