"""Deterministic validation of a correction, before and after a trial application.

Static checks (no re-run): coordinates finite and inside the drawing, targets exist with the
expected category and have not moved since the finding (earlier corrections can renumber or
reshape elements), wall / opening relationships, plausible sizes, no duplicate of an existing
wall, no collision with other openings, valid room polygons, and the CAD support of new geometry.

Trial checks (after ``pipeline.rerun`` with the correction): Layer 2 did not skip the edit, the
change is visible in the result (wall added / opening hosted / element rejected / re-typed), no
new validation errors, at most a few new warnings, and no room lost unless the operation is meant
to merge or remove boundaries."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Polygon, box

from .correction_schemas import OPENING_CATS, OPERATIONS


def _check(name, ok, detail=""):
    return {"name": name, "passed": bool(ok), "detail": detail}


class CorrectionValidator:
    def __init__(self, view, detector, cfg):
        self.v = view
        self.det = detector
        self.cfg = cfg
        x0, y0, x1, y1 = view.bounds
        pad = 0.1 * max(x1 - x0, y1 - y0)
        self.area = box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)

    # ------------------------------------------------------------------ static
    def static(self, p: dict, view=None) -> dict:
        v = view or self.v
        op, prm, tg = p["operation"], p["parameters"], p["target_element_ids"]
        checks = []
        if p["geometry_status"] == "needs_refinement" or not p.get("layer2_corrections"):
            checks.append(_check("geometry_defined", False, p.get("status_reason") or "no exact geometry"))
            return self._result(checks)
        # coordinates
        pts = [prm[k] for k in ("start", "end") if prm.get(k)] + list(prm.get("polygon") or [])
        finite = all(len(q) == 2 and all(math.isfinite(float(x)) for x in q) for q in pts)
        checks.append(_check("coordinates_finite", finite))
        if pts and finite:
            inside = all(self.area.contains(box(q[0] - 1e-6, q[1] - 1e-6, q[0] + 1e-6, q[1] + 1e-6)) for q in pts)
            checks.append(_check("coordinates_in_drawing", inside))
        # targets
        spec = OPERATIONS[op][1]
        for k, t in enumerate(tg):
            e = v.elements.get(t)
            if prm.get("restore_element") == t:
                checks.append(_check("target_exists", e is not None and e.category == "wall", f"{t} (rejected candidate)"))
                continue
            if op == "ADD_WALL" and e is not None and e.category == "hypothesis_wall":
                checks.append(_check("target_exists", True, f"{t} (hypothesis)"))
                continue
            if e is None:
                checks.append(_check("target_exists", False, f"{t} no longer exists (re-run the inspection)"))
                continue
            want = spec[0] if spec else None
            cat_ok = want is None or e.category == want or (want == "opening" and e.category in OPENING_CATS) \
                or (op in ("ADD_DOOR", "ADD_WINDOW") and e.category == "wall")
            checks.append(_check("target_category", cat_ok, f"{t} is {e.category}"))
            orig = (p.get("original_elements") or {}).get(t)
            if orig and orig.get("bbox"):
                moved = max(abs(a - b) for a, b in zip(orig["bbox"], e.bbox()))
                checks.append(_check("target_unchanged", moved <= 0.2, f"{t} moved {moved:.2f} m since the finding"))
            if op not in ("ADD_WALL",) and not e.live and op not in ("ADD_DOOR", "ADD_WINDOW"):
                checks.append(_check("target_live", False, f"{t} is already REJECTED"))
            if e.data.get("manual") and op in ("REMOVE_FALSE_WALL", "REMOVE_FALSE_OPENING", "RECLASSIFY_OPENING"):
                checks.append(_check("not_a_manual_decision", False, f"{t} was set by a person"))
        getattr(self, f"_{op.lower()}", lambda *a: None)(p, v, checks)
        return self._result(checks)

    @staticmethod
    def _result(checks):
        return {"passed": all(c["passed"] for c in checks), "checks": checks}

    def _add_wall(self, p, v, checks):
        prm = p["parameters"]
        if prm.get("restore_element"):
            e = v.elements.get(prm["restore_element"])
            if e is not None:
                checks.append(_check("restore_target_rejected", not e.live, f"{e.id} status {e.status}"))
                sup = self.det.face_support(e)
                checks.append(_check("cad_support", sup >= 0.6, f"both faces drawn along {sup:.0%}"))
            return
        a, b = np.array(prm["start"], float), np.array(prm["end"], float)
        L = float(np.linalg.norm(b - a))
        checks.append(_check("length_plausible", 0.3 <= L <= 60, f"{L:.2f} m"))
        t = prm.get("thickness")
        if t is not None:
            checks.append(_check("thickness_plausible", 0.03 <= float(t) <= 1.0, f"{float(t):.3f} m"))
        body = LineString([tuple(a), tuple(b)]).buffer((t or 0.1) / 2, cap_style=2)
        dup = 0.0
        for w in v.elements_in(body.bounds, categories=("wall",)):
            dup = max(dup, w.geometry.intersection(body).area / max(body.area, 1e-9))
        checks.append(_check("not_duplicate", dup < 0.5, f"{dup:.0%} of it overlaps an existing wall"))

    def _opening(self, p, v, checks, kind):
        prm = p["parameters"]
        host = v.elements.get(prm.get("host_wall") or "")
        checks.append(_check("host_wall", host is not None and host.live, prm.get("host_wall") or "none"))
        if host is None:
            return
        a, b = np.array(prm["start"], float), np.array(prm["end"], float)
        chord = LineString([tuple(a), tuple(b)])
        L = chord.length
        lo, hi = (0.5, 3.0) if kind == "door" else (0.3, 6.5)
        checks.append(_check("width_plausible", lo <= L <= hi, f"{L:.2f} m"))
        t = host.data.get("thickness") or 0.1
        d = host.axis.distance(chord.interpolate(0.5, normalized=True))
        checks.append(_check("on_host_axis", d <= t / 2 + 0.1, f"{d:.3f} m from the axis"))
        u = np.array(host.data.get("u", (1, 0)))
        ang = abs(float(np.dot((b - a) / max(L, 1e-9), u)))
        checks.append(_check("along_host", ang >= math.cos(math.radians(5)), f"cos {ang:.3f}"))
        clash = [o.id for o in v.elements_in(chord.buffer(t).bounds, categories=OPENING_CATS)
                 if o.data.get("host_wall") == host.id and o.axis.buffer(0.01).intersection(chord).length > 0.05]
        checks.append(_check("no_overlapping_opening", not clash, ", ".join(clash)))

    def _add_door(self, p, v, checks):
        self._opening(p, v, checks, "door")

    def _add_window(self, p, v, checks):
        self._opening(p, v, checks, "window")
        host = v.elements.get(p["parameters"].get("host_wall") or "")
        if host is not None and host.data.get("classification") in ("interior_wall", "partition_wall"):
            checks.append(_check("window_in_exterior_wall", False, f"{host.id} is {host.data.get('classification')}"))

    def _reconnect_wall(self, p, v, checks):
        g = p["parameters"].get("gap_m")
        checks.append(_check("small_extension", g is not None and g <= 1.5, f"{g} m"))

    def _split_wall(self, p, v, checks):
        prm = p["parameters"]
        L = float(np.linalg.norm(np.subtract(prm["end"], prm["start"])))
        checks.append(_check("cut_length_plausible", 0.3 <= L <= 4.0, f"{L:.2f} m"))

    def _room_poly(self, p, v, checks):
        try:
            poly = Polygon(p["parameters"]["polygon"])
        except (ValueError, TypeError):
            checks.append(_check("room_polygon_valid", False, "not a polygon"))
            return
        checks.append(_check("room_polygon_valid", poly.is_valid and poly.area >= 1.0, f"area {poly.area:.1f} m²"))
        if poly.is_valid:
            own = set(p["target_element_ids"])
            worst = 0.0
            for r in v.elements_in(poly.bounds, categories=("room",)):
                if r.id in own:
                    continue
                worst = max(worst, r.geometry.intersection(poly).area / max(min(r.geometry.area, poly.area), 1e-9))
            checks.append(_check("no_room_overlap", worst < 0.2, f"{worst:.0%} overlap with another room"))

    _merge_room = _room_poly
    _split_room = _room_poly
    _repair_room_boundary = _room_poly
    _reclassify_room = _room_poly

    # ------------------------------------------------------------------ after a trial re-run
    def trial(self, p: dict, before: dict, after_state, after_view) -> dict:
        checks = []
        m = after_state.model
        skipped = ((after_state.logs.get("reconstruct") or {}).get("manual_edits") or {}).get("skipped") or []
        new_skips = skipped[before.get("skipped", 0):]
        checks.append(_check("layer2_applied_it", not new_skips, "; ".join(new_skips[:3])))
        op, tg, prm = p["operation"], p["target_element_ids"], p["parameters"]
        els = after_view.elements
        if op in ("REMOVE_FALSE_WALL", "REMOVE_FALSE_OPENING"):
            e = els.get(tg[0])
            checks.append(_check("element_rejected", e is None or not e.live))
        elif op == "RECLASSIFY_OPENING":
            e = els.get(tg[0])
            want = "door" if prm["type"] == "sliding_or_closet" else prm["type"]
            checks.append(_check("element_retyped", e is not None and e.category == want,
                                 f"now {e.category if e else 'missing'}"))
        elif op == "ADD_WALL" and prm.get("restore_element"):
            e = els.get(prm["restore_element"])
            checks.append(_check("wall_restored", e is not None and e.live))
        elif op in ("ADD_WALL",):
            n0, n1 = before["manual_walls"], sum(1 for e in els.values() if e.id.startswith("manual_wall") and e.live)
            checks.append(_check("wall_added", n1 > n0, f"manual walls {n0} -> {n1}"))
        elif op in ("ADD_DOOR", "ADD_WINDOW"):
            hosted = [e for e in els.values() if e.id.startswith("manual_") and e.category in OPENING_CATS
                      and e.data.get("host_wall")]
            checks.append(_check("opening_hosted", len(hosted) > before["manual_openings"],
                                 f"hosted manual openings {before['manual_openings']} -> {len(hosted)}"))
        errs = m["validation"]["summary"].get("by_severity", {}).get("error", 0)
        warns = m["validation"]["summary"].get("by_severity", {}).get("warning", 0)
        cc = self.cfg["corrections"]
        checks.append(_check("no_new_errors", errs - before["errors"] <= cc["max_new_errors"],
                             f"errors {before['errors']} -> {errs}"))
        after_codes: dict[str, int] = {}
        for i in m["validation"]["issues"]:
            if i["severity"] in ("warning", "error"):
                after_codes[i["code"]] = after_codes.get(i["code"], 0) + 1
        new = {k: v - before.get("codes", {}).get(k, 0) for k, v in after_codes.items() if v > before.get("codes", {}).get(k, 0)}
        what = ", ".join(f"+{n} {k.replace('_', ' ')}" for k, n in sorted(new.items(), key=lambda kv: -kv[1]))
        checks.append(_check("few_new_warnings", warns - before["warnings"] <= cc["max_new_warnings"],
                             f"warnings {before['warnings']} -> {warns}" + (f": {what}" if what else "")))
        rooms = sum(1 for r in m["rooms"] if r["status"] != "REJECTED")
        may_lose = op in ("REMOVE_FALSE_WALL", "MERGE_ROOM", "SPLIT_WALL", "REPAIR_ROOM_BOUNDARY")
        lost = before["rooms"] - rooms
        checks.append(_check("rooms_kept", lost <= (1 if may_lose else 0), f"live rooms {before['rooms']} -> {rooms}"))
        return self._result(checks)

    @staticmethod
    def snapshot(state, view) -> dict:
        m = state.model
        sev = m["validation"]["summary"].get("by_severity", {})
        skipped = ((state.logs.get("reconstruct") or {}).get("manual_edits") or {}).get("skipped") or []
        codes: dict[str, int] = {}
        for i in m["validation"]["issues"]:
            if i["severity"] in ("warning", "error"):
                codes[i["code"]] = codes.get(i["code"], 0) + 1
        return {"skipped": len(skipped), "errors": sev.get("error", 0), "warnings": sev.get("warning", 0), "codes": codes,
                "rooms": sum(1 for r in m["rooms"] if r["status"] != "REJECTED"),
                "manual_walls": sum(1 for e in view.elements.values() if e.id.startswith("manual_wall") and e.live),
                "manual_openings": sum(1 for e in view.elements.values() if e.id.startswith("manual_")
                                       and e.category in OPENING_CATS and e.data.get("host_wall"))}
