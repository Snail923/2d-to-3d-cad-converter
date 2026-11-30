"""Deterministic discrepancy detection: where should the vision model look, and why?

Runs before any model call. Two sources:

1. **Layer 2's own validation issues** (unconnected endpoints, overlapping / duplicate walls,
   openings without host, overlapping openings / rooms, orphan room labels, rooms without
   access, uncertain or unsupported walls, ...) are imported, not recomputed.
2. **Checks that compare the reconstruction with the original linework**, which Layer 2 does
   not do because it cannot see what it missed:

   ``unexplained_wall_linework``  parallel line pairs at a wall thickness of the drawing that no
                                  live element explains -> possible missing wall
   ``rejected_wall_with_support`` a REJECTED wall candidate whose faces are drawn -> possible
                                  wrongly rejected wall
   ``unexplained_door_arc``       a swing arc (door radius / sweep) next to a wall, used by no
                                  door -> possible missing door
   ``glazing_in_wall``            lines running inside a wall band with no window there ->
                                  possible missing window
   ``glazing_in_opening``         an unidentified gap with lines along the wall inside it -> a window
                                  (or sliding door) typed as a plain opening
   ``unsupported_wall_interval``  a stretch of a wall where neither face is drawn and no opening
                                  is hosted -> missing opening, or a wall bridged by mistake
   ``window_on_interior_wall``    a window in an interior / partition wall
   ``door_not_connecting``        an interior door with fewer than two rooms beside it

Every region carries the real raw-entity ids it is based on, and, where the CAD geometry
defines it exactly, a **geometric candidate** (wall axis, door chord, window interval) in model
coordinates. A region is a reason to look, not an error: the vision model and the correction
validator decide."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

# how much a code matters when choosing what to inspect first (0..1)
PRIORITY = {
    "unexplained_wall_linework": 0.9, "rejected_wall_with_support": 0.85, "unexplained_door_arc": 0.85,
    "glazing_in_wall": 0.8, "door_arc_on_non_door": 0.8, "glazing_in_opening": 0.8, "unsupported_wall_interval": 0.7, "window_on_interior_wall": 0.6,
    "door_not_connecting": 0.55, "no_access": 0.75, "missing_room": 0.8, "overlapping_rooms": 0.7,
    "duplicate_wall": 0.7, "overlapping_walls": 0.5, "unconnected_endpoint": 0.55, "no_host_wall": 0.7,
    "overlapping_openings": 0.6, "door_window_conflict": 0.65, "unidentified_opening": 0.6, "uncertain_wall": 0.5,
    "unsupported_wall": 0.6, "implausible_thickness": 0.45, "implausible_width": 0.5, "small_gap_closed": 0.4,
    "missing_boundary_hypothesis": 0.65, "weak_boundary_support": 0.5, "outside_wall": 0.6, "invalid_polygon": 0.8,
}
CATEGORY = {"wall": "wall", "opening": "opening", "room": "room"}
SKIP_IMPORT = {"fragmented_linework", "duplicate_entities", "ingestion_warning", "wall_crossing", "unknown_thickness",
               "rejected_region", "small_room"}


@dataclass
class SuspiciousRegion:
    id: str
    code: str
    category: str                    # wall | door | window | opening | room | consistency
    bbox: tuple                      # model metres
    priority: float
    description: str
    source: str                      # layer2_validation | layer3_geometry
    element_ids: list = field(default_factory=list)
    raw_ids: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    candidate: dict | None = None    # exact geometry derived from the CAD, model metres
    severity: str = "warning"

    @property
    def center(self):
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = [round(v, 4) for v in self.bbox]
        return d


def _bb(geom, pad=0.0):
    x0, y0, x1, y1 = geom.bounds
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


NOT_WALL_LAYERS = {"grid", "annotation", "dimension", "furniture", "hatch", "stair", "area", "ignore", "door", "window"}
NOT_WALL_ROLES = {"furniture", "door", "window", "symbol"}


class DiscrepancyDetector:
    def __init__(self, view, cfg):
        self.v = view
        self.c = cfg["discrepancy"]
        self.regions: list[SuspiciousRegion] = []
        self.missing_lines: list[LineString] = []      # for the overlay (red)
        self.conflict_ids: set[str] = set()
        self.uncertain_ids: set[str] = set()
        self._n = 0

    def _add(self, code, category, bbox, desc, source, **kw) -> SuspiciousRegion:
        self._n += 1
        r = SuspiciousRegion(id=f"region_{self._n:04d}", code=code, category=category, bbox=tuple(map(float, bbox)),
                             priority=PRIORITY.get(code, 0.4), description=desc, source=source, **kw)
        self.regions.append(r)
        return r

    # ------------------------------------------------------------------ run
    def run(self) -> list[SuspiciousRegion]:
        v = self.v
        live = [e for e in v.elements.values() if e.live and e.category not in ("room", "hypothesis_room")]
        self._explained = unary_union([e.geometry for e in live]).buffer(self.c["explained_buffer_m"]) if live else None
        self._segs = [s for s in v.segments if s.role not in ("text", "dimension")]
        self._lines = [LineString([tuple(s.p0), tuple(s.p1)]) for s in self._segs]
        self._stree = STRtree(self._lines) if self._lines else None
        steps = [self._import_layer2, self._unexplained_linework, self._rejected_walls, self._door_arcs,
                 self._glazing, self._glazing_in_openings, self._unsupported_intervals, self._consistency]
        self.log = {}
        for step in steps:
            try:
                n0 = len(self.regions)
                step()
                self.log[step.__name__.strip("_")] = len(self.regions) - n0
            except Exception as e:  # noqa: BLE001  (one failing check must not stop the others)
                self.log[step.__name__.strip("_")] = f"error: {type(e).__name__}: {e}"
        for e in v.elements.values():
            if e.live and e.status == "NEEDS_REVIEW":
                self.uncertain_ids.add(e.id)
            if e.category in ("hypothesis_wall", "hypothesis_room"):
                self.conflict_ids.add(e.id)
        self.regions.sort(key=lambda r: -r.priority)
        self.regions = self.regions[: self.c["max_regions"]]
        return self.regions

    # ------------------------------------------------------------------ 1. Layer 2 issues
    def _import_layer2(self):
        if not self.c.get("import_layer2_issues", True):
            return
        v = self.v
        for i in v.issues:
            code = i["code"]
            if code in SKIP_IMPORT:
                continue
            ids = [i["entity_id"]] if i.get("entity_id") else []
            e = v.elements.get(ids[0]) if ids else None
            if e is not None:
                bbox = _bb(e.geometry, 0.3)
            elif i.get("location"):
                x, y = i["location"]
                bbox = (x - 1.0, y - 1.0, x + 1.0, y + 1.0)
            else:
                continue
            cat = CATEGORY.get(i["category"], i["category"])
            if e is not None and e.category in ("door", "window", "opening"):
                cat = e.category
            # other elements named in the description (e.g. the partner of an overlap)
            for tok in i["description"].replace(",", " ").replace(".", " ").split():
                if tok in v.elements and tok not in ids:
                    ids.append(tok)
            if code in ("duplicate_wall", "overlapping_walls", "overlapping_openings", "overlapping_rooms",
                        "door_window_conflict"):
                self.conflict_ids.update(ids)
            self._add(code, cat, bbox, i["description"], "layer2_validation", element_ids=ids,
                      raw_ids=[s["id"] for s in i.get("source_entities", [])],
                      evidence=[f"Layer 2 validation: {i['description']}", f"suggestion: {i['suggestion']}"],
                      severity=i["severity"])

    # ------------------------------------------------------------------ 2. unexplained wall pairs
    def _unexplained_linework(self):
        """Parallel pairs at a thickness class of the drawing, outside every live element."""
        c = self.c
        if self._explained is None or not self._lines:
            return
        classes = self.v.wall_thickness_classes() or [0.1, 0.15, 0.2, 0.25, 0.3]
        tmin, tmax = min(classes) * 0.8, max(classes) * 1.2
        cand = [k for k, ln in enumerate(self._lines)
                if ln.length >= c["unexplained_min_length_m"] and self._segs[k].role in ("linework", "wall")
                and self.wall_capable(self._segs[k].raw_id) and not self._explained.contains(ln)]
        if not cand:
            return
        lone = []
        for k in cand:
            g = self._lines[k].difference(self._explained)
            for part in getattr(g, "geoms", [g]):
                if part.geom_type == "LineString" and part.length >= c["unexplained_min_length_m"]:
                    lone.append((k, part))
        tree = STRtree([g for _, g in lone]) if lone else None
        used: set[int] = set()
        for a_i, (k, ga) in enumerate(lone):
            if a_i in used:
                continue
            la = self._lines[k]
            ua = np.subtract(la.coords[-1], la.coords[0]) / max(la.length, 1e-9)
            best = None
            for b_i in tree.query(ga.buffer(tmax)):
                b_i = int(b_i)
                if b_i == a_i or b_i in used:
                    continue
                kb, gb = lone[b_i]
                lb = self._lines[kb]
                ub = np.subtract(lb.coords[-1], lb.coords[0]) / max(lb.length, 1e-9)
                if abs(float(np.dot(ua, ub))) < math.cos(math.radians(3)):
                    continue
                d = ga.distance(gb)
                mid_d = lb.distance(Point(ga.interpolate(0.5, normalized=True)))
                if not (tmin <= mid_d <= tmax) or d > tmax:
                    continue
                # overlap along the direction
                sa = sorted(float(np.dot(p, ua)) for p in ga.coords)
                sb = sorted(float(np.dot(p, ua)) for p in gb.coords)
                ov = min(sa[-1], sb[-1]) - max(sa[0], sb[0])
                if ov < max(0.5, 3 * mid_d) or (best and ov <= best[0]):
                    continue
                best = (ov, b_i, kb, gb, mid_d, sa, sb)
            if best is None:
                continue
            ov, b_i, kb, gb, t, sa, sb = best
            used.update((a_i, b_i))
            n = np.array([-ua[1], ua[0]])
            ca, cb = float(np.dot(ga.coords[0], n)), float(np.dot(gb.coords[0], n))
            cmid = (ca + cb) / 2
            s0, s1 = max(sa[0], sb[0]), min(sa[-1], sb[-1])
            p0 = tuple(ua * s0 + n * cmid)
            p1 = tuple(ua * s1 + n * cmid)
            axis = LineString([p0, p1])
            self.missing_lines += [ga, gb]
            raws = sorted({self._segs[k].raw_id, self._segs[kb].raw_id})
            furn = self.furniture_share(raws)
            self._add("unexplained_wall_linework", "wall", _bb(axis, max(1.0, t * 3)),
                      f"Two parallel lines {t:.2f} m apart (a wall thickness of this drawing), {ov:.2f} m long, are "
                      "not explained by any reconstructed element.", "layer3_geometry", raw_ids=raws,
                      evidence=[f"parallel pair, offset {t:.3f} m, overlap {ov:.2f} m",
                                f"thickness classes of the drawing: {classes[:6]}"],
                      candidate={"kind": "wall", "start": [round(float(p0[0]), 4), round(float(p0[1]), 4)],
                                 "end": [round(float(p1[0]), 4), round(float(p1[1]), 4)], "thickness": round(float(t), 4),
                                 "support": 0.3 if furn >= 0.5 else 1.0})

    def wall_capable(self, raw_id: str) -> bool:
        """False for linework the drawing itself marks as something else: a layer whose primary category
        (Layer 2's layer semantics) is grid / annotation / furniture / ..., or a furniture / door / window block."""
        ctx = self.v.st.ctx
        r = self.v.drawing.raw_entities.get(raw_id)
        if r is None:
            return True
        lp = ctx.layers.get(r.layer)
        if lp is not None and getattr(lp, "primary", None) in NOT_WALL_LAYERS:
            return False
        return not any(ctx.symbol_roles.get(b) in NOT_WALL_ROLES for b in r.block_path)

    def furniture_share(self, raw_ids) -> float:
        """Share of the entities on a layer the drawing's layer semantics call furniture, or in a furniture block."""
        ctx = self.v.st.ctx
        raws = [self.v.drawing.raw_entities.get(r) for r in raw_ids]
        raws = [r for r in raws if r is not None]
        if not raws:
            return 0.0
        n = 0
        for r in raws:
            lp = ctx.layers.get(r.layer)
            scores = getattr(lp, "category_scores", None) or {}
            role = ctx.symbol_roles.get(r.block_path[0]) if r.block_path else None
            if scores.get("furniture", 0.0) >= 0.5 or role == "furniture":
                n += 1
        return n / len(raws)

    # ------------------------------------------------------------------ 3. rejected walls with drawn faces
    def _rejected_walls(self):
        v = self.v
        for e in v.elements.values():
            if e.category != "wall" or e.live or e.data.get("length", 0) < 0.8 or not e.data.get("thickness"):
                continue
            reason = e.data.get("status_reason") or ""
            if any(k in reason for k in ("stair", "elevation", "duplicate view", "sheet", "roof", "furniture",
                                         "door/window", "door leaf", "column")):
                continue  # vetoed with an explicit reason: not a discrepancy
            if self._explained is not None and self._explained.buffer(0.02).contains(e.axis):
                continue  # another live element already covers it
            sup = self.face_support(e)
            if sup < 0.75:
                continue
            furn = self.furniture_share(e.source_raw_ids)
            self.missing_lines.append(e.axis)
            self._add("rejected_wall_with_support", "wall", _bb(e.geometry, 1.0),
                      f"Wall candidate {e.id} was rejected ({reason or 'low confidence'}) although both of its faces "
                      f"are drawn along {sup:.0%} of its length.", "layer3_geometry", element_ids=[e.id],
                      raw_ids=list(e.source_raw_ids)[:20],
                      evidence=[f"face support {sup:.2f}", f"Layer 2 confidence {e.confidence:.2f}"]
                      + ([f"Layer 2 rejection reason: {reason}"] if reason else [])
                      + ([f"{furn:.0%} of its lines are on furniture layers / blocks"] if furn else []),
                      candidate={"kind": "restore_wall", "element_id": e.id,
                                 "support": round(sup * (0.3 if furn >= 0.5 else 1.0), 3)})

    def face_support(self, wall, a: float | None = None, b: float | None = None, step: float = 0.1) -> float:
        """Share of the wall (or of [a, b] along it) where BOTH face lines are drawn."""
        hits, n = self._face_hits(wall, a, b, step)
        return float(np.mean([h[0] and h[1] for h in hits])) if n else 0.0

    def _face_hits(self, wall, a=None, b=None, step=0.1):
        t = wall.data.get("thickness") or 0.0
        if not t or self._stree is None or wall.data.get("kind") not in ("straight", "centerline"):
            return [], 0
        u = np.array(wall.data["u"])
        nrm = np.array([-u[1], u[0]])
        c = wall.data["c"]
        s0 = wall.data["s0"] if a is None else a
        s1 = wall.data["s1"] if b is None else b
        if s1 - s0 <= 0:
            return [], 0
        ss = np.arange(s0 + step / 2, s1, step)
        tol = max(0.015, t * 0.15)
        out = []
        for s in ss:
            hit = []
            for side in (-1, 1):
                p = Point(u * s + nrm * (c + side * t / 2))
                ok = False
                for i in self._stree.query(p.buffer(tol)):
                    ln = self._lines[int(i)]
                    if ln.distance(p) <= tol:
                        d = np.subtract(ln.coords[-1], ln.coords[0])
                        L = float(np.hypot(*d))
                        if L > 0 and abs(float(np.dot(d / L, u))) > 0.98:
                            ok = True
                            break
                hit.append(ok)
            out.append(hit)
        return out, len(out)

    # ------------------------------------------------------------------ 4. door arcs
    def _door_arcs(self):
        v = self.v
        r0, r1 = self.c["door_arc_radius_m"]
        w0, w1 = self.c["door_arc_sweep_deg"]
        used = set()
        for e in v.elements.values():
            if e.live and e.category in ("door", "opening"):
                used.update(e.source_raw_ids)
        walls = [e for e in v.elements.values() if e.live and e.category == "wall"
                 and e.data.get("kind") in ("straight", "centerline")]
        wtree = STRtree([w.axis for w in walls]) if walls else None
        for a in v.arcs:
            if a.raw_id in used or a.role in ("furniture",) or not (r0 <= a.radius <= r1):
                continue
            if not (w0 <= math.degrees(a.sweep) <= w1):
                continue
            hinge = Point(a.center)
            if wtree is None:
                continue
            ends = [a.point_at(a.start), a.point_at(a.end)]
            best = None
            for wi in wtree.query(hinge.buffer(0.5 + a.radius)):
                w = walls[int(wi)]
                t = w.data.get("thickness") or 0.1
                dh = w.axis.distance(hinge)
                if dh > t / 2 + 0.15:
                    continue
                u = np.array(w.data["u"])
                # the closed-leaf end lies along this wall from the hinge
                for q in ends:
                    dq = w.axis.distance(Point(q))
                    along = abs(float(np.dot(np.subtract(q, a.center), u)))
                    if dq <= t / 2 + 0.15 and abs(along - a.radius) < 0.25 * a.radius:
                        if best is None or dh + dq < best[0]:
                            best = (dh + dq, w, q)
            if best is None:
                continue
            _, w, q = best
            u = np.array(w.data["u"])
            nrm = np.array([-u[1], u[0]])
            c = w.data["c"]
            sh, sq = float(np.dot(a.center, u)), float(np.dot(q, u))
            p0, p1 = tuple(u * min(sh, sq) + nrm * c), tuple(u * max(sh, sq) + nrm * c)
            chord = LineString([p0, p1])
            over = [v.elements[o] for o in w.data.get("openings", []) if o in v.elements
                    and v.elements[o].live and v.elements[o].axis.distance(chord.interpolate(0.5, normalized=True)) < 0.15]
            arc_line = LineString([a.point_at(a.start + a.sweep * k / 8) for k in range(9)])
            if any(o.category == "door" for o in over):
                continue
            if over:  # a gap / window is there, but the drawing shows a door swing: re-type it
                o = over[0]
                self._add("door_arc_on_non_door", "door", _bb(arc_line, 0.8),
                          f"{o.category.capitalize()} {o.id} ({o.data.get('subtype')}) has a door swing arc "
                          f"(radius {a.radius:.2f} m) at its hinge.", "layer3_geometry", element_ids=[o.id, w.id],
                          raw_ids=[a.raw_id], evidence=[f"arc radius {a.radius:.3f} m, sweep {math.degrees(a.sweep):.1f}°",
                                                        f"chord {abs(sq - sh):.2f} m vs opening width {o.data.get('width')} m"],
                          candidate={"kind": "retype_opening", "element_id": o.id, "type": "door", "support": 0.9})
                continue
            self.missing_lines.append(arc_line)
            self._add("unexplained_door_arc", "door", _bb(arc_line, 0.8),
                      f"A swing arc (radius {a.radius:.2f} m, {math.degrees(a.sweep):.0f}°) with its hinge on wall {w.id} "
                      "is not used by any door.", "layer3_geometry", element_ids=[w.id], raw_ids=[a.raw_id],
                      evidence=[f"arc radius {a.radius:.3f} m, sweep {math.degrees(a.sweep):.1f}°, layer '{a.layer}'",
                                f"hinge {hinge.distance(w.axis):.2f} m from the axis of {w.id}"],
                      candidate={"kind": "door", "host_wall": w.id, "start": [round(float(p0[0]), 4), round(float(p0[1]), 4)],
                                 "end": [round(float(p1[0]), 4), round(float(p1[1]), 4)], "width": round(abs(sq - sh), 4),
                                 "subtype": "single_swing", "support": 0.9})

    # ------------------------------------------------------------------ 5. glazing inside wall bands
    def _glazing(self):
        v = self.v
        if self._stree is None:
            return
        for w in v.elements.values():
            if not w.live or w.category != "wall" or w.data.get("kind") != "straight":
                continue
            t = w.data.get("thickness") or 0
            if t < 0.08:
                continue
            u = np.array(w.data["u"])
            nrm = np.array([-u[1], u[0]])
            c = w.data["c"]
            inner = w.axis.buffer(t / 2 - max(0.012, t * 0.12), cap_style=2)
            own = set(w.source_raw_ids)          # e.g. the centre line of a wide polyline wall
            ivals, raws = [], []
            for i in self._stree.query(inner):
                ln = self._lines[int(i)]
                if self._segs[int(i)].raw_id in own:
                    continue
                if ln.length < 0.3 or not inner.contains(ln.interpolate(0.5, normalized=True)):
                    continue
                d = np.subtract(ln.coords[-1], ln.coords[0]) / ln.length
                if abs(float(np.dot(d, u))) < 0.99:
                    continue
                off = abs(float(np.dot(ln.coords[0], nrm)) - c)
                if off > t / 2 - 0.01:
                    continue
                s = sorted(float(np.dot(p, u)) for p in ln.coords)
                ivals.append((s[0], s[-1]))
                raws.append(self._segs[int(i)].raw_id)
            if not ivals:
                continue
            ivals.sort()
            merged = [list(ivals[0])]
            for a, b in ivals[1:]:
                if a <= merged[-1][1] + 0.05:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            hosted = [v.elements[o] for o in w.data.get("openings", []) if o in v.elements]
            for a, b in merged:
                if b - a < 0.4 or b - a > 6.0:
                    continue
                seg = LineString([tuple(u * a + nrm * c), tuple(u * b + nrm * c)])
                if any(o.axis.distance(seg) < 0.05 and o.axis.length > 0.3 * seg.length for o in hosted):
                    continue
                cls = w.data.get("classification") or ""
                self.missing_lines.append(seg)
                self._add("glazing_in_wall", "window", _bb(seg, 1.0),
                          f"Lines run inside the band of {cls or 'wall'} {w.id} over {b - a:.2f} m with no window or "
                          "opening there (glazing, or a sliding door / closet front in an interior wall).",
                          "layer3_geometry", element_ids=[w.id], raw_ids=sorted(set(raws))[:20],
                          evidence=[f"{len(raws)} line(s) parallel to the wall strictly inside its {t:.2f} m band",
                                    f"wall classification: {cls or 'unknown'}"],
                          candidate={"kind": "window" if cls == "exterior_wall" else "opening_inside_wall",
                                     "host_wall": w.id, "start": [round(float(x), 4) for x in seg.coords[0]],
                                     "end": [round(float(x), 4) for x in seg.coords[-1]], "width": round(b - a, 4),
                                     "support": 0.8})

    def _glazing_in_openings(self):
        """An unidentified opening (a gap in a wall) with lines along the wall inside the gap: a window
        drawn as frame / glass lines in the gap (a door would have a leaf / arc, a passage nothing)."""
        v = self.v
        if self._stree is None:
            return
        for o in v.elements.values():
            if not o.live or o.category != "opening" or o.data.get("manual"):
                continue
            host = v.elements.get(o.data.get("host_wall") or "")
            if host is None or not host.data.get("thickness"):
                continue
            t = host.data["thickness"]
            u = np.array(host.data["u"])
            band = o.axis.buffer(t / 2 - max(0.01, t * 0.1), cap_style=2)
            n, raws = 0, []
            for i in self._stree.query(band):
                ln = self._lines[int(i)]
                if ln.length < 0.25 or not band.contains(ln.interpolate(0.5, normalized=True)):
                    continue
                d = np.subtract(ln.coords[-1], ln.coords[0]) / ln.length
                if abs(float(np.dot(d, u))) > 0.99 and ln.length >= 0.5 * o.axis.length:
                    n += 1
                    raws.append(self._segs[int(i)].raw_id)
            if n == 0:
                continue
            cls = host.data.get("classification") or ""
            self._add("glazing_in_opening", "window", _bb(o.geometry, 1.0),
                      f"Opening {o.id} ({o.data.get('subtype')}) in {cls or 'wall'} {host.id} has {n} line(s) running "
                      "along the wall inside the gap (frame / glass of a window, or a sliding door).", "layer3_geometry",
                      element_ids=[o.id, host.id], raw_ids=sorted(set(raws))[:20],
                      evidence=[f"{n} line(s) parallel to the wall inside the {o.axis.length:.2f} m gap",
                                f"host wall classification: {cls or 'unknown'}"],
                      candidate={"kind": "retype_opening", "element_id": o.id,
                                 "type": "window" if cls == "exterior_wall" else "sliding_or_closet",
                                 "support": 0.8 if n >= 2 else 0.6})

    # ------------------------------------------------------------------ 6. walls without drawn faces
    def _unsupported_intervals(self):
        v = self.v
        min_len = 0.6
        for w in v.elements.values():
            if not w.live or w.category != "wall" or w.data.get("manual") or w.data.get("kind") != "straight":
                continue
            hits, n = self._face_hits(w, step=0.1)
            if n < 6:
                continue
            u = np.array(w.data["u"])
            nrm = np.array([-u[1], u[0]])
            s0 = w.data["s0"]
            hosted = [v.elements[o] for o in w.data.get("openings", []) if o in v.elements]
            run = None
            for k, (h0, h1) in enumerate(hits + [[True, True]]):
                empty = not h0 and not h1
                s = s0 + 0.05 + 0.1 * k
                if empty and run is None:
                    run = s
                elif not empty and run is not None:
                    a, b = run - 0.05, s - 0.05
                    run = None
                    # ignore the ends of the wall (junction overshoot) and hosted openings
                    if b - a < min_len or a <= s0 + 0.15 or b >= w.data["s1"] - 0.15:
                        continue
                    seg = LineString([tuple(u * a + nrm * w.data["c"]), tuple(u * b + nrm * w.data["c"])])
                    if any(o.axis.distance(seg.interpolate(0.5, normalized=True)) < 0.1 for o in hosted):
                        continue
                    self._add("unsupported_wall_interval", "wall", _bb(seg, 1.0),
                              f"Over {b - a:.2f} m of wall {w.id} neither face line is drawn and no opening is hosted.",
                              "layer3_geometry", element_ids=[w.id],
                              evidence=[f"interval [{a:.2f}, {b:.2f}] m along the wall without face linework"],
                              candidate={"kind": "gap_in_wall", "host_wall": w.id,
                                         "start": [round(float(x), 4) for x in seg.coords[0]],
                                         "end": [round(float(x), 4) for x in seg.coords[-1]], "width": round(b - a, 4),
                                         "support": 0.7})

    # ------------------------------------------------------------------ 7. cross-element consistency
    def _consistency(self):
        v = self.v
        for o in v.elements.values():
            if not o.live:
                continue
            host = v.elements.get(o.data.get("host_wall") or "")
            if o.category == "window" and host is not None and host.data.get("classification") in ("interior_wall",
                                                                                                    "partition_wall"):
                self._add("window_on_interior_wall", "window", _bb(o.geometry, 1.0),
                          f"Window {o.id} is hosted by {host.data.get('classification')} {host.id}.", "layer3_geometry",
                          element_ids=[o.id, host.id], raw_ids=list(o.source_raw_ids)[:20],
                          evidence=["windows normally sit in exterior walls"])
            if o.category == "door" and host is not None and host.data.get("classification") != "exterior_wall":
                rooms = [r for r in o.data.get("rooms", []) if r in v.elements and v.elements[r].live]
                if len(rooms) < 2:
                    self._add("door_not_connecting", "door", _bb(o.geometry, 1.2),
                              f"Interior door {o.id} has {len(rooms)} room(s) beside it instead of two.",
                              "layer3_geometry", element_ids=[o.id, host.id] + rooms,
                              raw_ids=list(o.source_raw_ids)[:20],
                              evidence=[f"rooms next to the door: {rooms or 'none'}"])

    # ------------------------------------------------------------------ export
    def summary(self) -> dict:
        by: dict[str, int] = {}
        for r in self.regions:
            by[r.code] = by.get(r.code, 0) + 1
        return {"regions": len(self.regions), "by_code": dict(sorted(by.items())), "checks": self.log}


def regions_in(regions, bounds, pad: float = 0.0):
    b = box(*bounds).buffer(pad)
    return [r for r in regions if b.intersects(box(*r.bbox))]
