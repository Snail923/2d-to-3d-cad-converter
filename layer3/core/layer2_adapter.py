"""Read-only adapter over the Layer 1 + Layer 2 result (``PipelineState``).

Layer 3 never imports detector or reconstruction internals: it reads this snapshot. Every
element keeps its id, status, confidence, evidence and the *source DXF entities* (raw id,
handle, layer, type, block) exactly as Layer 2 recorded them, so findings can cite real handles
and never need to invent one.

Geometry is in the model frame (metres); ``dxf_tf`` maps DXF world coordinates to it."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.strtree import STRtree

from ..preprocessing.coordinate_transform import Affine2D, dxf_to_model


@dataclass
class Element:
    id: str
    category: str                 # wall | door | window | opening | room | column | stair | hypothesis_wall | hypothesis_room
    status: str
    confidence: float
    geometry: Any                 # shapely geometry (model m): wall/room/column polygon, opening chord, ...
    axis: Any = None              # walls: centre line; openings: chord
    data: dict = field(default_factory=dict)
    source_raw_ids: list[str] = field(default_factory=list)

    @property
    def live(self) -> bool:
        return self.status != "REJECTED"

    def bbox(self):
        g = self.geometry if self.geometry is not None and not self.geometry.is_empty else self.axis
        return g.bounds


@dataclass
class Primitive:
    """One piece of original CAD linework (model metres) for rendering and evidence checks."""
    raw_id: str
    kind: str                     # line | arc | polyline | closed | hatch | text
    layer: str
    role: str
    pts: np.ndarray
    text: str | None = None
    height: float | None = None


class PlanView:
    def __init__(self, st, pipeline=None):
        self.st = st
        self.pipeline = pipeline
        d = st.drawing
        self.drawing = d
        self.units = d.units.unit if d.units else None
        self.dxf_tf: Affine2D = dxf_to_model(d.transform.scale, d.transform.offset)
        self.tol = st.ctx.tol
        b = st.building
        self.elements: dict[str, Element] = {}
        fallback_t = 0.05
        for w in b.walls.values():
            poly = w.polygon(fallback_t)
            self._add(Element(w.id, "wall", w.status.value, float(w.confidence),
                              poly if poly is not None else w.axis.buffer(fallback_t / 2), w.axis,
                              {"kind": w.kind, "thickness": w.thickness, "classification": w.classification,
                               "openings": list(w.openings), "connections": sorted(w.connections),
                               "rooms": sorted(w.rooms), "is_hypothesis": w.is_hypothesis, "level": w.level,
                               "length": round(w.length, 3), "evidence": dict(w.evidence),
                               "status_reason": w.status_reason, "manual": w.manual_status is not None,
                               "u": w.u, "c": w.c, "s0": w.s0, "s1": w.s1},
                              sorted(w.source_entities)))
        for o in b.openings.values():
            chord = LineString([o.p0, o.p1]) if o.p0 != o.p1 else Point(o.p0).buffer(0.05).exterior
            self._add(Element(o.id, o.type, o.status.value, float(o.confidence),
                              chord.buffer(max((o.depth or 0.1) / 2, 0.05), cap_style=2), chord,
                              {"subtype": o.subtype, "width": round(o.width, 3), "host_wall": o.host_wall,
                               "classification": o.classification, "rooms": list(o.rooms), "level": o.level,
                               "is_hypothesis": o.is_hypothesis, "evidence": dict(o.evidence),
                               "status_reason": o.status_reason, "manual": o.manual_status is not None,
                               "center": o.center},
                              sorted(o.source_entities)))
        for r in b.rooms.values():
            self._add(Element(r.id, "room", r.status.value, float(r.confidence), r.polygon, r.polygon.exterior
                              if r.polygon is not None else None,
                              {"name": r.name, "classification": r.classification, "area": round(r.area, 2),
                               "adjacent_rooms": sorted(r.adjacent_rooms), "connected_rooms": sorted(r.connected_rooms),
                               "bounding_walls": sorted(r.bounding_walls), "openings": sorted(r.openings),
                               "boundary_support": dict(r.boundary_support), "level": r.level,
                               "manual": r.manual_status is not None},
                              sorted(r.source_entities)))
        for c in b.columns.values():
            self._add(Element(c.id, "column", c.status.value, float(c.confidence), c.polygon, None,
                              {"level": c.level}, sorted(c.source_entities)))
        for s_ in b.stairs.values():
            self._add(Element(s_.id, "stair", s_.status.value, float(s_.confidence), s_.polygon, None,
                              {"level": s_.level}, sorted(s_.source_entities)))
        for h in b.hypotheses.values():
            self._add(Element(h.id, "hypothesis_wall", h.status.value, float(h.confidence), h.axis.buffer(0.05), h.axis,
                              {"reason": h.status_reason}, sorted(h.source_entities)))
        for r in b.room_hypotheses.values():
            self._add(Element(r.id, "hypothesis_room", r.status.value, float(r.confidence), r.polygon, None,
                              {"hypothesis_walls": list(r.hypothesis_walls)}, []))
        self.labels = [{"id": lb.id, "raw_id": lb.raw_id, "text": lb.text, "category": lb.category,
                        "room_type": lb.room_type, "position": tuple(lb.position)} for lb in b.labels]
        self.issues = [i.to_dict() for i in st.report.issues] if st.report else []
        self.thickness_clusters = list(st.ctx.thickness_clusters or [])
        self.arcs = list(st.ctx.arcs)
        self.segments = [s for s in st.segments if s.dup_of is None]
        self.primitives = self._primitives()
        self.bounds = self._bounds()
        self._etree = None

    # ------------------------------------------------------------------ construction
    def _add(self, e: Element) -> None:
        if e.geometry is not None and not e.geometry.is_empty:
            self.elements[e.id] = e

    def _primitives(self) -> list[Primitive]:
        out = []
        for g in self.drawing.entities:
            if not g.valid or g.points is None:
                continue
            pts = np.asarray(g.points, dtype=float)
            if g.kind in ("polyline", "mline"):
                continue  # children (lines / arcs) are drawn
            if g.kind in ("line", "arc", "curve"):
                out.append(Primitive(g.raw_id, "line" if g.kind == "line" else "arc", g.layer, g.role, pts))
            elif g.kind in ("circle", "polygon"):
                out.append(Primitive(g.raw_id, "closed", g.layer, g.role, np.vstack([pts, pts[:1]])))
            elif g.kind == "hatch":
                for lp in g.data.get("loops", [])[:20]:
                    lp = np.asarray(lp, dtype=float)
                    if len(lp) >= 3:
                        out.append(Primitive(g.raw_id, "hatch", g.layer, g.role, np.vstack([lp, lp[:1]])))
            elif g.kind == "text":
                out.append(Primitive(g.raw_id, "text", g.layer, g.role, pts[:1], str(g.data.get("text", ""))[:80],
                                     float(g.data.get("height", 0.2) or 0.2)))
        self._ptree = STRtree([LineString(p.pts) if len(p.pts) > 1 else Point(p.pts[0]) for p in out]) if out else None
        return out

    def _bounds(self):
        live = [e.bbox() for e in self.elements.values() if e.live and e.category == "wall"]
        pts = [p.pts for p in self.primitives if p.kind != "text"]
        if pts:
            P = np.vstack(pts)
            lo, hi = np.percentile(P, 0.5, axis=0), np.percentile(P, 99.5, axis=0)
            b = [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
        else:
            b = [0.0, 0.0, 1.0, 1.0]
        for x0, y0, x1, y1 in live:
            b = [min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)]
        pad = 0.02 * max(b[2] - b[0], b[3] - b[1], 1.0)
        return (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)

    # ------------------------------------------------------------------ queries
    def primitives_in(self, bounds) -> list[Primitive]:
        if self._ptree is None:
            return []
        return [self.primitives[int(i)] for i in self._ptree.query(box(*bounds))]

    def elements_in(self, bounds, categories=None, live_only=True) -> list[Element]:
        if self._etree is None:
            self._eids = list(self.elements)
            self._etree = STRtree([self.elements[k].geometry for k in self._eids])
        out = []
        for i in self._etree.query(box(*bounds)):
            e = self.elements[self._eids[int(i)]]
            if live_only and not e.live:
                continue
            if categories and e.category not in categories:
                continue
            out.append(e)
        return out

    def by_category(self, *cats, live_only=True) -> list[Element]:
        return [e for e in self.elements.values() if e.category in cats and (e.live or not live_only)]

    def source_refs(self, raw_ids, limit: int = 30) -> list[dict]:
        """Real DXF references (handle, type, layer, block) for raw entity ids."""
        out = []
        for rid in list(raw_ids)[:limit]:
            r = self.drawing.raw_entities.get(rid)
            if r is not None:
                out.append({"raw_id": rid, "handle": r.handle, "type": r.dxftype, "layer": r.layer,
                            "block": r.block_name})
        return out

    def known_handles(self) -> set[str]:
        return {r.handle for r in self.drawing.raw_entities.values() if r.handle}

    def entity_summary(self, bounds, limit_layers: int = 8) -> dict:
        """Counts of original entities in an area (types, layers, block names): context for prompts."""
        prims = self.primitives_in(bounds)
        types: dict[str, int] = {}
        layers: dict[str, int] = {}
        blocks: dict[str, int] = {}
        for p in prims:
            r = self.drawing.raw_entities.get(p.raw_id)
            t = r.dxftype if r else p.kind
            types[t] = types.get(t, 0) + 1
            layers[p.layer] = layers.get(p.layer, 0) + 1
            if r is not None and r.block_name:
                blocks[r.block_name] = blocks.get(r.block_name, 0) + 1
        top = lambda d: dict(sorted(d.items(), key=lambda kv: -kv[1])[:limit_layers])  # noqa: E731
        return {"entities": len(prims), "types": top(types), "layers": top(layers), "blocks": top(blocks)}

    def wall_thickness_classes(self) -> list[float]:
        out = []
        for c in self.thickness_clusters:
            if c.get("significant") is False:
                continue
            t = c.get("thickness") or c.get("center") or c.get("value")
            if t:
                out.append(round(float(t), 3))
        return out

    def describe(self, e: Element) -> dict:
        """Compact, model-facing description of an element (no geometry dumps)."""
        d = {"id": e.id, "category": e.category, "status": e.status, "confidence": round(e.confidence, 2)}
        keep = ("subtype", "width", "host_wall", "thickness", "classification", "length", "name", "area", "kind")
        d.update({k: v for k, v in e.data.items() if k in keep and v is not None})
        return d

    def model_dict(self) -> dict:
        return self.st.model


def angle_of(line: LineString) -> float:
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    return math.atan2(y1 - y0, x1 - x0) % math.pi
