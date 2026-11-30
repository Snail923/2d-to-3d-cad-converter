"""Findings: one record per observed problem (or confirmation), traceable to the drawing.

The model's answer refers to tags and grid cells only. This module turns it into findings whose
``location`` is in **DXF world coordinates** (via the crop's frame) and whose ``source_entities``
are the real DXF references of the elements / regions involved, taken from Layer 1. Nothing the
model writes is used as a handle, an id or a coordinate: unknown tags and cells are refused by
``answer_problems`` (and the model is asked again) or dropped here with a note."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from shapely.geometry import box

from ..schemas import load as load_schema
from ..vision.response_parser import validate

TAG_RE = re.compile(r"^[A-Z]{1,2}\d{1,3}$")


@dataclass
class Finding:
    finding_id: str
    inspection_id: str
    inspection_type: str
    category: str
    issue_type: str
    description: str
    origin: str
    original_cad_evidence: list = field(default_factory=list)
    reconstructed_evidence: list = field(default_factory=list)
    model_evidence: list = field(default_factory=list)
    source_entities: list = field(default_factory=list)
    reconstructed_element_ids: list = field(default_factory=list)
    location: dict = field(default_factory=dict)
    confidence: float | None = None
    combined_confidence: float | None = None
    verdict: str = "not_reviewed"
    proposed_correction: dict | None = None
    explanation: str = ""
    requires_manual_review: bool = True
    images: dict = field(default_factory=dict)
    region_ids: list = field(default_factory=list)
    candidate: dict | None = None          # exact CAD geometry from a deterministic region (model m), if any
    element_type: str | None = None        # candidate checks: what the model says the linework is
    decision: str | None = None            # candidate checks: confirm | reject | uncertain

    def to_dict(self) -> dict:
        return asdict(self)


def answer_problems(answer: dict, tags, frame, kind: str, questions=None) -> list[str]:
    """Semantic checks of a model answer (used for the controlled retry)."""
    probs = []
    if kind == "chunk":
        want = set(questions or [])
        got = [str(c.get("q", "")).strip().upper() for c in answer.get("checks", [])]
        for q in got:
            if q not in want:
                probs.append(f"checks: '{q}' is not one of the questions ({', '.join(sorted(want)) or 'none'})")
        missing = sorted(want - set(got))
        if missing:
            probs.append(f"checks: answer every question; missing {', '.join(missing)}")
    elif kind != "inspection":
        return probs
    known = set(tags.id_of) if tags is not None else set()
    labels = set(frame.grid_labels()) if frame is not None and frame.grid_cells else set()
    for k, f in enumerate(answer.get("findings", [])):
        for t in f.get("target_tags", []):
            if str(t).strip().upper() not in known:
                probs.append(f"findings[{k}].target_tags: '{t}' is not a tag shown in the images "
                             f"(known: {', '.join(sorted(known)[:30]) or 'none'})")
        for c in f.get("location_cells", []):
            if str(c).strip().upper() not in labels:
                probs.append(f"findings[{k}].location_cells: '{c}' is not a grid cell of this image")
    for k, r in enumerate(answer.get("regions", []) or []):
        for c in r.get("cells", []):
            if str(c).strip().upper() not in labels:
                probs.append(f"regions[{k}].cells: '{c}' is not a grid cell")
    return probs


class FindingManager:
    def __init__(self, view):
        self.v = view
        self.findings: list[Finding] = []
        self._n = 0
        self._schema = load_schema("finding")

    def _id(self) -> str:
        self._n += 1
        return f"finding_{self._n:04d}"

    # ------------------------------------------------------------------ locations
    def location(self, model_bbox=None, precision="unknown", model_xy=None) -> dict:
        v = self.v
        if model_bbox is None and model_xy is None:
            return {"coordinate_system": "dxf_world", "x": None, "y": None, "bbox": None, "precision": "unknown",
                    "model_xy": None, "model_bbox": None}
        if model_xy is None:
            model_xy = ((model_bbox[0] + model_bbox[2]) / 2, (model_bbox[1] + model_bbox[3]) / 2)
        inv = v.dxf_tf.inverse()
        x, y = inv.apply(model_xy)
        out = {"coordinate_system": "dxf_world", "x": round(float(x), 4), "y": round(float(y), 4), "bbox": None,
               "precision": precision, "model_xy": [round(float(model_xy[0]), 4), round(float(model_xy[1]), 4)]}
        if model_bbox is not None:
            out["model_bbox"] = [round(float(v), 4) for v in model_bbox]
            P = inv.apply([[model_bbox[0], model_bbox[1]], [model_bbox[2], model_bbox[3]]])
            out["bbox"] = [round(float(min(P[:, 0])), 4), round(float(min(P[:, 1])), 4),
                           round(float(max(P[:, 0])), 4), round(float(max(P[:, 1])), 4)]
        return out

    def locate_answer(self, f: dict, cropset) -> tuple[dict, list[str], list[str]]:
        """(location, element ids, notes) for a model finding: tags -> elements, cells -> area,
        position_along -> a point on the strip's axis. Precision says which one was used."""
        notes, ids = [], []
        tags = cropset.tags
        for t in f.get("target_tags", []) or []:
            eid = tags.resolve(t)
            if eid is None:
                notes.append(f"unknown tag {t!r} ignored")
            elif eid not in ids:
                ids.append(eid)
        frame = cropset.frame
        cells = []
        for c in f.get("location_cells", []) or []:
            try:
                frame.cell_px_box(str(c))
                cells.append(str(c).strip().upper())
            except ValueError:
                notes.append(f"unknown cell {c!r} ignored")
        pos = f.get("position_along")
        if pos is not None and cropset.spec.kind == "wall_tile":
            xy = frame.to_model([float(pos) * frame.width, frame.height / 2])
            half = 0.6
            bb = (xy[0] - half, xy[1] - half, xy[0] + half, xy[1] + half)
            return self.location(bb, "image_region", (float(xy[0]), float(xy[1]))), ids, notes
        if cells:
            return self.location(frame.cells_model_bbox(cells), "grid_cell"), ids, notes
        if ids:
            b = None
            for eid in ids:
                e = self.v.elements.get(eid)
                if e is None:
                    continue
                eb = e.bbox()
                b = eb if b is None else (min(b[0], eb[0]), min(b[1], eb[1]), max(b[2], eb[2]), max(b[3], eb[3]))
            if b is not None:
                return self.location(b, "element"), ids, notes
        return self.location(frame.bounds, "image_region"), ids, notes

    # ------------------------------------------------------------------ evidence
    def source_refs(self, element_ids=(), raw_ids=(), limit: int = 25) -> list[dict]:
        raws: list[str] = list(raw_ids)
        for eid in element_ids:
            e = self.v.elements.get(eid)
            if e is not None:
                raws += [r for r in e.source_raw_ids if r not in raws]
        refs = self.v.source_refs(raws, limit)
        return [{k: r[k] for k in ("raw_id", "handle", "type", "layer", "block")} for r in refs]

    def reconstructed_evidence(self, element_ids) -> list[str]:
        out = []
        for eid in element_ids:
            e = self.v.elements.get(eid)
            if e is None:
                continue
            d = self.v.describe(e)
            out.append(", ".join(f"{k}={v}" for k, v in d.items()))
        return out

    def cad_evidence_in(self, bbox) -> list[str]:
        s = self.v.entity_summary(bbox, limit_layers=5)
        return [f"{s['entities']} original entities in the area; types {s['types']}; layers {s['layers']}"
                + (f"; blocks {s['blocks']}" if s["blocks"] else "")]

    # ------------------------------------------------------------------ creation
    def add(self, **kw) -> Finding:
        f = Finding(finding_id=self._id(), **kw)
        self.findings.append(f)
        return f

    def from_region(self, r, inspection_id: str, inspection_type: str = "deterministic") -> Finding:
        issue = {"unexplained_wall_linework": "missing_wall", "rejected_wall_with_support": "missing_wall",
                 "unexplained_door_arc": "missing_door", "door_arc_on_non_door": "wrong_opening_type",
                 "glazing_in_wall": "missing_window", "glazing_in_opening": "wrong_opening_type", "unsupported_wall_interval": "wall_gap",
                 "window_on_interior_wall": "wrong_opening_type", "duplicate_wall": "duplicate_wall",
                 "overlapping_walls": "duplicate_wall", "missing_room": "missing_room",
                 "no_access": "room_boundary_error", "unidentified_opening": "wrong_opening_type",
                 "no_host_wall": "false_opening", "door_window_conflict": "wrong_opening_type",
                 "unconnected_endpoint": "wrong_connection", "uncertain_wall": "false_wall",
                 "unsupported_wall": "false_wall", "missing_boundary_hypothesis": "missing_wall",
                 "implausible_thickness": "wrong_thickness"}.get(r.code, r.code)
        prec = "exact_cad" if r.candidate and r.candidate.get("start") else ("element" if r.element_ids else "image_region")
        return self.add(inspection_id=inspection_id, inspection_type=inspection_type, category=r.category,
                        issue_type=issue, description=r.description, origin="deterministic",
                        original_cad_evidence=list(r.evidence) + self.cad_evidence_in(r.bbox),
                        reconstructed_evidence=self.reconstructed_evidence(r.element_ids),
                        source_entities=self.source_refs(r.element_ids if not r.raw_ids else (), r.raw_ids),
                        reconstructed_element_ids=list(r.element_ids), location=self.location(r.bbox, prec),
                        verdict="not_reviewed", explanation=f"geometric check '{r.code}' ({r.source})",
                        requires_manual_review=True, region_ids=[r.id], candidate=r.candidate)

    def validate_all(self) -> list[str]:
        errs = []
        for f in self.findings:
            d = f.to_dict()
            d = {k: v for k, v in d.items() if k not in ("candidate", "element_type", "decision")}
            for e in validate(d, self._schema):
                errs.append(f"{f.finding_id}: {e}")
        return errs

    def near(self, bbox, pad: float = 0.0):
        b = box(*bbox).buffer(pad)
        out = []
        for f in self.findings:
            mb = f.location.get("model_xy")
            if mb and b.contains(box(mb[0] - 1e-6, mb[1] - 1e-6, mb[0] + 1e-6, mb[1] + 1e-6)):
                out.append(f)
        return out
