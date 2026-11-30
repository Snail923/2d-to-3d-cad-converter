"""Shared inspector machinery: context, request building, answer -> findings.

Inspectors never change the model. They build ``InspectionTask``s (images + prompt + schema),
and turn validated answers into findings through the ``FindingManager``. Candidate checks ask a
*closed question* about a deterministic region; ``QUESTIONS`` defines, per region code, the
question and what each decision means, so the model's role is limited to judging what is drawn."""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field

from .. import prompts as P
from ..core.finding_manager import answer_problems
from ..core.inspection_manager import InspectionTask
from ..schemas import load as load_schema

# code -> (question, operation if the model confirms, operation if it rejects, catalog categories)
# "{tag}" = tag of the first element of the region; operations decided from element_type are marked "by_type".
QUESTIONS = {
    "unexplained_wall_linework": ("Is the framed pair of parallel lines (red in the overlay) a WALL that is missing "
                                  "from the reconstruction?", "ADD_WALL", "NONE", ("wall", "furniture", "stair", "railing")),
    "rejected_wall_with_support": ("The framed linework (red in the overlay) was read as a wall candidate and then "
                                   "rejected. Is it a WALL?", "ADD_WALL", "NONE", ("wall", "furniture", "stair", "railing")),
    "missing_boundary_hypothesis": ("Is there a wall along the dashed magenta proposed wall {tag} in the ORIGINAL drawing?",
                                    "ADD_WALL", "NONE", ("wall", "opening")),
    "unexplained_door_arc": ("Is there a DOOR at the framed place (the red swing arc) that is missing from the "
                             "reconstruction?", "ADD_DOOR", "NONE", ("door", "furniture")),
    "door_arc_on_non_door": ("Is opening {tag} a DOOR (the framed swing arc belongs to it)?", "RECLASSIFY_OPENING", "NONE",
                             ("door", "opening", "window")),
    "glazing_in_wall": ("Is there a WINDOW in wall {tag} at the framed place, missing from the reconstruction?",
                        "ADD_WINDOW", "NONE", ("window", "door", "wall")),
    "glazing_in_opening": ("Is opening {tag} a WINDOW (lines run along the wall inside the gap)? Say what the framed "
                           "symbol is.", "by_type", "by_type", ("window", "door", "opening")),   # "wall"/"nothing": close it
    "window_on_interior_wall": ("Is {tag} really a WINDOW (it is in an interior wall)?", "CONFIRM", "by_type",
                                ("window", "door")),
    "unidentified_opening": ("What is opening {tag}? Confirm if it is a real opening in the wall and say its type.",
                             "by_type", "REMOVE_FALSE_OPENING", ("door", "window", "opening")),
    "door_window_conflict": ("Is {tag} correctly typed? Say what the framed symbol is.", "CONFIRM", "by_type",
                             ("door", "window", "opening")),
    "no_host_wall": ("Is {tag} a real door / window in a wall?", "CONFIRM", "REMOVE_FALSE_OPENING",
                     ("door", "window", "furniture")),
    "door_not_connecting": ("Is {tag} a real door between two spaces?", "CONFIRM", "REMOVE_FALSE_OPENING",
                            ("door", "furniture")),
    "unsupported_wall_interval": ("Is wall {tag} really continuous across the framed part (no wall face lines are "
                                  "drawn there)?", "CONFIRM", "by_type", ("wall", "opening", "door")),
    "uncertain_wall": ("Is {tag} a real WALL in the original drawing?", "CONFIRM", "REMOVE_FALSE_WALL",
                       ("wall", "furniture", "stair", "railing")),
    "unsupported_wall": ("Is {tag} a real WALL in the original drawing?", "CONFIRM", "REMOVE_FALSE_WALL",
                         ("wall", "furniture", "stair", "railing")),
    "implausible_thickness": ("Is {tag} a real WALL in the original drawing?", "CONFIRM", "REMOVE_FALSE_WALL",
                              ("wall", "furniture")),
    "duplicate_wall": ("Walls {tags} overlap. Is {tag} a real separate WALL?", "CONFIRM", "REMOVE_FALSE_WALL",
                       ("wall", "window", "furniture")),
    "overlapping_walls": ("Walls {tags} overlap. Is {tag} a real separate WALL?", "CONFIRM", "REMOVE_FALSE_WALL",
                          ("wall", "window", "furniture")),
    "unconnected_endpoint": ("The framed end of wall {tag} is not connected. Should it meet another wall there?",
                             "RECONNECT_WALL", "NONE", ("wall", "opening")),
    "missing_room": ("A room name lies in the framed area but no room was found there. Is the framed area a separate "
                     "room whose boundary is missing?", "REPAIR_ROOM_BOUNDARY", "NONE", ("wall", "door")),
    "no_access": ("Room {tag} has no door or passage in the reconstruction. Does the ORIGINAL show a door or passage "
                  "into it?", "ADD_DOOR", "NONE", ("door", "opening")),
}
TYPE_TO_OPENING = {"door": "door", "double_door": "door", "sliding_door": "sliding_or_closet", "window": "window",
                   "curtain_wall": "window", "passage": "opening"}


@dataclass
class InspectorContext:
    view: object
    cfg: object
    client: object
    manager: object             # InspectionManager
    findings: object            # FindingManager
    crops: object               # CropGenerator
    catalog: object             # SymbolCatalog
    regions: list               # SuspiciousRegion list (priority order)
    region_findings: dict = field(default_factory=dict)   # region id -> deterministic Finding
    vision_regions: list = field(default_factory=list)    # areas the overview asked to look at (model bboxes)
    confirmations: dict = field(default_factory=dict)     # inspection type -> number of "confirmed_correct"
    progress: object = None
    overview: object = None                               # rendered overview CropSet (reused by stage A)
    asked: set = field(default_factory=set)               # region ids already asked to the model (in a chunk)
    deferred: set = field(default_factory=set)            # regions of chunks over the max_chunks limit (not asked)
    chunks: list = field(default_factory=list)            # live chunk states (web panel)
    dropped_outside_core: int = 0                         # chunk findings located in a neighbour's core (ignored)

    def say(self, msg: str) -> None:
        if self.progress:
            try:
                self.progress(msg)
            except Exception:  # noqa: BLE001
                pass


def image_digest(images) -> str:
    h = hashlib.sha256()
    for im in images:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        h.update(buf.getvalue())
    return h.hexdigest()


IMAGE_NAMES = {"original": "ORIGINAL", "reconstructed": "RECONSTRUCTED", "overlay": "OVERLAY"}


def system_text(ctx: InspectorContext, with_catalog: bool = False) -> str:
    """The shared system prompt. With the catalog it is the same for every request of a stage, so a local server
    can keep it in its prompt cache instead of reading it again each time."""
    sysp = P.load("system")
    t = sysp.render()
    if with_catalog:
        t += ("\n\nHow elements are drawn (symbol reference):\n"
              + ctx.catalog.prompt_text("wall", "door", "window", "opening", "stair", "furniture", "railing", max_chars=5000))
    return t


def make_task(ctx: InspectorContext, inspection_id: str, itype: str, prompt_name: str, values: dict, cropset,
              schema_name: str = "inspection_response", extra_images=(),
              image_keys=("original", "reconstructed", "overlay"), questions=None, describe_images: bool = True,
              system_catalog: bool = False, max_tokens: int | None = None) -> InspectionTask:
    sysp = P.load("system")
    pr = P.load(prompt_name)
    images = [cropset.images[k] for k in image_keys]
    text = pr.render(**values)
    if describe_images:
        text += ("\n\nImages: " + ", ".join(f"{k + 1} = {IMAGE_NAMES[n]}" for k, n in enumerate(image_keys))
                 + "".join(f", {len(image_keys) + 1 + k} = REFERENCE '{name}' (how this symbol is drawn, not part of the plan)"
                           for k, (name, _) in enumerate(extra_images)) + ".")
    images += [im for _, im in extra_images]
    schema = load_schema(schema_name)
    kind = {"inspection_response": "inspection", "chunk_response": "chunk"}.get(schema_name, "candidate")
    return InspectionTask(inspection_id, itype, prompt_name, f"{sysp.version}/{pr.version}", text,
                          system_text(ctx, system_catalog), images,
                          cropset.digest + "|".join(image_keys) + image_digest(images[len(image_keys):]), schema, schema_name,
                          extra_check=lambda ans: answer_problems(ans, cropset.tags, cropset.frame, kind, questions),
                          context={"cropset": cropset, "crop_ids": [cropset.spec.id]}, max_tokens=max_tokens)


def element_meta(ctx: InspectorContext, cropset, focus_ids=()) -> list[dict]:
    v = ctx.view
    out = []
    for tag, eid in sorted(cropset.tags.id_of.items(), key=lambda kv: (kv[0][0], int("".join(c for c in kv[0] if c.isdigit()) or 0))):
        e = v.elements.get(eid)
        if e is None:
            continue
        d = v.describe(e)
        d.pop("id", None)
        d = {"tag": tag, **d}
        if eid in focus_ids:
            d["in_focus"] = True
        if e.category in ("door", "window", "opening") and e.data.get("host_wall"):
            d["host_wall"] = cropset.tags.tag_of.get(e.data["host_wall"], "(outside the image)")
        out.append(d)
    return out


def region_meta(ctx: InspectorContext, regions, cropset) -> list[dict]:
    """Deterministic checks inside a crop, phrased for the model (tags, cells, no coordinates)."""
    out = []
    f = cropset.frame
    for r in regions:
        tags = [cropset.tags.tag_of[e] for e in r.element_ids if e in cropset.tags.tag_of]
        cell = None
        if f.grid_cells:
            x, y = f.to_px(r.center)
            if 0 <= x < f.width and 0 <= y < f.height:
                from ..preprocessing.coordinate_transform import grid_label
                cell = grid_label(int(x * f.grid_cells / f.width), int(y * f.grid_cells / f.height))
        out.append({"check": r.code, "cell": cell, "elements": tags, "note": r.description[:220]})
    return out[:15]


def candidate_question(ctx: InspectorContext, r, cropset) -> tuple[str, tuple]:
    q, _, _, cats = QUESTIONS.get(r.code, (f"Geometric check '{r.code}': {r.description} Is this a real problem?",
                                         "NONE", "NONE", ("wall", "door", "window")))
    tags = [cropset.tags.tag_of[e] for e in r.element_ids if e in cropset.tags.tag_of]
    q = q.replace("{tags}", ", ".join(tags) or "(framed)").replace("{tag}", tags[0] if tags else "the framed element")
    return q, cats


def candidate_task(ctx: InspectorContext, r, itype: str, prompt_name: str) -> InspectionTask:
    crops = ctx.crops
    cs = crops.render(crops.candidate_spec(f"{itype}_{r.id}", r.bbox, r.element_ids, [r.id]))
    q, cats = candidate_question(ctx, r, cs)
    meta = {"check": r.code, "geometry_note": r.description, "geometric_evidence": r.evidence[:6],
            "elements": element_meta(ctx, cs, r.element_ids)}
    refs = ctx.catalog.reference_images(*cats[:2], limit=2) if ctx.cfg.get("symbols.send_reference_images", True) else []
    t = make_task(ctx, f"{itype}_{r.id}", itype, prompt_name,
                  {"question": q, "catalog": ctx.catalog.prompt_text(*cats), "metadata": json.dumps(meta, indent=1)},
                  cs, "candidate_response", refs)
    t.context.update(region=r, question=q)
    return t


def apply_candidate_answer(ctx: InspectorContext, t: InspectionTask, rec) -> None:
    """Update the region's deterministic finding with the model's verdict."""
    r = t.context["region"]
    if rec.status != "completed":
        f = ctx.region_findings.get(r.id)
        if f is not None:
            f.images = dict(t.context["cropset"].paths)
            f.explanation += f"; model check {rec.status}: {'; '.join(rec.errors[:2])}"
        return
    apply_verdict(ctx, r, t.context["question"], t.context["cropset"], rec.answer, t.inspection_id, t.inspection_type)


def apply_verdict(ctx: InspectorContext, r, question: str, cs, a: dict, inspection_id: str, itype: str) -> None:
    """A model's answer to one closed question about region ``r`` (candidate crop or chunk question)."""
    f = ctx.region_findings.get(r.id)
    if f is None:
        return
    f.images = dict(cs.paths)
    f.origin = "vision+deterministic"
    f.inspection_type = itype
    f.inspection_id = inspection_id
    f.decision = a["decision"]
    f.element_type = a["element_type"]
    f.confidence = float(a["confidence"])
    f.model_evidence = list(a.get("observed_evidence", []))
    f.explanation = f"Q: {question} -> {a['decision']} ({a['element_type']}): {a.get('explanation', '')}"
    f.requires_manual_review = bool(a.get("requires_manual_review")) or a["decision"] == "uncertain"
    _, on_conf, on_rej, _ = QUESTIONS.get(r.code, ("", "NONE", "NONE", ()))
    op = on_conf if a["decision"] == "confirm" else on_rej if a["decision"] == "reject" else "NONE"
    if a["decision"] == "uncertain":
        f.verdict = "uncertain"
    elif op in ("NONE", "CONFIRM"):
        f.verdict = "intentional"
    else:
        f.verdict = "error"
    f.proposed_correction = {"operation": op, "value": TYPE_TO_OPENING.get(a["element_type"], a["element_type"])}


def findings_from_answer(ctx: InspectorContext, t: InspectionTask, rec, itype: str, core=None) -> int:
    """Room / wall / overview answers -> vision findings. Returns the number created."""
    if rec.status != "completed":
        return 0
    cs = t.context["cropset"]
    fm = ctx.findings
    n = 0
    for fa in rec.answer.get("findings", []):
        if fa["issue_type"] == "confirmed_correct" or fa["proposed_operation"] == "CONFIRM":
            ctx.confirmations[itype] = ctx.confirmations.get(itype, 0) + 1
            continue
        loc, ids, notes = fm.locate_answer(fa, cs)
        if core is not None and loc.get("precision") == "element" and ids:
            # a long element crossing several chunks: the evidence is the part of it inside THIS chunk's core
            from shapely.geometry import box as _box
            from shapely.ops import unary_union
            part = unary_union([ctx.view.elements[e].geometry for e in ids if e in ctx.view.elements]).intersection(_box(*core))
            if part.is_empty:
                ctx.dropped_outside_core += 1
                continue
            loc = fm.location(part.bounds, "element")
        mb = loc.get("model_xy")
        if core is not None:        # chunk: evidence must be inside the core (the context border belongs to a neighbour)
            if mb is None or not (core[0] - 0.05 <= mb[0] <= core[2] + 0.05 and core[1] - 0.05 <= mb[1] <= core[3] + 0.05):
                ctx.dropped_outside_core = getattr(ctx, "dropped_outside_core", 0) + 1
                continue
        near = []
        if loc.get("bbox"):
            from ..preprocessing.discrepancy_detector import regions_in
            bb = cs.frame.bounds
            if mb:
                half = 0.8 if loc["precision"] in ("element", "image_region") else 0.3
                inv = ctx.view.dxf_tf
                P = inv.apply([[loc["bbox"][0], loc["bbox"][1]], [loc["bbox"][2], loc["bbox"][3]]])
                bb = (float(P[0][0]) - half, float(P[0][1]) - half, float(P[1][0]) + half, float(P[1][1]) + half)
            near = regions_in(ctx.regions, bb)
        raw_near = [rid for r in near for rid in r.raw_ids][:20]
        if itype == "chunk" and ids:     # the same element reported by two neighbouring chunks: one finding
            dup = next((f for f in fm.findings if f.origin == "vision" and f.inspection_type == "chunk"
                        and f.issue_type == fa["issue_type"] and set(f.reconstructed_element_ids) == set(ids)), None)
            if dup is not None:
                dup.model_evidence += [e for e in fa["observed_evidence"] if e not in dup.model_evidence]
                dup.confidence = max(dup.confidence or 0.0, float(fa["confidence"]))
                dup.explanation += f"; also reported by {t.inspection_id}"
                continue
        fm.add(inspection_id=t.inspection_id, inspection_type=itype, category=fa["category"],
               issue_type=fa["issue_type"], description=fa["interpretation"][:600], origin="vision",
               original_cad_evidence=fm.cad_evidence_in(cs.frame.bounds if not mb else
                                                        (mb[0] - 1, mb[1] - 1, mb[0] + 1, mb[1] + 1)),
               reconstructed_evidence=fm.reconstructed_evidence(ids), model_evidence=list(fa["observed_evidence"]),
               source_entities=fm.source_refs(ids, raw_near), reconstructed_element_ids=ids, location=loc,
               confidence=float(fa["confidence"]), verdict=fa["verdict"],
               proposed_correction={"operation": fa["proposed_operation"], "value": fa.get("operation_value")},
               explanation="; ".join([fa["interpretation"][:300]] + notes),
               requires_manual_review=bool(fa["requires_manual_review"]) or fa["verdict"] == "uncertain",
               images=dict(cs.paths), region_ids=[r.id for r in near])
        n += 1
    return n
