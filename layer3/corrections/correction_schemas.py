"""Correction operations: parameters, targets, and how each compiles into Layer 2's corrections.

Layer 3 never edits geometry itself. Every operation compiles into a fragment of the corrections
format that Layer 2 already re-applies on each run (``architectural_converter/pipeline/corrections.py``):

    ADD_WALL              added_walls (exact CAD axis + thickness) | status_overrides ACCEPTED (restore a candidate)
    REMOVE_FALSE_WALL     status_overrides REJECTED
    MOVE_WALL             wall_edits {start, end}
    MERGE_WALL_SEGMENTS   wall_edits (first wall spans both) + status_overrides REJECTED (second)
    SPLIT_WALL            wall_cuts [{wall, start, end}]   (the cut part is removed: a passage stays open)
    RECONNECT_WALL        wall_edits (the free end extended to the wall it should meet)
    ADD_DOOR / ADD_WINDOW added_openings [{type, start, end, wall}]
    REMOVE_FALSE_OPENING  status_overrides REJECTED
    MOVE_DOOR / MOVE_WINDOW / RESIZE_OPENING   opening_edits {start, end}
    RECLASSIFY_OPENING    opening_type_overrides {id: door | window | opening | sliding_or_closet}
    SPLIT_ROOM / MERGE_ROOM / REPAIR_ROOM_BOUNDARY   room_overrides [{polygon, name}]
    RECLASSIFY_ROOM       room_overrides [{polygon (unchanged), name}]

So applying is ``pipeline.rerun(state, base + fragments)`` and rolling back is the same re-run
without the fragment: reversible by construction, source DXF data never touched."""
from __future__ import annotations

from typing import Callable

OPENING_TYPES = ("door", "window", "opening", "sliding_or_closet")


def _pt(p):
    return [round(float(p[0]), 4), round(float(p[1]), 4)]


def _add_wall(p, t):
    if p.get("restore_element"):
        return {"status_overrides": {p["restore_element"]: "ACCEPTED"}}
    w = {"start": _pt(p["start"]), "end": _pt(p["end"]), "note": p.get("note", "Layer 3")}
    if p.get("thickness"):
        w["thickness"] = round(float(p["thickness"]), 4)
    return {"added_walls": [w]}


def _reject(p, t):
    return {"status_overrides": {t[0]: "REJECTED"}}


def _move_wall(p, t):
    return {"wall_edits": {t[0]: {"start": _pt(p["start"]), "end": _pt(p["end"])}}}


def _merge(p, t):
    return {"wall_edits": {t[0]: {"start": _pt(p["start"]), "end": _pt(p["end"])}},
            "status_overrides": {t[1]: "REJECTED"}}


def _split(p, t):
    return {"wall_cuts": [{"wall": t[0], "start": _pt(p["start"]), "end": _pt(p["end"])}]}


def _add_opening(kind):
    def f(p, t):
        typ = p.get("type") or kind
        typ = "door" if typ == "sliding_or_closet" else typ
        return {"added_openings": [{"type": typ, "start": _pt(p["start"]), "end": _pt(p["end"]),
                                    "wall": p.get("host_wall") or (t[0] if t else None)}]}
    return f


def _move_opening(p, t):
    return {"opening_edits": {t[0]: {"start": _pt(p["start"]), "end": _pt(p["end"])}}}


def _retype(p, t):
    return {"opening_type_overrides": {t[0]: p["type"]}}


def _room(p, t):
    out = [{"polygon": [_pt(q) for q in p["polygon"]], "name": p.get("name")}]
    for extra in p.get("more_polygons", []):
        out.append({"polygon": [_pt(q) for q in extra["polygon"]], "name": extra.get("name")})
    return {"room_overrides": out}


# name -> (required parameters, target spec (category, count) or None, compile function)
OPERATIONS: dict[str, tuple[tuple, tuple | None, Callable]] = {
    "ADD_WALL": ((), None, _add_wall),                       # start/end/thickness OR restore_element
    "REMOVE_FALSE_WALL": ((), ("wall", 1), _reject),
    "MOVE_WALL": (("start", "end"), ("wall", 1), _move_wall),
    "MERGE_WALL_SEGMENTS": (("start", "end"), ("wall", 2), _merge),
    "SPLIT_WALL": (("start", "end"), ("wall", 1), _split),
    "RECONNECT_WALL": (("start", "end"), ("wall", 1), _move_wall),
    "ADD_DOOR": (("start", "end"), None, _add_opening("door")),
    "ADD_WINDOW": (("start", "end"), None, _add_opening("window")),
    "REMOVE_FALSE_OPENING": ((), ("opening", 1), _reject),
    "MOVE_DOOR": (("start", "end"), ("opening", 1), _move_opening),
    "MOVE_WINDOW": (("start", "end"), ("opening", 1), _move_opening),
    "RESIZE_OPENING": (("start", "end"), ("opening", 1), _move_opening),
    "RECLASSIFY_OPENING": (("type",), ("opening", 1), _retype),
    "SPLIT_ROOM": (("polygon",), ("room", 1), _room),
    "MERGE_ROOM": (("polygon",), ("room", 2), _room),
    "REPAIR_ROOM_BOUNDARY": (("polygon",), None, _room),
    "RECLASSIFY_ROOM": (("polygon", "name"), ("room", 1), _room),
}
OPENING_CATS = ("door", "window", "opening")


def compile_fragment(op: str, params: dict, targets: list[str]) -> dict:
    if op not in OPERATIONS:
        raise ValueError(f"unknown operation {op}")
    req, _, fn = OPERATIONS[op]
    missing = [k for k in req if params.get(k) in (None, "", [])]
    if op == "ADD_WALL" and not params.get("restore_element") and not (params.get("start") and params.get("end")):
        missing.append("start/end or restore_element")
    if missing:
        raise ValueError(f"{op}: missing parameters {missing}")
    return fn(params, targets)


def merge_fragments(base: dict, fragments: list[dict]) -> dict:
    """Base corrections (the user's own) + Layer 3 fragments, in order. Dicts merge, lists append."""
    import copy
    out = copy.deepcopy(base)
    for fr in fragments:
        for k, v in fr.items():
            if isinstance(v, dict):
                out.setdefault(k, {}).update(copy.deepcopy(v))
            elif isinstance(v, list):
                out.setdefault(k, []).extend(copy.deepcopy(v))
    return out
