"""Stage B: room-by-room inspection (original / reconstructed / overlay crop + metadata)."""
from __future__ import annotations

import json

from shapely.geometry import Point, box

from ..preprocessing.discrepancy_detector import regions_in
from .base import InspectorContext, element_meta, findings_from_answer, make_task, region_meta


def priority(ctx: InspectorContext, room) -> float:
    b = box(*room.bbox())
    p = 0.1
    for r in ctx.regions:
        if room.id in r.element_ids or b.intersects(box(*r.bbox)):
            p = max(p, r.priority)
    for vr in ctx.vision_regions:
        if b.intersects(box(*vr["bbox"])):
            p = max(p, 0.5 + 0.5 * vr["priority"])
    return p


def run(ctx: InspectorContext):
    v = ctx.view
    lim = ctx.cfg["limits"]
    rooms = [e for e in v.elements.values() if e.category == "room" and e.live]
    ranked = sorted(rooms, key=lambda e: (-priority(ctx, e), e.id))
    ranked = [e for e in ranked if priority(ctx, e) >= lim.get("min_priority", 0.0)][: lim["max_rooms"]]
    tasks = []
    for room in ranked:
        cs = ctx.crops.render(ctx.crops.room_spec(room))
        near = regions_in(ctx.regions, cs.frame.bounds)
        neighbours = [{"tag": cs.tags.tag_of.get(n), "name": v.elements[n].data.get("name"),
                       "type": v.elements[n].data.get("classification")}
                      for n in room.data.get("adjacent_rooms", []) if n in v.elements]
        texts = [lb["text"] for lb in v.labels if room.geometry.contains(Point(lb["position"]))][:10]
        meta = {"room": {"tag": "R1", "name": room.data.get("name"), "type": room.data.get("classification"),
                         "area_m2": room.data.get("area"), "texts_inside": texts,
                         "boundary_support": room.data.get("boundary_support"),
                         "connected_to": [cs.tags.tag_of.get(n, n) for n in room.data.get("connected_rooms", [])]},
                "neighbours": neighbours, "elements": element_meta(ctx, cs, [room.id]),
                "geometry_checks": region_meta(ctx, near, cs),
                "original_entities": v.entity_summary(cs.frame.bounds)}
        t = make_task(ctx, f"room_{room.id}", "room", "room_inspection",
                      {"room_name": room.data.get("name") or room.data.get("classification") or "unnamed",
                       "room_area": room.data.get("area"), "grid": cs.frame.grid_cells,
                       "catalog": ctx.catalog.prompt_text("wall", "door", "window", "opening", "furniture"),
                       "metadata": json.dumps(meta, indent=1, default=str)}, cs)
        tasks.append(t)
    ctx.say(f"Stage B: {len(tasks)} room(s)")
    recs = ctx.manager.run_many(tasks, on_done=lambda t, r: findings_from_answer(ctx, t, r, "room"))
    return len(tasks), recs
