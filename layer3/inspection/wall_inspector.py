"""Stage C: wall-by-wall inspection over overlapping, oriented strips covering each wall's full length."""
from __future__ import annotations

import json

from shapely.geometry import box

from ..preprocessing.discrepancy_detector import regions_in
from .base import InspectorContext, element_meta, findings_from_answer, make_task, region_meta


def priority(ctx: InspectorContext, wall) -> float:
    p = 0.3 if wall.status == "NEEDS_REVIEW" else 0.0
    b = box(*wall.bbox())
    for r in ctx.regions:
        if wall.id in r.element_ids:
            p = max(p, r.priority)
        elif r.category == "wall" and b.intersects(box(*r.bbox)):
            p = max(p, 0.8 * r.priority)
    for vr in ctx.vision_regions:
        if b.intersects(box(*vr["bbox"])):
            p = max(p, 0.4 + 0.5 * vr["priority"])
    return p


def run(ctx: InspectorContext):
    v = ctx.view
    lim = ctx.cfg["limits"]
    walls = [e for e in v.elements.values() if e.category == "wall" and e.live
             and e.data.get("kind") in ("straight", "centerline")]
    scored = sorted(((priority(ctx, w), w) for w in walls), key=lambda x: (-x[0], x[1].id))
    if not lim.get("inspect_all_walls"):
        scored = [(p, w) for p, w in scored if p > max(0.0, lim.get("min_priority", 0.0))]
    tasks = []
    for p, w in scored:
        for spec in ctx.crops.wall_tile_specs(w):
            if len(tasks) >= lim["max_wall_tiles"]:
                break
            cs = ctx.crops.render(spec)
            near = regions_in(ctx.regions, cs.frame.bounds)
            meta = {"wall": {"tag": "W1", "length_m": w.data.get("length"), "thickness_m": w.data.get("thickness"),
                             "classification": w.data.get("classification"), "status": w.status,
                             "strip_interval_m": spec.meta["interval_m"]},
                    "elements": element_meta(ctx, cs, [w.id]), "geometry_checks": region_meta(ctx, near, cs),
                    "thickness_classes_of_drawing_m": v.wall_thickness_classes()[:6]}
            tasks.append(make_task(ctx, spec.id, "wall", "wall_inspection",
                                   {"tile": spec.meta["tile"], "tiles": spec.meta["tiles"],
                                    "interval": spec.meta["interval_m"], "length": w.data.get("length"),
                                    "catalog": ctx.catalog.prompt_text("wall", "door", "window", "opening"),
                                    "metadata": json.dumps(meta, indent=1, default=str)}, cs))
    ctx.say(f"Stage C: {len(tasks)} wall strip(s)")
    recs = ctx.manager.run_many(tasks, on_done=lambda t, r: findings_from_answer(ctx, t, r, "wall"))
    return len(tasks), recs
