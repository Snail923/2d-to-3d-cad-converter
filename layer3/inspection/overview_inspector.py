"""Stage A: whole-floor overview. Finds AREAS to inspect more closely (grid cells), not elements."""
from __future__ import annotations

import json

from ..preprocessing.coordinate_transform import grid_label
from .base import InspectorContext, findings_from_answer, make_task


def run(ctx: InspectorContext):
    crops = ctx.crops
    cs = ctx.overview or crops.render(crops.overview_spec())
    f = cs.frame
    flagged: dict[str, list[str]] = {}
    for r in ctx.regions[:40]:
        x, y = f.to_px(r.center)
        if 0 <= x < f.width and 0 <= y < f.height:
            cell = grid_label(int(x * f.grid_cells / f.width), int(y * f.grid_cells / f.height))
            flagged.setdefault(cell, [])
            if r.code not in flagged[cell]:
                flagged[cell].append(r.code)
    t = make_task(ctx, "overview", "overview", "overview",
                  {"drawing": ctx.view.drawing.source_file.split("/")[-1], "units": ctx.view.units,
                   "mpp": f"{f.metres_per_px:.3f}", "grid": f.grid_cells,
                   "flagged": json.dumps(flagged) if flagged else "none"}, cs)
    ctx.say("Stage A: overview")
    rec = ctx.manager.run_many([t])[0]
    findings_from_answer(ctx, t, rec, "overview")
    if rec.status == "completed":
        for reg in rec.answer.get("regions", []) or []:
            cells = [c for c in reg.get("cells", []) if c.strip().upper() in set(f.grid_labels())]
            bb = f.cells_model_bbox(cells) if cells else None
            if bb:
                ctx.vision_regions.append({"bbox": bb, "reason": reg.get("reason", ""),
                                           "priority": float(reg.get("priority", 0.5)), "cells": cells})
    return cs, rec
