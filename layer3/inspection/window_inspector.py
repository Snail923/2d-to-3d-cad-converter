"""Stage D (windows): verify window candidates (glazing inside wall bands with no window, windows
in interior walls, windows without a host wall)."""
from __future__ import annotations

from .base import InspectorContext, apply_candidate_answer, candidate_task

CODES = ("glazing_in_wall", "glazing_in_opening", "window_on_interior_wall")


def select(ctx: InspectorContext):
    v = ctx.view
    out = [r for r in ctx.regions if r.code in CODES
           or (r.code == "no_host_wall" and any(v.elements.get(e) is not None and v.elements[e].category == "window"
                                                for e in r.element_ids))]
    out = [r for r in out if r.id not in ctx.asked and r.id not in ctx.deferred]   # answered in a chunk / its chunk is over the limit
    return out[: ctx.cfg["limits"]["max_window_candidates"]]


def run(ctx: InspectorContext):
    regs = select(ctx)
    tasks = [candidate_task(ctx, r, "window", "window_inspection") for r in regs]
    ctx.say(f"Stage D: {len(tasks)} window candidate(s)")
    return len(tasks), ctx.manager.run_many(tasks, on_done=lambda t, r: apply_candidate_answer(ctx, t, r))
