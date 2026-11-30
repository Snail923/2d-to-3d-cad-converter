"""Stage D (doors): verify door candidates found by geometry and uncertain door decisions of Layer 2.

The search is active: candidates come from swing arcs and gaps that NO door explains, not only
from the doors Layer 2 already has."""
from __future__ import annotations

from .base import InspectorContext, apply_candidate_answer, candidate_task

CODES = ("unexplained_door_arc", "door_arc_on_non_door", "door_not_connecting", "unidentified_opening",
         "door_window_conflict", "no_access")


def select(ctx: InspectorContext):
    v = ctx.view
    out = [r for r in ctx.regions if r.code in CODES
           or (r.code == "no_host_wall" and any(v.elements.get(e) is not None and v.elements[e].category == "door"
                                                for e in r.element_ids))]
    out = [r for r in out if r.id not in ctx.asked and r.id not in ctx.deferred]   # answered in a chunk / its chunk is over the limit
    return out[: ctx.cfg["limits"]["max_door_candidates"]]


def run(ctx: InspectorContext):
    regs = select(ctx)
    tasks = [candidate_task(ctx, r, "door", "door_inspection") for r in regs]
    ctx.say(f"Stage D: {len(tasks)} door candidate(s)")
    return len(tasks), ctx.manager.run_many(tasks, on_done=lambda t, r: apply_candidate_answer(ctx, t, r))
