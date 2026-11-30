"""Geometric discrepancy candidates that are not doors / windows (missing or false walls,
unconnected ends, hypotheses, orphan room names): verified one by one with a closed question."""
from __future__ import annotations

from . import door_inspector, window_inspector
from .base import QUESTIONS, InspectorContext, apply_candidate_answer, candidate_task


def select(ctx: InspectorContext):
    taken = {r.id for r in door_inspector.select(ctx)} | {r.id for r in window_inspector.select(ctx)}
    return [r for r in ctx.regions if r.id not in taken and r.id not in ctx.asked and r.id not in ctx.deferred and r.code in QUESTIONS][: ctx.cfg["limits"]["max_wall_tiles"]]


def run(ctx: InspectorContext):
    regs = select(ctx)
    tasks = [candidate_task(ctx, r, "candidate", "discrepancy_check") for r in regs]
    ctx.say(f"Geometric candidates: {len(tasks)}")
    return len(tasks), ctx.manager.run_many(tasks, on_done=lambda t, r: apply_candidate_answer(ctx, t, r))
