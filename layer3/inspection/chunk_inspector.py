"""Main inspection: the floor cut into square chunks, one compact request per chunk.

Why chunks (instead of one crop per room): a room crop always shows parts of the neighbouring rooms, which the
model then reports as if they belonged to the room, and a big room shrinks small symbols to a few pixels. A chunk
has a fixed real-world size (``chunks.size_m``), so every symbol is drawn at the same scale everywhere, and only
its core counts: the ``overlap_m`` border is drawn faded as context, and findings located there are dropped (the
neighbouring chunk owns them). Every geometric region is asked exactly once, in the chunk whose core holds its centre.

Why it is fast: one request per chunk answers all of its geometric questions (Q1..Qn, numbered boxes) and lists
other problems, instead of one request per room plus one per candidate; two images at ``chunks.px`` (672 px = about
576 vision tokens each) instead of three larger ones; a one-line-per-element list instead of JSON metadata; the
symbol catalog in the (unchanging) system prompt, which local servers keep in their prompt cache; short answers
(``chunks.max_output_tokens``); and chunks with nothing to check are skipped (``chunks.skip_clean``)."""
from __future__ import annotations

from shapely.geometry import box

from .base import InspectorContext, apply_verdict, candidate_question, findings_from_answer, make_task


def _in_core(core, xy, pad=0.0) -> bool:
    return core[0] - pad <= xy[0] < core[2] + pad and core[1] - pad <= xy[1] < core[3] + pad


def plan(ctx: InspectorContext):
    """[(spec, regions owned by the chunk, element ids in the core, priority)] in inspection order."""
    c = ctx.cfg["chunks"]
    specs = ctx.crops.chunk_specs(ctx.regions)
    out = []
    v = ctx.view
    for spec in specs:
        core = spec.meta["core"]
        cb = box(*core)
        regs = [r for r in ctx.regions if r.id not in ctx.asked and _in_core(core, r.center)]
        els = [e for e in v.elements_in(core) if e.live and e.category != "room" and e.geometry.intersects(cb)]
        rooms = [e for e in v.elements_in(core, categories=("room",)) if e.geometry.intersection(cb).area > 0.25]
        has_lines = bool(v.primitives_in(core))
        uncertain = [e for e in els if e.status == "NEEDS_REVIEW" or e.category == "hypothesis_wall"]
        if not has_lines and not els:
            state = "empty"
        elif c.get("skip_clean", True) and not regs and not uncertain:
            state = "clean"
        else:
            state = "queued"
        pr = max([r.priority for r in regs] + [0.5 if uncertain else 0.0])
        for vr in ctx.vision_regions:      # areas the overview asked to look at
            if cb.intersects(box(*vr["bbox"])):
                pr = max(pr, 0.4 + 0.5 * vr["priority"])
                if state == "clean":
                    state = "queued"
        out.append({"spec": spec, "regions": regs, "elements": [e.id for e in els + rooms], "priority": pr, "state": state})
    return out


# checks that all ask "what type is this opening?": several of them about one opening become ONE typed question
OPENING_CODES = {"glazing_in_opening", "unidentified_opening", "door_arc_on_non_door"}
NOT_OPENING = {"nothing", "wall", "furniture", "annotation", "stair", "railing", "column"}
DOORISH = {"door", "double_door", "sliding_door"}


def typed_decision(code: str, is_: str, answer: str) -> str:
    """Yes / no of one check, derived from the opening type the model gave for a merged question."""
    if answer == "uncertain" or is_ == "other":
        return "uncertain"
    if code == "door_arc_on_non_door":
        return "confirm" if is_ in DOORISH else "reject"
    if code == "glazing_in_opening":
        return "reject" if is_ in NOT_OPENING else "confirm"      # the type itself is applied (window / door / ...)
    return "reject" if is_ in NOT_OPENING else "confirm"          # unidentified_opening: is it an opening at all


def marker_bbox(ctx: InspectorContext, r) -> tuple:
    """Tight box around what a question is about (the CAD candidate or the element), not the padded crop area."""
    c = r.candidate or {}
    if c.get("start") and c.get("end"):
        (x0, y0), (x1, y1) = c["start"], c["end"]
        pad = max(0.15, (c.get("thickness") or 0.0) / 2 + 0.1)
        return (min(x0, x1) - pad, min(y0, y1) - pad, max(x0, x1) + pad, max(y0, y1) + pad)
    bbs = [ctx.view.elements[e].bbox() for e in r.element_ids[:1] if e in ctx.view.elements]
    if bbs:
        x0, y0, x1, y1 = bbs[0]
        return (x0 - 0.15, y0 - 0.15, x1 + 0.15, y1 + 0.15)
    return tuple(r.bbox)


def group_questions(regs) -> list[list]:
    """Checks about the same opening become one question (its answer is applied to each of them)."""
    groups, by_el = [], {}
    for r in regs:
        key = r.element_ids[0] if r.code in OPENING_CODES and r.element_ids else None
        if key is not None and key in by_el:
            by_el[key].append(r)
            continue
        g = [r]
        groups.append(g)
        if key is not None:
            by_el[key] = g
    # the most specific check leads the question (glazing / arc before "unidentified")
    order = {"glazing_in_opening": 0, "door_arc_on_non_door": 0, "unidentified_opening": 2}
    return [sorted(g, key=lambda r: order.get(r.code, 1)) for g in groups]


def _element_lines(ctx: InspectorContext, cs, ids) -> str:
    v = ctx.view
    rows = []
    for tag, eid in sorted(cs.tags.id_of.items(), key=lambda kv: (kv[0][0], int("".join(ch for ch in kv[0] if ch.isdigit()) or 0))):
        if eid not in ids:
            continue
        e = v.elements.get(eid)
        if e is None:
            continue
        d = e.data
        bits = [tag, e.category]
        if e.category == "wall":
            bits += [d.get("classification") or "", f"{d['thickness']:.2f} m thick" if d.get("thickness") else "single line",
                     f"{d.get('length', 0):.1f} m long"]
        elif e.category in ("door", "window", "opening"):
            host = cs.tags.tag_of.get(d.get("host_wall") or "", "no host")
            bits += [d.get("subtype") or "", f"{d.get('width', 0):.2f} m", f"in {host}"]
        elif e.category == "room":
            bits += [d.get("name") or d.get("classification") or "", f"{d.get('area', 0):.1f} m2"]
        bits.append(e.status.lower() if e.status != "ACCEPTED" else "")
        rows.append(" ".join(b for b in bits if b))
    return "\n".join(rows) or "(none)"


def run(ctx: InspectorContext):
    c = ctx.cfg["chunks"]
    planned = plan(ctx)
    todo = sorted([p for p in planned if p["state"] == "queued"], key=lambda p: -p["priority"])[: int(c["max_chunks"])]
    keep = {id(p) for p in todo}
    ctx.chunks = []
    for p in planned:
        st = p["state"] if p["state"] != "queued" or id(p) in keep else "over_limit"
        if st == "over_limit":     # not checked in this run: its questions wait for a run with more chunks
            ctx.deferred.update(r.id for r in p["regions"])
        ctx.chunks.append({"id": p["spec"].id, "core": p["spec"].meta["core"], "state": st, "questions": 0,
                           "findings": 0, "seconds": None})
    by_id = {ch["id"]: ch for ch in ctx.chunks}
    tasks = []
    nmax = int(c["max_questions"])
    for p in todo:
        spec = p["spec"]
        groups = group_questions(sorted(p["regions"], key=lambda r: -r.priority))[:nmax]
        spec.meta["markers"] = [(f"Q{k + 1}", marker_bbox(ctx, g[0])) for k, g in enumerate(groups)]
        spec.meta["tag_ids"] = p["elements"]
        cs = ctx.crops.render(spec)
        questions, lines = {}, []
        for k, g in enumerate(groups):
            if len(g) > 1:
                tag = next((cs.tags.tag_of[e] for e in g[0].element_ids if e in cs.tags.tag_of), "the boxed opening")
                q = (f"What is opening {tag}? Put in \"is\": window, door, double_door, sliding_door, passage, or nothing "
                     f"(no opening drawn there); \"answer\": confirm when you can see it, uncertain otherwise.")
                note = "; ".join(r.description[:90] for r in g)
            else:
                q, _ = candidate_question(ctx, g[0], cs)
                note = g[0].description[:160]
            questions[f"Q{k + 1}"] = (g, q)
            lines.append(f"Q{k + 1}: {q} (geometry check: {note})")
        n = len(ctx.chunks)
        cells = int(c.get("grid_cells", 3))
        t = make_task(ctx, spec.id, "chunk", "chunk_inspection",
                      {"chunk": spec.meta["index"], "chunks": n, "size": c["size_m"], "mpp": f"{cs.frame.metres_per_px:.3f}",
                       "questions": "\n".join(lines) or "(no questions in this chunk: answer \"checks\": [])",
                       "max_findings": c["max_findings"], "last_cell": f"{chr(64 + cells)}{cells}",
                       "elements": _element_lines(ctx, cs, set(p["elements"]))},
                      cs, "chunk_response", image_keys=tuple(c.get("images") or ("original", "overlay")),
                      questions=list(questions), describe_images=False, system_catalog=True,
                      max_tokens=int(c["max_output_tokens"]))
        t.context.update(questions=questions, core=spec.meta["core"])
        by_id[spec.id]["questions"] = len(questions)
        tasks.append(t)

    def started(t):
        if t.inspection_type == "chunk" and t.inspection_id in by_id:
            by_id[t.inspection_id]["state"] = "running"

    def done(t, rec):
        ch = by_id.get(t.inspection_id)
        if ch is not None:
            ch["state"] = "done" if rec.status == "completed" else rec.status
            ch["seconds"] = rec.seconds
            if rec.status != "completed":
                ch["error"] = (rec.errors[-1] if rec.errors else rec.status)[:300]
                ch["answer"] = (rec.raw_text or "")[:600]
        if rec.status != "completed":
            # its questions wait for the next run: asking them one by one would multiply the time with a model
            # that is already failing (the log line of this chunk says why)
            for group, _q in t.context["questions"].values():
                ctx.deferred.update(r.id for r in group)
            return
        a = rec.answer
        cs, core = t.context["cropset"], t.context["core"]
        for chk in a.get("checks", []):
            item = t.context["questions"].get(str(chk.get("q", "")).strip().upper())
            if item is None:
                continue
            group, q = item
            for r in group:
                ctx.asked.add(r.id)
                dec = typed_decision(r.code, chk["is"], chk["answer"]) if len(group) > 1 else chk["answer"]
                apply_verdict(ctx, r, q, cs, {"decision": dec, "element_type": chk["is"],
                                              "confidence": chk["confidence"],
                                              "observed_evidence": [chk["seen"]] if chk.get("seen") else [],
                                              "requires_manual_review": chk["answer"] == "uncertain",
                                              "explanation": chk.get("seen", "")}, t.inspection_id, "chunk")
        conv = [{"issue_type": f["issue_type"], "category": f["category"], "target_tags": f["target_tags"],
                 "location_cells": f["location_cells"], "observed_evidence": [f["evidence"]],
                 "interpretation": f["evidence"], "verdict": f["verdict"], "confidence": f["confidence"],
                 "proposed_operation": f["proposed_operation"], "operation_value": f.get("operation_value"),
                 "requires_manual_review": f["verdict"] != "error" or f["confidence"] < 0.7}
                for f in a.get("findings", [])[: int(c["max_findings"])]]
        shim = type("R", (), {"status": "completed", "answer": {"findings": conv}})()
        n = findings_from_answer(ctx, t, shim, "chunk", core=core)
        if ch is not None:
            ch["findings"] = n

    mgr = ctx.manager
    prev = (mgr.on_start, mgr.on_record)

    def on_start(t):
        started(t)
        if prev[0]:
            prev[0](t)
    mgr.on_start = on_start
    ctx.say(f"Chunks: {len(tasks)} to check of {len(planned)} "
            f"({sum(1 for ch in ctx.chunks if ch['state'] == 'clean')} clean, "
            f"{sum(1 for ch in ctx.chunks if ch['state'] == 'empty')} empty, "
            f"{sum(1 for ch in ctx.chunks if ch['state'] == 'over_limit')} over the limit)")
    try:
        recs = mgr.run_many(tasks, on_done=done)
    finally:
        mgr.on_start = prev[0]
    return len(tasks), recs
