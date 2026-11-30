"""Self-contained HTML inspection report (images referenced next to it, in ``images/``).

For every finding: the original / reconstructed / overlay crops, description, evidence (CAD,
reconstruction, model), confidence, proposed correction and validation status. Corrections that
passed validation have a checkbox; "Download approvals" saves ``approvals.json`` for

    python -m layer3 approve <report.json> --approvals approvals.json
"""
from __future__ import annotations

import html
import json
import os

CSS = """
:root{--bg:#fafafa;--fg:#1d1d1f;--muted:#666;--card:#fff;--line:#ddd;--ok:#1e7d34;--bad:#c62828;--warn:#b7791f;--acc:#1f5fd6}
@media (prefers-color-scheme: dark){:root{--bg:#141414;--fg:#e8e8e8;--muted:#9a9a9a;--card:#1e1e1e;--line:#333;--ok:#5cc172;--bad:#ef6b6b;--warn:#e0b050;--acc:#6e9bff}}
body{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:var(--bg);color:var(--fg)}
main{max-width:1280px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:8px 0}h2{font-size:17px;margin:24px 0 8px}
.muted{color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px}.stat b{font-size:20px;display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:10px 0}
.imgs{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}.imgs figure{margin:0}.imgs img{width:100%;border:1px solid var(--line);background:#fff}
figcaption{font-size:12px;color:var(--muted)}
.badge{display:inline-block;border-radius:10px;padding:1px 8px;font-size:12px;border:1px solid var(--line);margin-right:4px}
.b-error{color:var(--bad);border-color:var(--bad)}.b-intentional,.b-validated,.b-applied{color:var(--ok);border-color:var(--ok)}
.b-uncertain,.b-possible_error,.b-not_reviewed,.b-proposed{color:var(--warn);border-color:var(--warn)}.b-rejected,.b-rolled_back{color:var(--bad);border-color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
details summary{cursor:pointer}pre{white-space:pre-wrap;font-size:12px;overflow:auto}
.ov img{max-width:100%;border:1px solid var(--line);background:#fff}button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--acc);color:#fff;cursor:pointer}
.tablewrap{overflow-x:auto}
@media (max-width:700px){.imgs{grid-template-columns:1fr}}
"""


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def _rel(path, base) -> str:
    try:
        return os.path.relpath(path, base).replace(os.sep, "/")
    except ValueError:
        return path


def _imgs(images: dict, base: str) -> str:
    if not images:
        return ""
    figs = []
    for k, cap in (("original", "original CAD"), ("reconstructed", "reconstructed"), ("overlay", "overlay")):
        if images.get(k):
            figs.append(f'<figure><img loading="lazy" src="{_e(_rel(images[k], base))}" alt="{cap}"><figcaption>{cap}</figcaption></figure>')
    return f'<div class="imgs">{"".join(figs)}</div>'


def _list(title, items) -> str:
    items = [i for i in items or [] if i]
    if not items:
        return ""
    return f"<div><b>{_e(title)}</b><ul>" + "".join(f"<li>{_e(i)}</li>" for i in items[:10]) + "</ul></div>"


def write_html(report: dict, path: str) -> None:
    base = os.path.dirname(path)
    s = report["summary"]
    corr = {c["correction_id"]: c for c in report["corrections"]}
    model = report.get("model") or {}
    stats = [("chunks inspected", f"{s.get('chunks_inspected', 0)} / {s.get('chunks_total', 0)}"),
             ("rooms inspected", f"{s['rooms_inspected']} / {s['rooms_total']}"),
             ("wall strips inspected", s["wall_tiles_inspected"]), ("door candidates", s["door_candidates"]),
             ("window candidates", s["window_candidates"]), ("potential missing elements", s["potential_missing_elements"]),
             ("potential duplicates", s["potential_duplicates"]), ("geometric inconsistencies", s["geometric_inconsistencies"]),
             ("corrections validated", s["corrections_validated"]), ("corrections applied", s["corrections_applied"]),
             ("corrections rejected", s["corrections_rejected"]), ("manual review items", s["manual_review_items"])]
    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
             f"<title>Layer 3 report</title><style>{CSS}</style></head><body><main>",
             f"<h1>Layer 3 inspection · {_e(report['drawing'])}</h1>",
             f"<p class=muted>method {_e(report['method'])} · mode <b>{_e(report['mode'])}</b> · vision model: "
             f"{_e(model.get('model') or 'none')} ({'used' if report['vision_used'] else 'not used: deterministic checks only'})"
             f" · units {_e(report['units'])} · {report['timings_s'].get('total', 0)} s</p>",
             "<div class=grid>" + "".join(f"<div class=stat><b>{_e(v)}</b>{_e(k)}</div>" for k, v in stats) + "</div>"]
    if report.get("errors"):
        parts.append("<div class=card><b>Stages that failed (partial report)</b><ul>"
                     + "".join(f"<li>{_e(x)}</li>" for x in report["errors"]) + "</ul></div>")
    ov = report.get("overview") or {}
    if ov.get("images", {}).get("overlay"):
        parts.append(f"<h2>Overview</h2><div class=ov><img src='{_e(_rel(ov['images']['overlay'], base))}' alt='overview overlay'></div>"
                     "<p class=muted>Grey: original · green: reconstructed walls · yellow: uncertain · red: original lines "
                     "no element explains · blue: openings · magenta: conflicts / hypotheses · orange: rooms.</p>")
    # corrections
    parts.append("<h2>Corrections</h2>")
    if report["corrections"]:
        rows = []
        for c in report["corrections"]:
            ok = c["status"] == "validated"
            cb = f"<input type=checkbox class=appr value='{_e(c['correction_id'])}'>" if ok else ""
            conf = c.get("confidence") or {}
            rows.append(f"<tr><td>{cb}</td><td>{_e(c['correction_id'])}</td><td><b>{_e(c['operation'])}</b> "
                        f"{_e(', '.join(c['target_element_ids']))}</td><td>{_e(c['geometry_status'])}</td>"
                        f"<td>{_e(conf.get('combined'))} <span class=muted>({_e(conf.get('band'))}; model {_e(conf.get('model'))}, "
                        f"CAD {_e(conf.get('geometric_support'))})</span></td><td>{_e(c.get('action'))}</td>"
                        f"<td><span class='badge b-{_e(c['status'])}'>{_e(c['status'])}</span> <span class=muted>"
                        f"{_e((c.get('status_reason') or '')[:220])}</span></td></tr>")
        parts.append("<div class=tablewrap><table><tr><th></th><th>id</th><th>operation</th><th>geometry</th><th>confidence</th>"
                     "<th>action</th><th>status</th></tr>" + "".join(rows) + "</table></div>"
                     "<p><button onclick='dl()'>Download approvals</button> <span class=muted>then: "
                     f"<code>python -m layer3 approve {_e(os.path.basename(report['outputs']['report_json']) if report.get('outputs') else 'report.json')} "
                     "--approvals approvals.json</code></span></p>")
    else:
        parts.append("<p class=muted>No corrections proposed.</p>")
    # findings
    order = {"error": 0, "possible_error": 1, "uncertain": 2, "not_reviewed": 3, "intentional": 4}
    F = sorted(report["findings"], key=lambda f: (order.get(f["verdict"], 5), -(f.get("combined_confidence") or 0)))
    parts.append(f"<h2>Findings ({len(F)})</h2>")
    for f in F:
        pc = f.get("proposed_correction") or {}
        c = corr.get(pc.get("correction_id"))
        loc = f["location"]
        where = (f"DXF ({loc['x']}, {loc['y']}) · {loc['precision']}" if loc.get("x") is not None else "location unknown")
        conf = f"model {f['confidence']:.2f}" if f.get("confidence") is not None else "no model answer"
        if f.get("combined_confidence") is not None:
            conf += f" · combined {f['combined_confidence']:.2f}"
        src = ", ".join(f"{s['handle']} ({s['type']}, {s['layer']})" for s in f["source_entities"][:6])
        parts.append(
            f"<div class=card><div><span class='badge b-{_e(f['verdict'])}'>{_e(f['verdict'])}</span>"
            f"<b>{_e(f['issue_type'])}</b> · {_e(f['category'])} · <span class=muted>{_e(f['finding_id'])} · "
            f"{_e(f['inspection_type'])} · {_e(f['origin'])}</span></div>"
            f"<p>{_e(f['description'])}</p>{_imgs(f.get('images'), base)}"
            f"<p class=muted>{_e(where)} · {_e(conf)} · elements {_e(', '.join(f['reconstructed_element_ids']) or '—')}"
            f"{' · DXF handles ' + _e(src) if src else ''}</p>"
            + _list("Original CAD evidence", f["original_cad_evidence"]) + _list("Reconstructed geometry", f["reconstructed_evidence"])
            + _list("Model's observations", f.get("model_evidence"))
            + (f"<p><b>Proposed correction:</b> {_e(c['operation'])} {_e(', '.join(c['target_element_ids']))} — "
               f"<span class='badge b-{_e(c['status'])}'>{_e(c['status'])}</span> {_e(c.get('status_reason') or '')}</p>"
               if c else (f"<p><b>Model suggestion:</b> {_e(pc.get('operation'))}</p>" if pc.get("operation") not in (None, "NONE", "CONFIRM") else ""))
            + (f"<details><summary class=muted>explanation</summary><pre>{_e(f['explanation'])}</pre></details>" if f.get("explanation") else "")
            + "</div>")
    parts.append("<h2>Inspection requests</h2><div class=tablewrap><table><tr><th>stage</th><th>requests</th><th>completed</th>"
                 "<th>cached</th><th>invalid</th><th>failed</th><th>skipped</th><th>s</th></tr>"
                 + "".join(f"<tr><td>{_e(k)}</td>" + "".join(f"<td>{_e(v[x])}</td>" for x in
                                                             ("requests", "completed", "cached", "invalid", "failed", "skipped", "seconds")) + "</tr>"
                           for k, v in (report.get("inspection_summary") or {}).items()) + "</table></div>")
    parts.append(f"<details><summary>Timings, model capabilities, prompt versions</summary><pre>"
                 f"{_e(json.dumps({'timings_s': report['timings_s'], 'model': model, 'prompts': report['prompt_versions'], 'discrepancy': report['discrepancy']}, indent=1, default=str))}</pre></details>")
    parts.append("""<script>
function dl(){const ids=[...document.querySelectorAll('.appr:checked')].map(c=>c.value);
const b=new Blob([JSON.stringify({format:'layer3-approvals',approve:ids},null,1)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='approvals.json';a.click();}
</script></main></body></html>""")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(parts))
