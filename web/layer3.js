/* Layer 3 panel: verification of the current result by a LOCAL vision model, through the local API of
   `python -m sympoint_converter web` (layer3/web_api.py). The page sends the drawing, the method and its current
   corrections; the server re-runs the same pipeline in CPython, runs Layer 3 and streams its findings. Approved
   corrections come back as a complete corrections file that this page loads and re-runs itself.
   On a plain static server (GitHub Pages, http.server) the API is missing and the panel says how to start it. */

const API = "/api/layer3/";
const STORE = "cad2d3d.layer3";
const SETTINGS_VERSION = 2;          // 2: chunks replace rooms / wall strips as the main inspection
const DEFAULTS = { provider: "lmstudio", base_url: "http://localhost:1234", model: "", mode: "suggest",
  chunk_size: 5, max_chunks: 30, skip_clean: true, no_think: false, answer_tokens: 700,
  max_rooms: 3, max_wall_tiles: 6, max_door_candidates: 10, max_window_candidates: 10,
  overview: false, chunks: true, leftovers: true, rooms: false, walls: false,
  show: { error: true, possible_error: true, uncertain: true, not_reviewed: true, intentional: false } };
const CHUNK_STYLE = { queued: "#9aa3b2", running: "#1f5fd6", done: "#2e7d32", invalid: "#c62828", failed: "#c62828",
  skipped: "#9aa3b2", over_limit: "#c9a400", clean: "#d5d9e3" };
const VERDICT_COLOUR = { error: "#d32f2f", possible_error: "#ef6c00", uncertain: "#c9a400", not_reviewed: "#7e57c2",
  intentional: "#2e7d32" };
const PORT_OF = { lmstudio: "http://localhost:1234", ollama: "http://localhost:11434", openai_compatible: "http://localhost:8080" };
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// what the statuses mean for a person (internal names stay in the report)
const STATUS_LABEL = { validated: "passes checks", proposed: "needs exact geometry", rejected: "refused", rolled_back: "refused (trial)",
  applied: "applied", approved: "approved" };
const statusLabel = (s) => STATUS_LABEL[s] || s;
const OP_LABEL = { ADD_WALL: "add wall", REMOVE_FALSE_WALL: "remove wall", MOVE_WALL: "move wall", MERGE_WALL_SEGMENTS: "merge walls",
  SPLIT_WALL: "open the wall (cut a part)", RECONNECT_WALL: "extend wall to the next one", ADD_DOOR: "add door", ADD_WINDOW: "add window",
  REMOVE_FALSE_OPENING: "close opening (wall runs through)", MOVE_DOOR: "move door", MOVE_WINDOW: "move window",
  RESIZE_OPENING: "resize opening", RECLASSIFY_OPENING: "re-type opening", SPLIT_ROOM: "split room", MERGE_ROOM: "merge rooms",
  REPAIR_ROOM_BOUNDARY: "repair room boundary", RECLASSIFY_ROOM: "re-type room" };
const opLabel = (c) => `${OP_LABEL[c.operation] || c.operation} ${c.targets.join(", ")}${c.value ? ` → ${c.value}` : ""}`;
const OPENING_ID = /^(manual_)?(door|window|opening)_\d+/;

function b64(buf) {
  const bytes = new Uint8Array(buf);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
async function api(path, body) {
  const r = await fetch(API + path, body === undefined ? { cache: "no-store" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  let j = null;
  try { j = await r.json(); } catch { /* not JSON: no API here */ }
  if (!r.ok || j === null) {
    const e = new Error((j && j.error) || `the server answered ${r.status}`);
    e.status = r.status; e.job = j && j.job;
    throw e;
  }
  return j;
}

export class Layer3Panel {
  constructor(app) {
    this.app = app;                    // { root, getRun, world, zoomTo, select, applyCorrections, setStatus }
    this.s = { ...DEFAULTS };
    try {
      const st = JSON.parse(localStorage.getItem(STORE) || "{}"), saved = st.settings || {};
      if ((st.v || 1) < SETTINGS_VERSION)        // settings of the first version: rooms / wall strips on (slow)
        for (const k of ["overview", "rooms", "walls", "doors", "windows", "consistency", "max_rooms", "max_wall_tiles"]) delete saved[k];
      Object.assign(this.s, saved); this.lastJob = st.job || null;
    } catch { /* private mode */ }
    this.s.show = { ...DEFAULTS.show, ...(this.s.show || {}) };
    this.available = null; this.problem = null;
    this.job = null; this.st = null; this.logNext = 0; this.log = []; this.models = [];
    this.current = null; this.signature = null; this.checked = new Set(); this.busy = false;
    this.render();
    this.ping();
  }
  save() { try { localStorage.setItem(STORE, JSON.stringify({ v: SETTINGS_VERSION, settings: this.s, job: this.job || this.lastJob })); } catch { /* private mode */ } }

  // ---------------------------------------------------------------- server
  async ping() {
    try {
      const p = await api("ping");
      this.available = p.ok; this.problem = p.problem;
    } catch { this.available = false; this.problem = null; }
    if (this.available && this.lastJob && !this.job) {        // a run from before a page refresh
      try { this.job = this.lastJob; this.signature = null; await this.poll(true); } catch { this.job = null; }
    }
    this.render();
  }
  modelCfg() {
    const s = this.s;
    return { provider: s.provider, base_url: s.base_url, model: s.model, no_think: !!s.no_think };
  }
  async findModels() {
    this.msg = "asking the model server…"; this.render();
    try {
      const c = await api("check", { model: { ...this.modelCfg(), model: "" } });
      this.models = c.available_models || [];
      if (!this.s.model && c.model) this.s.model = c.model;
      const vm = c.vision_models;
      const sel = this.s.model;
      this.msg = !c.reachable ? "cannot reach the model server: " + (c.errors[0] || "") + " — is it running?"
        : `${c.available_models.length} model(s)` + (vm ? `; vision (vlm) models: ${vm.join(", ") || "none"}` : "; the server does not say which models see images")
          + (sel && vm && !vm.includes(sel) ? ` — ${sel} is NOT listed as a vision model: it cannot see the chunk images` : "")
          + (c.errors.length ? " · " + c.errors.join("; ") : "");
      this.msgOk = c.reachable && !(sel && vm && !vm.includes(sel));
      this.save();
    } catch (e) { this.msg = e.message; this.msgOk = false; }
    this.render();
  }
  async testModel() {
    this.probe = { busy: true }; this.render();
    try { this.probe = await api("probe", { model: this.modelCfg(), chunks: { max_output_tokens: +this.s.answer_tokens || 700 } }); }
    catch (e) { this.probe = { errors: [e.message] }; }
    this.render();
  }
  probeHtml() {
    const c = this.probe;
    if (c.busy) return `<p class="small muted">Testing the model (one tiny image)…</p>`;
    const p = c.probe || {}, u = p.usage || {};
    const yes = (v) => (v ? "<b class='ok'>yes</b>" : v === false ? "<b class='err'>no</b>" : "?");
    return `<div class="l3card small"><b>Model test</b> · ${esc(c.model || "no model")}
      <br>reachable ${yes(c.reachable)} · vision model ${yes(c.vision)} · sees the image ${yes(p.passed)} · valid JSON ${yes(p.json_ok)}
      ${p.seconds != null ? `<br>${(+p.seconds).toFixed(1)} s · ${p.attempts} attempt(s)` : ""}${u.prompt_tokens != null ? ` · ${u.prompt_tokens} in / ${u.output_tokens} out tokens` : ""}${u.thinking_chars ? ` · ${u.thinking_chars} chars of hidden thinking` : ""}
      ${(p.errors || []).concat(c.errors || []).length ? `<br><span class="err">${esc((p.errors || []).concat(c.errors || []).join(" · "))}</span>` : ""}
      ${p.raw != null ? `<details><summary class="muted">its answer</summary><pre class="mono small">${esc(p.raw || "(empty)")}</pre></details>` : ""}
      ${p.passed ? `<br><span class="ok">The model can do the chunk checks.</span>` : `<br>${c.vision === false ? "Pick a model whose type is <b>vlm</b> in LM Studio." : "Fix this before running chunks."}`}</div>`;
  }
  sig(run) { return JSON.stringify([run.fileName, run.method, run.corrections]); }
  async start() {
    const run = this.app.getRun();
    if (!run.fileBytes || !run.method) { alert("Load a drawing first."); return; }
    if (run.method === "compare") { alert("Choose which result to check (Approach 1 / Approach 2) first."); return; }
    const s = this.s;
    const cfg = { model: this.modelCfg(), mode: s.mode,
      chunks: { size_m: +s.chunk_size, max_chunks: +s.max_chunks, skip_clean: !!s.skip_clean, max_output_tokens: +s.answer_tokens || 700 },
      limits: { max_rooms: +s.max_rooms, max_wall_tiles: +s.max_wall_tiles, max_door_candidates: +s.max_door_candidates,
        max_window_candidates: +s.max_window_candidates },
      stages: { overview: s.overview, chunks: s.chunks, rooms: s.rooms, walls: s.walls,
        doors: s.leftovers, windows: s.leftovers, consistency: s.leftovers } };
    this.busy = true; this.render();
    try {
      const j = await api("start", { file_name: run.fileName, dxf_b64: b64(run.fileBytes), method: run.method,
        corrections: run.corrections, sympoint: run.sympoint, config: cfg });
      this.job = j.job; this.signature = this.sig(run); this.st = null; this.log = []; this.logNext = 0;
      this.checked = new Set(); this.current = null; this.save();
      this.timer = setInterval(() => this.poll().catch(() => {}), 1200);
      await this.poll();
    } catch (e) {
      if (e.status === 409 && e.job) { this.job = e.job; this.timer = setInterval(() => this.poll().catch(() => {}), 1200); }
      else alert("Layer 3 could not start: " + e.message);
    } finally { this.busy = false; this.render(); }
  }
  async poll(once = false) {
    if (!this.job) return;
    const st = await api(`status?job=${this.job}&log=${this.logNext}`);
    this.st = st; this.log.push(...st.log); this.logNext = st.log_next;
    if (["done", "failed"].includes(st.state) || once) {
      clearInterval(this.timer); this.timer = null;
      if (st.state === "done" && st.applied && !once) this.app.setStatus(`Layer 3 applied ${st.applied} correction(s) on its copy: press “Load result” in the Layer 3 panel`);
    }
    this.render(); this.drawMarkers();
  }
  async stop() { if (this.job) { try { await api("stop", { job: this.job }); } catch (e) { alert(e.message); } } }
  stale() {
    const run = this.app.getRun();
    return !this.signature || this.signature !== this.sig(run);
  }
  async approve(ids) {
    if (!ids.length) return;
    if (this.stale()) { alert("The drawing, method or corrections changed since this check: run the check again before applying."); return; }
    this.busy = true; this.msg = `validating and applying ${ids.length} correction(s) on the server…`; this.msgOk = true; this.render();
    try {
      const r = await api("approve", { job: this.job, ids });
      const ok = r.results.filter((x) => x.status === "applied").length;
      const bad = r.results.filter((x) => x.status !== "applied");
      this.msg = `${ok} applied` + (bad.length ? `, ${bad.length} refused: ` + bad.map((x) => `${x.correction_id} (${x.reason || x.status})`).join("; ") : "");
      this.msgOk = !bad.length;
      if (ok) await this.loadCorrections(r.corrections);
      await this.poll(true);
    } catch (e) { this.msg = "apply failed: " + e.message; this.msgOk = false; }
    finally { this.busy = false; this.render(); }
  }
  async loadCorrections(c) {
    await this.app.applyCorrections(c);
    this.signature = this.sig(this.app.getRun());       // the page now shows exactly the checked result + the fixes
    this.checked = new Set();
  }

  // ---------------------------------------------------------------- 2D markers
  visible(f) { return this.s.show[f.verdict] !== false; }
  drawMarkers() {
    const world = this.app.world();
    if (!world) return;
    for (const id of ["#l3marks", "#l3chunks"]) { const old = world.querySelector(id); if (old) old.remove(); }
    if (!this.st || !this.st.findings) return;
    const NS = "http://www.w3.org/2000/svg";
    const gc = document.createElementNS(NS, "g");             // the chunks, coloured by state while the run goes
    gc.setAttribute("id", "l3chunks");
    for (const c of this.st.chunks || []) {
      if (c.state === "empty") continue;
      const [x0, y0, x1, y1] = c.core, col = CHUNK_STYLE[c.state] || "#9aa3b2";
      const r = document.createElementNS(NS, "rect");
      Object.entries({ x: x0, y: -y1, width: x1 - x0, height: y1 - y0, class: `l3chunk st-${c.state}`, stroke: col })
        .forEach(([a, v]) => r.setAttribute(a, v));
      const tt = document.createElementNS(NS, "title");
      tt.textContent = `${c.id}: ${c.state}${c.questions ? ` · ${c.questions} question(s)` : ""}${c.seconds != null ? ` · ${c.seconds.toFixed(1)} s` : ""}`;
      r.appendChild(tt);
      gc.appendChild(r);
    }
    world.appendChild(gc);
    const g = document.createElementNS(NS, "g");
    g.setAttribute("id", "l3marks");
    this.st.findings.forEach((f, k) => {
      if (!f.bbox || !this.visible(f)) return;
      const [x0, y0, x1, y1] = f.bbox;
      const r = document.createElementNS(NS, "rect");
      Object.entries({ x: x0, y: -y1, width: x1 - x0, height: y1 - y0, class: "l3mark" + (this.current === f.id ? " on" : ""),
        stroke: VERDICT_COLOUR[f.verdict] || "#555", "data-f": f.id }).forEach(([a, v]) => r.setAttribute(a, v));
      const t = document.createElementNS(NS, "text");
      Object.entries({ x: x0, y: -y1 - 0.08, class: "l3num", fill: VERDICT_COLOUR[f.verdict] || "#555", "data-f": f.id })
        .forEach(([a, v]) => t.setAttribute(a, v));
      t.textContent = String(k + 1);
      r.addEventListener("click", (ev) => { ev.stopPropagation(); this.show(f.id, false); });
      t.addEventListener("click", (ev) => { ev.stopPropagation(); this.show(f.id, false); });
      g.appendChild(r); g.appendChild(t);
    });
    world.appendChild(g);
  }
  show(id, zoom = true) {
    const f = this.st && this.st.findings.find((x) => x.id === id);
    if (!f) return;
    this.current = id;
    if (zoom && f.bbox) this.app.zoomTo(f.bbox);
    const sel = f.elements.find((e) => this.app.has(e));
    if (sel) this.app.select(sel);
    this.render(); this.drawMarkers();
    const card = this.app.root.querySelector(".l3card");
    if (card) card.scrollIntoView({ block: "nearest" });
  }

  // ---------------------------------------------------------------- panel
  render() {
    const R = this.app.root, s = this.s, st = this.st;
    const body = R.querySelector(".l3body");
    const badge = R.querySelector(".l3badge");
    if (badge) badge.textContent = st && st.findings ? st.findings.filter((f) => f.verdict !== "intentional").length : "–";
    if (this.available === null) { body.innerHTML = "<p class='small muted'>Looking for the Layer 3 service…</p>"; return; }
    if (!this.available) {
      body.innerHTML = this.problem ? `<p class="small err">${esc(this.problem)}</p>`
        : `<p class="small muted">Layer 3 runs on your computer, next to this page. Start the page with
          <code>python -m sympoint_converter web</code> (after <code>pip install -r requirements-layer3.txt</code>)
          to use it. A local vision model (LM Studio or Ollama) does the checking.</p>
          <div class="row"><button class="btn small" data-do="ping">Check again</button></div>`;
      this.bind(); return;
    }
    const running = st && ["queued", "layer2", "running"].includes(st.state);
    const rq = st && st.requests;
    const pct = rq && rq.planned ? Math.round(100 * rq.done / rq.planned) : (st && st.state === "done" ? 100 : 0);
    const run = this.app.getRun(), stale = st && st.state === "done" && this.stale();
    const F = (st && st.findings) || [];
    const shown = F.map((f, k) => [f, k]).filter(([f]) => this.visible(f));
    const counts = {};
    for (const f of F) counts[f.verdict] = (counts[f.verdict] || 0) + 1;
    const cur = F.find((f) => f.id === this.current);
    const validated = F.filter((f) => f.correction && f.correction.status === "validated");
    body.innerHTML = `
      <div class="aigrid small">
        <label>model server <select data-s="provider">${["lmstudio", "ollama", "openai_compatible", "selftest", "none"].map((p) =>
          `<option value="${p}" ${s.provider === p ? "selected" : ""}>${{ lmstudio: "LM Studio", ollama: "Ollama", openai_compatible: "OpenAI-compatible", selftest: "self-test: scripted answers (no model)", none: "none (geometry checks only)" }[p]}</option>`).join("")}</select></label>
        ${s.provider === "selftest" ? `<p class="small muted">Self-test: every question is answered "yes" by a script, so you can check that
          findings become corrections, pass the checks and reach <i>Manual corrections</i> when you apply them. Nothing is judged.</p>` : ""}
        ${s.provider === "none" || s.provider === "selftest" ? "" : `<label>address <input data-s="base_url" type="text" spellcheck="false" value="${esc(s.base_url)}"></label>
        <label>model <select data-s="model"><option value="">(the loaded vision model)</option>${[...new Set([s.model, ...this.models].filter(Boolean))].map((m) =>
          `<option ${m === s.model ? "selected" : ""}>${esc(m)}</option>`).join("")}</select></label>`}
        <label>mode <select data-s="mode">${[["suggest", "suggest only (never changes the result)"], ["manual", "suggest, I approve"], ["auto", "apply strong corrections that pass the checks"]].map(([v, t]) =>
          `<option value="${v}" ${s.mode === v ? "selected" : ""}>${t}</option>`).join("")}</select></label>
      </div>
      ${s.provider === "none" || s.provider === "selftest" ? "" : `<div class="row"><button class="btn small" data-do="models">Find models</button>
        <button class="btn small" data-do="probe" title="One tiny image, a two-word JSON answer: does the model see images, answer JSON, how fast, is it cut off?">Test model</button></div>`}
      ${this.probe ? this.probeHtml() : ""}
      ${this.msg ? `<div class="small ${this.msgOk ? "ok" : "err"}">${esc(this.msg)}</div>` : ""}
      <details class="l3limits"><summary class="small">what to check (limits per run)</summary>
        <div class="l3grid small">
          <label title="Side of a chunk's core in the drawing. Smaller: more detail, more requests">chunk size (m) <input data-s="chunk_size" type="number" min="2" max="20" step="0.5" value="${s.chunk_size}"></label>
          <label>max chunks <input data-s="max_chunks" type="number" min="0" max="500" value="${s.max_chunks}"></label>
          <label title="Answer length limit per chunk. Reasoning ('thinking') models need more (e.g. 4000) or 'no hidden thinking'">max answer tokens <input data-s="answer_tokens" type="number" min="200" max="32000" step="100" value="${s.answer_tokens}"></label>
        </div>
        <div class="small">
          <label title="Chunks where the geometry checks found nothing and every element is certain are not sent"><input type="checkbox" data-b="skip_clean" ${s.skip_clean ? "checked" : ""}> skip chunks with nothing to check</label><br>
          <label title="Adds /no_think: Qwen3-style reasoning models then answer at once instead of thinking for minutes (other models ignore it)"><input type="checkbox" data-b="no_think" ${s.no_think ? "checked" : ""}> short answers: no hidden thinking</label><br>
          <label><input type="checkbox" data-b="chunks" ${s.chunks ? "checked" : ""}> chunks</label>
          <label title="One picture of the whole floor first; chunks it points at are checked even when clean"><input type="checkbox" data-b="overview" ${s.overview ? "checked" : ""}> overview first</label>
          <label title="Questions that did not fit into their chunk (more than 8 in one chunk, or chunks over the limit): one request each"><input type="checkbox" data-b="leftovers" ${s.leftovers ? "checked" : ""}> leftover questions</label></div>
        <details><summary class="small muted">older stages (slow: large requests)</summary>
          <div class="small"><label><input type="checkbox" data-b="rooms" ${s.rooms ? "checked" : ""}> rooms</label>
            <label><input type="checkbox" data-b="walls" ${s.walls ? "checked" : ""}> wall strips</label></div>
          <div class="l3grid small">
            <label>rooms <input data-s="max_rooms" type="number" min="0" max="200" value="${s.max_rooms}"></label>
            <label>wall strips <input data-s="max_wall_tiles" type="number" min="0" max="500" value="${s.max_wall_tiles}"></label>
            <label>door questions <input data-s="max_door_candidates" type="number" min="0" max="300" value="${s.max_door_candidates}"></label>
            <label>window questions <input data-s="max_window_candidates" type="number" min="0" max="300" value="${s.max_window_candidates}"></label></div></details>
        <p class="small muted">One request per chunk (all its questions together). The log shows the seconds and tokens of each request.</p>
      </details>
      <div class="row"><button class="btn primary" data-do="start" ${running || this.busy || !run.fileBytes ? "disabled" : ""}>Check ${run.method === "sympoint" ? "approach 2" : "approach 1"} result</button>
        <button class="btn" data-do="stop" ${running ? "" : "disabled"}>Stop</button>
        ${st && st.report_url ? `<a class="btn small" href="${esc(st.report_url)}" target="_blank" rel="noopener">Full report</a>` : ""}</div>
      ${st ? `<div class="small">${esc(st.state === "done" ? `Done in ${st.elapsed_s} s${st.vision_used ? ` · model ${st.model}` : " · no model used: geometry checks only"}`
        : st.state === "failed" ? "Failed: " + (st.error || "") : `${st.stage || st.state}… ${st.elapsed_s} s`)}
        ${st.chunks && st.chunks.length ? ` · chunks ${st.chunks.filter((c) => ["done", "invalid", "failed", "skipped"].includes(c.state)).length}/${st.chunks.filter((c) => !["empty", "clean", "over_limit"].includes(c.state)).length}` : ""}
        ${rq ? ` · requests ${rq.done}/${rq.planned}${rq.cached ? ` (${rq.cached} cached)` : ""}${rq.invalid ? ` · ${rq.invalid} invalid` : ""}${rq.failed ? ` · ${rq.failed} failed` : ""}${rq.skipped ? ` · ${rq.skipped} skipped` : ""}` : ""}</div>
        <div class="l3bar"><i style="width:${pct}%"></i></div>
        <details class="l3log"><summary class="small muted">log</summary><pre class="mono small">${esc(this.log.slice(-60).join("\n"))}</pre></details>` : ""}
      ${st && (st.chunks || []).some((c) => c.error) ? `<div class="small err">The model's answer could not be used for
        ${(st.chunks || []).filter((c) => c.error).length} chunk(s): their findings are geometry-only ("not reviewed").
        ${(st.chunks || []).filter((c) => c.error).slice(0, 3).map((c) => `<details><summary>${esc(c.id)}: ${esc(c.error.slice(0, 140))}</summary>
          <pre class="mono small">${esc(c.answer || "(empty answer)")}</pre></details>`).join("")}</div>` : ""}
      ${stale ? `<p class="small err">The drawing, method or corrections changed since this check: its findings may not match any more. Run it again before applying.</p>` : ""}
      ${st && st.state === "done" && st.applied ? `<div class="row"><button class="btn primary small" data-do="loadauto" ${stale ? "disabled" : ""}>Load result (${st.applied} correction(s) applied by Layer 3)</button></div>` : ""}
      ${F.length ? `<div class="l3filter small">${Object.keys(VERDICT_COLOUR).map((v) =>
        `<label style="color:${VERDICT_COLOUR[v]}"><input type="checkbox" data-v="${v}" ${s.show[v] !== false ? "checked" : ""}> ${v.replace("_", " ")} (${counts[v] || 0})</label>`).join(" ")}</div>` : ""}
      ${cur ? this.card(cur, F.indexOf(cur) + 1, stale) : ""}
      ${validated.length ? `<div class="row"><button class="btn primary small" data-do="apply" ${this.busy || stale || !this.checked.size ? "disabled" : ""}>Apply ${this.checked.size} selected</button>
        <button class="btn small" data-do="all" title="corrections that pass the geometry checks (this says nothing about whether the model reviewed them)">select all ${validated.length} that pass checks</button></div>` : ""}
      <div class="l3list">${shown.map(([f, k]) => this.row(f, k + 1)).join("") || (st && st.state === "done" ? "<p class='small muted'>No findings to show.</p>" : "")}</div>`;
    this.bind();
  }
  row(f, n) {
    const c = f.correction;
    const box = c && c.status === "validated" ? `<input type="checkbox" data-ap="${esc(c.id)}" ${this.checked.has(c.id) ? "checked" : ""} title="select to apply">` : "";
    return `<div class="l3row ${this.current === f.id ? "on" : ""}" data-f="${esc(f.id)}">
      <span class="l3n" style="background:${VERDICT_COLOUR[f.verdict] || "#555"}">${n}</span>
      <span class="l3t"><b>${esc(f.issue.replace(/_/g, " "))}</b> <span class="muted">${esc(f.category)} · ${esc(f.stage)}</span><br>
      <span class="small">${esc(f.description.slice(0, 110))}${f.description.length > 110 ? "…" : ""}</span>
      ${c ? `<br><span class="small">${box} ${esc(opLabel(c))} <span class="l3st st-${esc(c.status)}">${esc(statusLabel(c.status))}</span>${c.combined != null ? ` · ${(+c.combined).toFixed(2)}` : ""}</span>` : ""}</span>
      <span class="small mono">${f.confidence != null ? (+f.confidence).toFixed(2) : "–"}</span></div>`;
  }
  card(f, n, stale) {
    const c = f.correction, im = f.images || {};
    const imgs = ["original", "reconstructed", "overlay"].filter((k) => im[k]).map((k) =>
      `<figure><a href="${esc(im[k])}" target="_blank" rel="noopener"><img src="${esc(im[k])}" alt="${k}"></a><figcaption>${k}</figcaption></figure>`).join("");
    const li = (xs) => xs.filter(Boolean).slice(0, 6).map((x) => `<li>${esc(x)}</li>`).join("");
    return `<div class="l3card"><div><span class="l3n" style="background:${VERDICT_COLOUR[f.verdict] || "#555"}">${n}</span>
        <b>${esc(f.issue.replace(/_/g, " "))}</b> · <span style="color:${VERDICT_COLOUR[f.verdict]}">${esc(f.verdict.replace("_", " "))}</span>
        <span class="muted small">${esc(f.origin)}</span></div>
      <p class="small">${esc(f.description)}</p>
      ${imgs ? `<div class="l3imgs">${imgs}</div>` : ""}
      ${f.decision ? `<p class="small">Model: <b>${esc(f.decision)}</b> — it is <b>${esc(f.element_type || "?")}</b> (confidence ${(+f.confidence).toFixed(2)})</p>` : ""}
      ${f.model_evidence.length ? `<div class="small"><b>What the model saw</b><ul>${li(f.model_evidence)}</ul></div>` : ""}
      ${f.cad_evidence.length ? `<div class="small"><b>CAD evidence</b><ul>${li(f.cad_evidence)}</ul></div>` : ""}
      <p class="small muted">elements ${esc(f.elements.join(", ") || "—")} · DXF handles ${esc(f.handles.join(", ") || "—")} · DXF (${esc(f.dxf.join(", "))}) ${esc(f.precision || "")}</p>
      ${f.origin === "deterministic" ? `<p class="small muted">Not reviewed by the model: found by the geometry checks only.</p>` : ""}
      ${c ? `<p class="small"><b>Correction:</b> ${esc(opLabel(c))} · <span class="l3st st-${esc(c.status)}">${esc(statusLabel(c.status))}</span>
          · ${esc(c.band || "")} ${c.combined != null ? (+c.combined).toFixed(2) : ""} · geometry ${esc(c.geometry)}${c.reason ? `<br><span class="muted">${esc(c.reason)}</span>` : ""}</p>
        ${c.status === "validated" ? `<div class="row"><button class="btn primary small" data-do="one" data-id="${esc(c.id)}" ${stale || this.busy ? "disabled" : ""}>Apply this correction</button></div>` : ""}`
      : (f.proposed_operation && !["NONE", "CONFIRM"].includes(f.proposed_operation) ? `<p class="small muted">Model suggestion: ${esc(f.proposed_operation)} (no exact geometry: review by hand)</p>` : "")}
      ${(() => { const op = f.elements.find((e) => OPENING_ID.test(e) && this.app.has(e));
        return op ? `<div class="row"><button class="btn small" data-do="close" data-id="${esc(op)}" ${this.busy ? "disabled" : ""}
          title="Your decision: ${esc(op)} is not an opening; the wall runs through it (a manual correction, re-run at once)">Close ${esc(op)} (wall runs through)</button></div>` : ""; })()}
      ${f.explanation ? `<details><summary class="small muted">explanation</summary><pre class="mono small">${esc(f.explanation)}</pre></details>` : ""}</div>`;
  }
  bind() {
    const R = this.app.root;
    const on = (sel, ev, fn) => R.querySelectorAll(sel).forEach((e) => e.addEventListener(ev, fn));
    on('[data-do="ping"]', "click", () => this.ping());
    on('[data-do="models"]', "click", () => this.findModels());
    on('[data-do="probe"]', "click", () => this.testModel());
    on('[data-do="start"]', "click", () => this.start());
    on('[data-do="stop"]', "click", () => this.stop());
    on('[data-do="apply"]', "click", () => this.approve([...this.checked]));
    on('[data-do="one"]', "click", (ev) => this.approve([ev.currentTarget.dataset.id]));
    on('[data-do="all"]', "click", () => { for (const f of this.st.findings) if (f.correction && f.correction.status === "validated") this.checked.add(f.correction.id); this.render(); });
    on('[data-do="close"]', "click", async (ev) => {
      const id = ev.currentTarget.dataset.id, c = JSON.parse(JSON.stringify(this.app.getRun().corrections || {}));
      c.status_overrides = { ...(c.status_overrides || {}), [id]: "REJECTED" };
      this.busy = true; this.msg = `closing ${id}: the wall runs through it…`; this.msgOk = true; this.render();
      try { await this.loadCorrections(c); this.msg = `${id} closed (manual correction; Undo last reverts it)`; }
      catch (e) { this.msg = e.message; this.msgOk = false; }
      finally { this.busy = false; this.render(); }
    });
    on('[data-do="loadauto"]', "click", async () => { if (this.st.corrections_full) { await this.loadCorrections(this.st.corrections_full); this.render(); } });
    on("[data-s]", "change", (ev) => {
      const k = ev.currentTarget.dataset.s, v = ev.currentTarget.value;
      if (k === "provider" && PORT_OF[v] && Object.values(PORT_OF).includes(this.s.base_url)) this.s.base_url = PORT_OF[v];
      if (k === "provider") { this.models = []; this.s.model = ""; this.msg = ""; }
      this.s[k] = v; this.save(); this.render();
    });
    on("[data-b]", "change", (ev) => { this.s[ev.currentTarget.dataset.b] = ev.currentTarget.checked; this.save(); });
    on("[data-v]", "change", (ev) => { this.s.show[ev.currentTarget.dataset.v] = ev.currentTarget.checked; this.save(); this.render(); this.drawMarkers(); });
    on("[data-ap]", "click", (ev) => ev.stopPropagation());
    on("[data-ap]", "change", (ev) => { const id = ev.currentTarget.dataset.ap; if (ev.currentTarget.checked) this.checked.add(id); else this.checked.delete(id); this.render(); });
    on(".l3row", "click", (ev) => this.show(ev.currentTarget.dataset.f));
  }
}
