import { Editor3D } from "./editor3d.js";
import { Validator } from "./validator.js";
import { Layer3Panel } from "./layer3.js";
import { clearSession, debounced, loadSession, saveSession } from "./session.js";

const SVGNS = "http://www.w3.org/2000/svg";
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const BASE = new URL(".", location.href).href;

// ------------------------------------------------------------------ worker RPC
const _py = new URLSearchParams(location.search).get("pyodide");
let worker = null;
let rpcId = 0;
const pending = new Map();
function startWorker() {
  if (worker) worker.terminate();
  worker = new Worker("worker.js" + (_py ? "?pyodide=" + encodeURIComponent(_py) : ""));
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === "progress") { S.lastProgress = m.msg; setLoading(m.msg); return; }
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    m.ok ? p.resolve(m.result) : p.reject(new Error(m.error));
  };
}
startWorker();
$("#cancelJob").addEventListener("click", async () => {
  if (!confirm("Stop processing this drawing? The engine will restart (about 10 s).")) return;
  S.cancelled = true;
  setStatus("Cancelled. Restarting the engine…");
  $("#cancelJob").style.display = "none";
  try { await recoverEngine(); setStatus("Cancelled. Engine ready — you can load another drawing."); }
  catch (e) { setStatus("Engine restart failed: " + e.message); }
  S.busy = false;
});
// A native (GEOS) crash leaves the Python runtime unusable: start a fresh engine.
async function recoverEngine() {
  for (const p of pending.values()) p.reject(new Error("engine restarted"));
  pending.clear();
  S.results = {};       // the Python-side results are gone with the old engine
  startWorker();
  await call("init", { base: BASE });
  setLoading(null);
}
// commands that need the Python engine's state of the drawing (after a restored session it has none yet)
const STATEFUL = new Set(["evaluate", "export_glb", "export_json", "export_report", "export_sqlite", "sp_compare", "sp_evaluate_both",
  "sp_mesh", "rerun", "sp_rerun"]);
async function call(cmd, args = {}, transfer = []) {
  if (S.needsEngine && STATEFUL.has(cmd)) await ensureEngine();
  return callRaw(cmd, args, transfer);
}
function callRaw(cmd, args = {}, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = ++rpcId;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, cmd, args }, transfer);
  });
}

// ------------------------------------------------------------------ state
const S = {
  data: null, model: null, view: null, byId: new Map(), selected: null,
  corrections: emptyCorr(), history: [], fileName: null, fileBytes: null, sampleRef: null,
  tool: "select", draft: [], vb: null, samples: [], busy: false,
  // two extraction methods: "rules" (approach 1) and "sympoint" (approach 2, SymPointV2 on a local GPU)
  method: "rules", show: "rules", results: {}, corrByMethod: {}, spAvailable: false, spCache: new Map(), cancelled: false,
};
const SP_KEY = "cad2d3d.method";
const SPC = { method: "rules", endpoint: "http://127.0.0.1:8790", tile: 20, colour: false, reasoning: true };
try { Object.assign(SPC, JSON.parse(localStorage.getItem(SP_KEY) || "{}")); } catch { /* private mode */ }
function saveSpc() { try { localStorage.setItem(SP_KEY, JSON.stringify(SPC)); } catch { /* private mode */ } }
const METHOD_NAME = { rules: "approach 1 (rules)", sympoint: "approach 2 (SymPointV2)" };
function emptyCorr() {
  return { version: 1, status_overrides: {}, added_walls: [], room_overrides: [], opening_type_overrides: {},
    wall_edits: {}, wall_cuts: [], added_openings: [], opening_edits: {}, added_floors: [], floor_cuts: [] };
}
const POLY_TOOLS = new Set(["room", "addfloor", "cutfloor"]);       // click corners, finish with Enter / double-click
const PICK_TOOLS = new Set(["delete", "closeop"]);                  // click an element

function setStatus(t) { $("#status").textContent = t; }
// loading panel with a live step log, elapsed time and a cancel button for long drawings
let jobStart = null, jobTimer = null, lastStep = null;
function setLoading(msg) {
  if (msg === null) {
    $("#loading").classList.add("hidden");
    clearInterval(jobTimer); jobTimer = null; jobStart = null; lastStep = null;
    return;
  }
  $("#loading").classList.remove("hidden");
  $("#loadingMsg").textContent = msg;
  if (jobStart) {
    const log = $("#loadingLog");
    if (log.lastElementChild) log.lastElementChild.classList.add("done");
    const li = document.createElement("li");
    const t = ((performance.now() - jobStart) / 1000).toFixed(1);
    li.textContent = `[${t}s] ${msg}`;
    log.appendChild(li); log.scrollTop = log.scrollHeight;
    lastStep = performance.now();
  }
}
function startJob(title, cancellable = true) {
  jobStart = performance.now(); lastStep = jobStart;
  $("#loadingLog").innerHTML = "";
  $("#cancelJob").style.display = cancellable ? "inline-block" : "none";
  setLoading(title);
  clearInterval(jobTimer);
  jobTimer = setInterval(() => {
    if (!jobStart) return;
    const total = (performance.now() - jobStart) / 1000, step = (performance.now() - lastStep) / 1000;
    $("#loadingTime").textContent = `elapsed ${total.toFixed(0)} s · current step ${step.toFixed(0)} s` +
      (step > 60 ? " — large drawings can take several minutes in the browser; the engine is still working" : "");
  }, 500);
}
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function fmt(v, d = 2) { return v === null || v === undefined ? "<span class='muted'>unknown</span>" : (typeof v === "number" ? v.toFixed(d) : esc(v)); }
function download(name, data, type) {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ------------------------------------------------------------------ boot
(async function boot() {
  try {
    const info = await call("init", { base: BASE });
    S.samples = info.samples || [];
    const sel = $("#sample");
    for (const s of S.samples) {
      const o = document.createElement("option");
      o.value = s.file; o.textContent = s.title;
      sel.appendChild(o);
    }
    $("#build").textContent = `· engine ${info.version} · built ${info.built}`;
    S.spAvailable = !!info.sympoint;
    initMethodUi();
    setLoading(null);
    setStatus("Ready. Open a DXF file or load a sample.");
    renderBenchmark();
    offerRestore();
    const q = new URLSearchParams(location.search).get("sample");
    if (q) { sel.value = q; loadSample(); }
  } catch (e) {
    setLoading("Failed to start the Python engine: " + e.message + " — reload the page to retry.");
  }
})();

// ------------------------------------------------------------------ session: survive a page refresh
// Saved in the browser a moment after every change (results, corrections, 3D edits, room checks); a refresh
// offers to restore it at once, without re-running anything. The Python engine catches up (once, in the
// background) the first time a command needs it: it processes the saved drawing again, from SymPointV2's
// cached answer (no GPU), and re-applies the corrections; the screen and the 3D edits are not touched.
let validator = null;
let layer3 = null;     // Layer 3 panel (local vision-model verification through python -m sympoint_converter web)
const scheduleSave = debounced(async () => {
  if (!S.fileBytes || !Object.keys(S.results).length || S.restoring) return;
  try {
    await saveSession({ v: 1, fileName: S.fileName, fileBytes: S.fileBytes, sampleRef: S.sampleRef, method: S.method, show: S.show,
      results: S.results, corrByMethod: { ...S.corrByMethod, ...(S.show ? { [S.show]: S.corrections } : {}) }, spCache: [...S.spCache],
      scene: viewer3d.sessionState ? viewer3d.sessionState() : null, checks: validator ? validator.sessionState() : null });
  } catch (e) { console.warn("session not saved:", e); }
});
const spConfig = () => ({ tile_m: +SPC.tile || 20, use_reasoning: SPC.reasoning !== false });
const corrCount = (c) => !!c && JSON.stringify(c) !== JSON.stringify(emptyCorr());
async function ensureEngine() {
  if (!S.needsEngine || !S.fileBytes) return;
  S.needsEngine = false;
  setLoading(`Preparing the engine for ${S.fileName} (once after a restored session)…`);
  try {
    for (const m of Object.keys(S.results)) {
      if (m === "rules") {
        await callRaw("process", { name: S.fileName, bytes: S.fileBytes.slice(0) });
        await spSafe("sp_remember", { method: "rules" });
      } else if (m === "sympoint") {
        const config = spConfig(), resp = S.spCache.get(`${S.fileName}|${S.fileBytes.byteLength}|${config.tile_m}`);
        if (!resp) continue;
        await callRaw("sp_process", { name: S.fileName, bytes: S.fileBytes.slice(0), response: resp, config, safe: false });
      }
      const corr = m === S.show ? S.corrections : S.corrByMethod[m];
      if (corrCount(corr)) {
        await spSafe("sp_activate", { method: m });
        await callRaw(S.spAvailable ? "sp_rerun" : "rerun", { corrections: corr });
      }
    }
    if (S.show) await spSafe("sp_activate", { method: S.show });
  } finally { setLoading(null); }
}
async function restoreSession(s) {
  S.restoring = true;
  try {
    S.fileName = s.fileName; S.fileBytes = s.fileBytes; S.sampleRef = s.sampleRef || null;
    S.results = s.results || {}; S.corrByMethod = s.corrByMethod || {}; S.spCache = new Map(s.spCache || []);
    if (s.method && [...$("#method").options].some((o) => o.value === s.method && !o.disabled)) { S.method = SPC.method = s.method; $("#method").value = s.method; }
    S.show = null; S.needsEngine = true;
    await show(s.show && S.results[s.show] ? s.show : Object.keys(S.results)[0]);
    if (s.scene && viewer3d.restoreSession) viewer3d.restoreSession(s.scene);
    if (s.checks && validator) validator.restoreSession(s.checks);
    if (S.method === "compare" && S.results.rules && S.results.sympoint) $("#tabCompareBtn").style.display = "";
    setStatus(`Restored ${s.fileName} (saved ${new Date(s.savedAt).toLocaleString()})`);
  } finally { S.restoring = false; }
}
async function offerRestore() {
  const s = await loadSession();
  if (!s || !s.fileBytes || !s.results || !Object.keys(s.results).length) return;
  const box = $("#empty2d");
  const edits = s.scene ? s.scene.elements.length : 0, checks = (s.checks || []).length;
  box.innerHTML = `<div>Last session: <b>${esc(s.fileName)}</b> · ${esc(Object.keys(s.results).map((m) => METHOD_NAME[m] || m).join(" + "))}
    · saved ${esc(new Date(s.savedAt).toLocaleString())}${s.scene ? " · edited 3D scene" : ""}${checks ? ` · ${checks} room check(s)` : ""}</div>
    <div style="margin-top:8px"><button id="restoreSession" class="btn primary">Restore last session</button>
    <button id="discardSession" class="btn">Discard</button></div>
    <div class="small muted" style="margin-top:6px">or open a DXF file / load a sample to start something new</div>`;
  $("#restoreSession").addEventListener("click", () => restoreSession(s).catch((e) => alert("Restore failed: " + e.message)));
  $("#discardSession").addEventListener("click", async () => { await clearSession(); box.textContent = "Open a DXF file or load a sample drawing to start."; });
  void edits;
}

// ------------------------------------------------------------------ loading drawings
$("#file").addEventListener("change", async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  if (/\.dwg$/i.test(f.name)) {
    alert("DWG files must be converted to DXF first (ODA File Converter is a desktop program and cannot run in a browser).\n\n" +
      "Use the command line version of this tool (python -m architectural_converter file.dwg), or convert with ODA File Converter / your CAD program (Save As DXF).");
    return;
  }
  S.sampleRef = null;
  await runFile(f.name, await f.arrayBuffer());
  ev.target.value = "";
});
$("#loadSample").addEventListener("click", loadSample);
async function loadSample() {
  const file = $("#sample").value;
  if (!file) return;
  const s = S.samples.find((x) => x.file === file);
  const buf = await (await fetch(BASE + "samples/" + file)).arrayBuffer();
  S.sampleRef = s && s.reference ? s.reference : null;
  await runFile(file, buf);
}

async function runFile(name, buf) {
  if (S.busy) return;
  S.fileName = name; S.fileBytes = buf.slice(0);
  S.results = {}; S.corrByMethod = { rules: emptyCorr(), sympoint: emptyCorr() };
  S.corrections = S.corrByMethod.rules; S.history = [];
  await spSafe("sp_reset");
  $("#tabCompareBtn").style.display = "none";
  await applyMethod();
}

// run what the selected method needs for the loaded drawing (results already computed are kept)
async function applyMethod() {
  updateMethodUi();
  if (!S.fileBytes || S.busy) return;
  const need = S.method === "compare" ? ["rules", "sympoint"] : [S.method];
  if (S.show && S.results[S.show]) await spSafe("sp_activate", { method: S.show });
  for (const m of need) {
    if (S.results[m]) continue;
    if (m === "rules") await runRules(S.fileName, S.fileBytes.slice(0));
    else await runSymPoint(S.fileName, S.fileBytes.slice(0));
  }
  const want = S.method === "compare" ? (S.results.sympoint ? "sympoint" : "rules") : S.method;
  if (S.results[want]) await show(want);
  if (S.method === "compare" && S.results.rules && S.results.sympoint) await renderCompare();
  updateMethodUi();
}

async function runRules(name, buf, disabled = [], safe = false) {
  if (S.busy) return;
  S.busy = true;
  const notes = [...disabled.map((d) => d.replace(/_/g, " ")), ...(safe ? ["safe mode"] : [])];
  startJob(`Approach 1 (rules): analysing ${name} (${(buf.byteLength / 1048576).toFixed(1)} MB)` + (notes.length ? ` — retry: ${notes.join(", ")}` : "") + "…");
  const t0 = performance.now();
  let retry = null;
  try {
    const runtime = {};
    if (disabled.length) runtime.disabled_detectors = disabled;
    if (safe) runtime.safe_mode = true;
    const config = Object.keys(runtime).length ? { runtime } : null;
    const res = await call("process", { name, bytes: buf, config }, [buf]);
    S.results.rules = JSON.parse(res);
    await spSafe("sp_remember", { method: "rules" });
    if (S.show) S.corrByMethod[S.show] = S.corrections;
    S.show = null;
    await show("rules");
    setStatus(`${name}: approach 1 (rules) in ${((performance.now() - t0) / 1000).toFixed(1)} s` +
      (notes.length ? ` (after an engine error: ${notes.join(", ")})` : ""));
  } catch (e) {
    if (/engine restarted/.test(e.message)) return;  // cancelled by the user
    // A native geometry error kills the Python runtime. Remember where it happened BEFORE
    // restarting (the restart overwrites the progress log), then retry in a degraded mode.
    const failedAt = S.lastProgress || "?";
    const m = /detector ([a-z ]+)$/.exec(failedAt);
    const det = m ? m[1].trim().replace(/ /g, "_") : null;
    setStatus("Engine error at “" + failedAt + "”: " + e.message + " — restarting…");
    try { await recoverEngine(); } catch (e2) { setStatus("Engine restart failed: " + e2.message); return; }
    if (det && !disabled.includes(det) && disabled.length < 3) {
      retry = [disabled.concat([det]), safe];
    } else if (!safe) {
      retry = [disabled.includes("single_line_wall_detector") ? disabled : disabled.concat(["single_line_wall_detector"]), true];
    } else {
      setStatus("Processing failed at “" + failedAt + "”: " + e.message);
      alert("Processing failed even in safe mode:\n" + e.message + "\n\nStep: " + failedAt +
        "\n\nPlease share the DXF (commit it to the repository) so it can be reproduced.");
    }
  } finally {
    setLoading(null);
    S.busy = false;
  }
  if (retry) await runRules(name, S.fileBytes.slice(0), retry[0], retry[1]);
}

// ------------------------------------------------------------------ approach 2: SymPointV2 on the local GPU
// approach-2 bookkeeping must never disturb approach 1: if it fails, approach 2 is switched off
async function spSafe(cmd, args = {}) {
  if (!S.spAvailable) return null;
  try { return await call(cmd, args); }
  catch (e) {
    if (/engine restarted/.test(e.message)) throw e;
    S.spAvailable = false;
    $("#spStatus").innerHTML = `<b class="err">Approach 2 is unavailable in this build:</b> ${esc(e.message.split("\n").slice(-2).join(" "))}`;
    for (const o of $("#method").options) if (o.value !== "rules") o.disabled = true;
    return null;
  }
}
function spEndpoint() { return SPC.endpoint.trim().replace(/\/+$/, ""); }
function spHelp(msg) {
  return `${esc(msg)}<br>Start the service on this computer: <code>python -m sympoint_converter server start</code>
    (setup: <code>sympoint_converter/README.md</code>), then press <b>Test connection</b>.`;
}
async function spPredict(req) {
  const tiles = req.tiles, out = [], per = 8, t0 = performance.now();
  for (let i = 0; i < tiles.length; i += per) {
    if (S.cancelled) throw new Error("cancelled");
    setLoading(`SymPointV2 on your GPU: ${Math.min(i + per, tiles.length)}/${tiles.length} tiles…`);
    let r;
    try {
      r = await fetch(spEndpoint() + "/predict", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tiles: tiles.slice(i, i + per) }) });
    } catch (e) {
      throw new Error(`the SymPointV2 service is not reachable at ${spEndpoint()} (${e.message})`);
    }
    if (!r.ok) {
      let msg = await r.text();
      try { msg = JSON.parse(msg).error || msg; } catch { /* plain text */ }
      throw new Error(`the SymPointV2 service answered ${r.status}: ${msg.slice(0, 400)}`);
    }
    out.push(...(await r.json()).tiles);
  }
  return { model: "SymPointV2", tiles: out, seconds: +((performance.now() - t0) / 1000).toFixed(2) };
}

async function runSymPoint(name, buf) {
  if (S.busy || !S.spAvailable) return;
  S.busy = true; S.cancelled = false;
  startJob(`Approach 2 (SymPointV2): analysing ${name} (${(buf.byteLength / 1048576).toFixed(1)} MB)…`);
  const t0 = performance.now();
  const config = spConfig();
  const key = `${name}|${buf.byteLength}|${config.tile_m}`;
  try {
    let resp = S.spCache.get(key);
    if (!resp) {
      const req = JSON.parse(await call("sp_request", { name, bytes: buf.slice(0), config }));
      setLoading(`SymPointV2: ${req.primitives.toLocaleString()} lines in ${req.tiles.length} tile(s) of ${config.tile_m} m → ${spEndpoint()}`);
      resp = JSON.stringify(await spPredict(req));
      S.spCache.set(key, resp);
    } else {
      setLoading("SymPointV2 labels for this drawing are already known (cached)");
    }
    setLoading("Building walls, doors and windows from the labels…");
    // A geometry (GEOS) error aborts the whole Python engine in the browser: no traceback is
    // possible. Remember the step it died in, restart the engine and retry once in safe mode.
    const FATAL = /Topology|GEOS|non-noded|depth|fatally failed|Pyodide already|memory access|unreachable/i;
    const attempt = async (safe) => {
      try {
        return JSON.parse(await call("sp_process", { name, bytes: buf.slice(0), response: resp, config, safe }));
      } catch (e) {
        if (!FATAL.test(e.message)) throw e;
        const step = S.lastProgress || "?";
        setLoading("The Python engine crashed (geometry error) during “" + step + "” — restarting it…");
        try { await recoverEngine(); } catch (e2) { /* reported below */ }
        e.step = step;
        throw e;
      }
    };
    try {
      S.results.sympoint = await attempt(false);
    } catch (e) {
      if (!e.step) throw e;
      const first = `${e.message.trim().split("\n").pop()}\n  during: ${e.step}`;
      startJob(`Approach 2: retrying ${name} in safe mode (no missing-room recovery, door rules, ground fill)…`);
      try {
        S.results.sympoint = await attempt(true);
        S.results.sympoint.safeMode = first;
      } catch (e2) {
        throw new Error(`${first}\n\n--- retry in safe mode (fresh engine) also failed ---\n` +
          `${e2.message.trim().split("\n").pop()}` + (e2.step ? `\n  during: ${e2.step}` : ""));
      }
    }
    if (S.show) S.corrByMethod[S.show] = S.corrections;
    S.show = null;
    await show("sympoint");
    const sp = S.results.sympoint.sympoint;
    $("#spBadge").textContent = "on";
    $("#spStatus").innerHTML = `<span class="ok">Done:</span> ${sp.extract.labelled_entities.toLocaleString()} DXF entities labelled` +
      (sp.model_seconds ? ` in ${sp.model_seconds} s on the GPU` : "") + ".";
    $("#spStatus").innerHTML += `<details open><summary>reasoning on the model's answer${SPC.reasoning === false ? " (off)" : ""}</summary><table class="grid small">` +
      (sp.reasoning || []).map(([m, t]) => `<tr><td>${esc(m)}</td><td>${esc(t)}</td></tr>`).join("") + "</table></details>";
    setStatus(`${name}: approach 2 (SymPointV2) in ${((performance.now() - t0) / 1000).toFixed(1)} s` +
      (S.results.sympoint.safeMode ? " (safe mode after a geometry error: no door rules / ground fill — see the SymPointV2 panel)" : ""));
    if (S.results.sympoint.safeMode) $("#spStatus").innerHTML += `<details><summary>first attempt crashed (details)</summary><pre class="mono small" style="white-space:pre-wrap">${esc(S.results.sympoint.safeMode)}</pre></details>`;
  } catch (e) {
    if (/engine restarted|cancelled/.test(e.message)) { setStatus("Cancelled."); return; }
    const restart = /stops now|CUDA error/.test(e.message) ? " After a CUDA error the service stops itself: start it again." : "";
    const lines = e.message.trim().split("\n");
    const last = lines[lines.length - 1];
    console.error("Approach 2 failed:\n" + e.message);
    const geo = /Topology|GEOS|non-noded|depth/i.test(e.message);
    $("#spStatus").innerHTML = `<b class="err">Approach 2 failed:</b> ${esc(last)}` +
      (lines.length > 1 ? `<details><summary>details (Python traceback)</summary><pre class="mono small" style="white-space:pre-wrap;max-height:260px;overflow:auto">${esc(e.message)}</pre></details>` : "") +
      (geo ? "" : `<br>${spHelp(restart.trim() || "Check that the SymPointV2 service is running.")}`);
    $("#spBadge").textContent = "off";
    setStatus("Approach 2 (SymPointV2) failed: " + last + " (details in the SymPointV2 service panel)");
    $("#spPanel").open = true;
  } finally {
    setLoading(null);
    S.busy = false;
  }
}

// show one method's result (2D, 3D, issues, exports and re-runs then act on it)
async function show(method) {
  if (!S.results[method]) return;
  if (S.show && S.show !== method) S.corrByMethod[S.show] = S.corrections;
  if (S.show !== method) await spSafe("sp_activate", { method });
  const same = S.show === method;
  S.show = method;
  S.corrections = S.corrByMethod[method] || (S.corrByMethod[method] = emptyCorr());
  S.history = same ? S.history : [];
  load(S.results[method], !!S.vb);
  updateMethodUi();
}

async function rerun() {
  if (!S.model || S.busy) return;
  S.busy = true;
  startJob(`Re-running ${METHOD_NAME[S.show] || ""} from resolution with your corrections…`);
  try {
    const t0 = performance.now();
    const data = JSON.parse(await call(S.spAvailable ? "sp_rerun" : "rerun", { corrections: S.corrections }));
    S.results[S.show] = data;
    load(data, true);
    setStatus(`Re-run with ${countCorr()} correction(s) in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    if (S.method === "compare" && S.results.rules && S.results.sympoint) await renderCompare();
  } catch (e) { alert("Re-run failed: " + e.message); }
  finally { setLoading(null); S.busy = false; }
}

// ------------------------------------------------------------------ method UI
function initMethodUi() {
  const sel = $("#method");
  if (!S.spAvailable) { for (const o of sel.options) if (o.value !== "rules") o.disabled = true; SPC.method = "rules"; }
  S.method = SPC.method;
  sel.value = S.method;
  $("#spEndpoint").value = SPC.endpoint;
  $("#spTile").value = SPC.tile;
  $("#spColour").checked = !!SPC.colour;
  sel.addEventListener("change", async () => { S.method = SPC.method = sel.value; saveSpc(); await applyMethod(); });
  $("#spEndpoint").addEventListener("change", () => { SPC.endpoint = $("#spEndpoint").value.trim(); saveSpc(); });
  $("#spTile").addEventListener("change", () => { SPC.tile = Math.max(5, Math.min(60, +$("#spTile").value || 20)); $("#spTile").value = SPC.tile; saveSpc(); });
  $("#spColour").addEventListener("change", () => { SPC.colour = $("#spColour").checked; saveSpc(); if (S.view) draw2d(true); renderSpLegend(); });
  $("#spReasoning").checked = SPC.reasoning !== false;
  $("#spReasoning").addEventListener("change", async () => {
    SPC.reasoning = $("#spReasoning").checked; saveSpc();
    if (S.fileBytes && !S.busy && S.results.sympoint) {           // rebuild from the cached model answer (no GPU run)
      delete S.results.sympoint;
      await applyMethod();
    }
  });
  $("#spTest").addEventListener("click", spTest);
  for (const b of $$("#showSwitch [data-show]")) b.addEventListener("click", () => !S.busy && show(b.dataset.show));
  updateMethodUi();
  if (S.method !== "rules") spTest(true);
}
async function spTest(quiet = false) {
  SPC.endpoint = $("#spEndpoint").value.trim(); saveSpc();
  $("#spStatus").textContent = "Contacting " + spEndpoint() + "…";
  try {
    const j = await (await fetch(spEndpoint() + "/health")).json();
    $("#spBadge").textContent = "on";
    $("#spStatus").innerHTML = `<span class="ok">Connected:</span> ${esc(j.model || "SymPointV2")} on ${esc(j.device || "?")}` +
      (j.weights_loaded ? ` · weights ${(100 * j.weights_loaded).toFixed(0)}%` : "") + ".";
  } catch (e) {
    $("#spBadge").textContent = "off";
    $("#spStatus").innerHTML = (quiet ? "" : "<b class='err'>Not reachable.</b> ") + spHelp(`No SymPointV2 service at ${spEndpoint()}.`);
  }
}
function updateMethodUi() {
  const both = !!(S.results.rules && S.results.sympoint);
  $("#spPanel").style.display = S.method === "rules" && !S.results.sympoint ? "none" : "";
  $("#showSwitch").style.display = both ? "" : "none";
  for (const b of $$("#showSwitch [data-show]")) b.classList.toggle("active", b.dataset.show === S.show);
  $("#tabCompareBtn").style.display = both ? "" : "none";
  $("#spColourBox").style.display = S.results.sympoint ? "" : "none";
  renderSpLegend();
}
function spLabels() { return S.results.sympoint && S.results.sympoint.sympoint; }
function renderSpLegend() {
  const sp = spLabels();
  if (!sp || !SPC.colour) { $("#spLegend").innerHTML = ""; return; }
  const used = new Set(Object.values(sp.entity_class).map((v) => v[0]));
  $("#spLegend").innerHTML = "Line colours: " + sp.classes.map((c, i) => used.has(i)
    ? `<span class="legendrow"><i style="background:rgb(${sp.colors[i].join(",")})"></i>${esc(c)}</span>` : "").join("");
}

async function renderCompare() {
  try {
    if (S.spAvailable && S.show) await call("sp_activate", { method: S.show });
    const c = JSON.parse(await call("sp_compare"));
    if (c.error) { $("#compare").innerHTML = `<p class="muted">${esc(c.error)}</p>`; return; }
    let scores = null;
    if (S.sampleRef) {
      const ref = await (await fetch(BASE + "samples/" + S.sampleRef)).text();
      scores = JSON.parse(await call("sp_evaluate_both", { reference: ref }));
    }
    const rows = Object.keys(c.rules).map((k) => `<tr><td>${esc(k.replace(/_/g, " "))}</td><td class="num">${c.rules[k]}</td><td class="num">${c.sympoint[k]}</td></tr>`).join("");
    const keys = ["wall_precision", "wall_recall", "room_precision", "room_recall", "door_precision", "door_recall",
      "window_precision", "window_recall", "column_precision", "column_recall", "manual_corrections_required"];
    const scoreRows = scores ? keys.map((k) => {
      const a = scores.rules[k], b = scores.sympoint[k];
      const lowerBetter = k === "manual_corrections_required";
      const cls = Math.abs(b - a) < 0.005 ? "" : ((b > a) !== lowerBetter ? "better" : "worse");
      const f = (v) => Number.isInteger(v) ? v : (+v).toFixed(2);
      return `<tr><td>${esc(k.replace(/_/g, " "))}</td><td class="num">${f(a)}</td><td class="num ${cls}">${f(b)}</td></tr>`;
    }).join("") : "";
    const sp = spLabels();
    const groups = sp ? Object.entries(sp.summary.groups).map(([g, v]) => `${esc(g)} ${(100 * v).toFixed(0)}%`).join(", ") : "";
    $("#compare").innerHTML = `
      <p>Both methods ran on <b>${esc(S.fileName)}</b>. They share everything after the extraction (reconstruction, rooms, classification,
        validation, export, 3D), so differences come from how walls, doors and windows were found. Use the
        <b>Approach 1 / Approach 2</b> switch in the 2D toolbar to review, correct and export either result.</p>
      ${scores ? `<h3>Scores against the reference geometry of this sample</h3>
        <table class="grid cmp"><tr><th></th><th>approach 1 (rules)</th><th>approach 2 (SymPointV2)</th></tr>${scoreRows}</table>
        <p class="small muted">Green / red: approach 2 better / worse than approach 1.</p>` : ""}
      <h3>Result</h3><table class="grid"><tr><th></th><th>approach 1 (rules)</th><th>approach 2 (SymPointV2)</th></tr>${rows}
        <tr><td>pipeline time (s)</td><td class="num">${c.timings.rules.toFixed(1)}</td><td class="num">${c.timings.sympoint.toFixed(1)}${sp && sp.model_seconds ? ` + ${sp.model_seconds} GPU` : ""}</td></tr></table>
      <h3>Agreement (approach 1 used as the reference)</h3><table class="grid">${Object.entries(c.agreement).map(([k, v]) =>
        `<tr><td>${esc(k)}</td><td class="num">${(100 * v).toFixed(0)}%</td></tr>`).join("")}</table>
      <p class="small muted">Low agreement shows where to look; it does not say which method is right (no reference).</p>
      ${sp ? `<h3>SymPointV2 labels</h3><p class="small">${esc(groups)} of the labelled line length · ${(100 * sp.summary.labelled_length_share).toFixed(0)}% of all lines labelled.
        Tick <b>SymPointV2 classes</b> in the 2D toolbar to colour the drawing by class.</p>` : ""}`;
  } catch (e) { $("#compare").innerHTML = `<p class="err">Comparison failed: ${esc(e.message)}</p>`; }
}

function load(data, keepView = false) {
  S.data = data; S.model = data.model; S.view = data.view;
  S.byId = new Map();
  const m = S.model;
  for (const w of m.walls) S.byId.set(w.id, { kind: "wall", obj: w });
  for (const o of m.openings) S.byId.set(o.id, { kind: "opening", obj: o });
  for (const r of m.rooms) S.byId.set(r.id, { kind: "room", obj: r });
  for (const c of m.columns) S.byId.set(c.id, { kind: "column", obj: c });
  for (const s of m.stairs || []) S.byId.set(s.id, { kind: "stair", obj: s });
  for (const h of m.hypotheses.walls) S.byId.set(h.id, { kind: "hypothesis", obj: h });
  for (const r of m.hypotheses.rooms) S.byId.set(r.id, { kind: "room_hypothesis", obj: r });
  $("#empty2d").style.display = "none";
  draw2d(keepView);
  renderLayers();
  renderIssues();
  renderInfo();
  renderCorr();
  viewer3d.setData(data.mesh, S.model);
  updateRoofBox(data.mesh);
  scheduleSave();
  const b = S.model.building || {}, fl = b.stacked ? b.levels.filter((l) => l.kind === "floor_plan").sort((x, y) => x.z - y.z) : [];
  $("#levels3dBox").style.display = fl.length ? "" : "none";
  $("#levels3d").innerHTML = fl.map((l, i) => `<option value="${i}" ${i === fl.length - 1 ? "selected" : ""}>${esc(l.name)}</option>`).join("");
  viewer3d.setVisible("maxLevel", fl.length ? fl.length - 1 : Infinity);
  $("#stack3dBox").style.display = b.stacked ? "" : "none";
  $("#stack3d").checked = !!data.mesh.metadata.stacked_in_3d;
  const d = data.mesh.metadata.defaults_used || {};
  $("#defaults3d").textContent = Object.keys(d).length ? "Defaults applied (not in drawing): " +
    Object.entries(d).map(([k, v]) => `${k}=${v.value}`).join(", ") : "";
  if (S.selected && S.byId.has(S.selected)) select(S.selected); else { S.selected = null; $("#details").innerHTML = "<span class='muted'>Click a wall, opening, room, column or hypothesis.</span>"; }
}

// ------------------------------------------------------------------ 2D drawing
const svg = $("#svg");
function el(tag, attrs = {}, parent = null) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
const P = (p) => `${p[0]},${-p[1]}`;
function pathD(pts, close = false) { return pts.length ? "M" + pts.map(P).join("L") + (close ? "Z" : "") : ""; }
function polyD(poly) {
  if (!poly) return "";
  let d = pathD(poly.exterior, true);
  for (const h of poly.holes || []) d += pathD(h, true);
  return d;
}

function draw2d(keepView) {
  svg.innerHTML = "";
  const world = el("g", { id: "world" }, svg);
  const v = S.view, m = S.model;
  const gH = el("g", { class: "hatch" }, world);
  for (const h of v.hatches) for (const lp of h.loops) el("path", { d: pathD(lp, true), "data-r": h.r }, gH);
  const gRooms = el("g", { class: "rooms" }, world);
  for (const r of m.hypotheses.rooms) if (r.polygon) el("path", { class: "hyproom", d: polyD(r.polygon) }, gRooms);
  for (const r of m.rooms) {
    if (r.status === "REJECTED" || !r.polygon) continue;
    el("path", { class: `el room st-${r.status} cls-${r.classification || "none"}`, d: polyD(r.polygon), "data-id": r.id, "fill-rule": "evenodd" }, gRooms);
  }
  const gD = el("g", { class: "dxf" }, world);
  const spl = SPC.colour ? spLabels() : null;
  for (const l of v.lines) {
    const e = el("path", { d: pathD(l.p), "data-r": l.r, class: "role-" + l.k }, gD);
    const lc = spl && spl.entity_class[l.r];
    if (lc) e.setAttribute("style", `stroke:rgb(${spl.colors[lc[0]].join(",")});stroke-width:1.4`);
  }
  const gT = el("g", { class: "dxftexts" }, world);
  for (const t of v.texts) {
    const tx = el("text", { class: "dxftext", x: t.p[0], y: -t.p[1], "font-size": Math.max(t.h, 0.12), "text-anchor": "middle" }, gT);
    tx.textContent = t.t.split("\n")[0];
  }
  const gW = el("g", { class: "walls" }, world);
  const gAx = el("g", { class: "axes" }, world);
  const order = { REJECTED: 0, NEEDS_REVIEW: 1, ACCEPTED: 2 };
  for (const w of [...m.walls].sort((a, b) => order[a.status] - order[b.status])) {
    const g = w.geometry;
    const cls = `el wall cls-${w.classification || "none"} st-${w.status}`;
    if (g.polygon) el("path", { class: cls, d: polyD(g.polygon), "data-id": w.id }, gW);
    else el("path", { class: cls, d: pathD([g.start, g.end]), "data-id": w.id, "stroke-width": 4, fill: "none" }, gW);
    const ax = g.start ? [g.start, g.end] : g.axis;
    if (ax) el("path", { class: `axis st-${w.status} cls-${w.classification || "none"}`, d: pathD(ax) }, gAx);
  }
  const gC = el("g", { class: "columns" }, world);
  for (const c of m.columns) if (c.polygon) el("path", { class: `el column st-${c.status}`, d: polyD(c.polygon), "data-id": c.id }, gC);
  const gS = el("g", { class: "stairs" }, world);
  for (const s of m.stairs || []) {
    if (!s.polygon) continue;
    el("path", { class: `el stair st-${s.status}`, d: polyD(s.polygon), "data-id": s.id }, gS);
    const P = (x, y) => [s.origin[0] + s.u[0] * x + s.run[0] * y, s.origin[1] + s.u[1] * x + s.run[1] * y];
    for (const y of s.tread_offsets) el("path", { class: "tread", d: pathD([P(s.tread_span[0], y), P(s.tread_span[1], y)]) }, gS);
    if (s.direction_known) {
      const xm = (s.tread_span[0] + s.tread_span[1]) / 2, y1 = s.tread_offsets[s.tread_offsets.length - 1];
      el("path", { class: "walkline", d: pathD([P(xm, -s.going / 2), P(xm, y1)]) }, gS);
    }
  }
  const gO = el("g", { class: "openings" }, world);
  for (const o of m.openings) {
    const p = o.position;
    el("path", { class: `el opening t-${o.type} st-${o.status}`, d: pathD([p.start, p.end]), "data-id": o.id }, gO);
  }
  const gHy = el("g", { class: "hyps" }, world);
  for (const h of m.hypotheses.walls) {
    const g = h.geometry;
    el("path", { class: "el hyp", d: pathD(g.start ? [g.start, g.end] : g.axis), "data-id": h.id }, gHy);
  }
  const gL = el("g", { class: "roomlabels" }, world);
  for (const r of m.rooms) {
    if (r.status === "REJECTED" || !r.centroid) continue;
    const t = el("text", { class: "roomlabel", x: r.centroid[0], y: -r.centroid[1], "font-size": 0.32 }, gL);
    t.textContent = `${r.name || r.classification || "room"} · ${r.area.toFixed(1)} m²`;
  }
  const gI = el("g", { class: "issues" }, world);
  for (const i of m.validation.issues) {
    if (!i.location || i.severity === "info") continue;
    el("circle", { class: `issue sev-${i.severity}`, cx: i.location[0], cy: -i.location[1], r: 0.12, "data-issue": i.id }, gI);
  }
  el("g", { id: "pending" }, world);
  el("g", { id: "draft" }, world);
  drawPending();
  applyLayerClasses();
  if (layer3) layer3.drawMarkers();
  if (!keepView || !S.vb) fit();
  else setVB(S.vb);
}

function fit() {
  const b = S.view.bounds;
  const pad = Math.max(b[2] - b[0], b[3] - b[1]) * 0.05 + 0.5;
  const r = svg.getBoundingClientRect();
  let w = b[2] - b[0] + 2 * pad, h = b[3] - b[1] + 2 * pad;
  const aspect = r.width / Math.max(r.height, 1);
  if (w / h < aspect) w = h * aspect; else h = w / aspect;
  const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
  setVB([cx - w / 2, -cy - h / 2, w, h]);
}
function setVB(vb) { S.vb = vb; svg.setAttribute("viewBox", vb.join(" ")); }
$("#fit").addEventListener("click", () => S.view && fit());
window.addEventListener("resize", () => S.view && S.vb && fit());

function toWorld(ev) {
  const pt = svg.createSVGPoint();
  pt.x = ev.clientX; pt.y = ev.clientY;
  const p = pt.matrixTransform(svg.getScreenCTM().inverse());
  return [p.x, -p.y];
}
function pxToWorld(px) { return S.vb ? px * S.vb[2] / svg.getBoundingClientRect().width : px; }

// pan / zoom
let drag = null;
svg.addEventListener("wheel", (ev) => {
  if (!S.vb) return;
  ev.preventDefault();
  const f = Math.exp(ev.deltaY * 0.0015);
  const [x, y] = toWorld(ev);
  const [vx, vy, vw, vh] = S.vb;
  const nx = x - (x - vx) * f, ny = -y - (-y - vy) * f;
  setVB([nx, ny, vw * f, vh * f]);
}, { passive: false });
svg.addEventListener("mousedown", (ev) => {
  if (ev.button === 1 || ev.button === 2 || (ev.button === 0 && S.tool === "select")) {
    drag = { x: ev.clientX, y: ev.clientY, vb: S.vb.slice(), moved: false };
  }
});
window.addEventListener("mousemove", (ev) => {
  if (S.vb && ev.target.closest && ev.target.closest("#svg")) {
    const [x, y] = toWorld(ev);
    $("#cursor").textContent = `x ${x.toFixed(3)}  y ${y.toFixed(3)} m`;
    if (S.tool !== "select") drawDraft([x, y]);
  }
  if (!drag) return;
  const r = svg.getBoundingClientRect();
  const dx = (ev.clientX - drag.x) * drag.vb[2] / r.width, dy = (ev.clientY - drag.y) * drag.vb[3] / r.height;
  if (Math.abs(ev.clientX - drag.x) + Math.abs(ev.clientY - drag.y) > 3) drag.moved = true;
  setVB([drag.vb[0] - dx, drag.vb[1] - dy, drag.vb[2], drag.vb[3]]);
});
window.addEventListener("mouseup", () => { setTimeout(() => (drag = null), 0); });
svg.addEventListener("contextmenu", (ev) => ev.preventDefault());

svg.addEventListener("click", (ev) => {
  if (drag && drag.moved) return;
  if (!S.model) return;
  if (S.tool === "select") {
    const t = ev.target.closest("[data-id]");
    if (t) select(t.getAttribute("data-id"));
    else {
      const iss = ev.target.closest("[data-issue]");
      if (iss) showIssue(iss.getAttribute("data-issue"));
    }
    return;
  }
  if (PICK_TOOLS.has(S.tool)) { pickTool(toWorld(ev), ev); return; }
  if (["cutwall", "moveend", "adddoor", "addwindow"].includes(S.tool)) { twoPointTool(toWorld(ev)); return; }
  const p = snap(toWorld(ev));
  if (S.tool === "addwall" || S.tool === "connect") {
    S.draft.push(p);
    if (S.draft.length === 2) {
      const [a, b] = S.draft;
      let t = parseFloat($("#thick").value);
      if (S.tool === "connect") {
        const ts = [nearestWall(a), nearestWall(b)].filter((w) => w && w.thickness).map((w) => w.thickness);
        if (ts.length) t = ts.reduce((x, y) => x + y) / ts.length;
      }
      addCorr(() => S.corrections.added_walls.push({ start: a, end: b, thickness: isFinite(t) && t > 0 ? +t.toFixed(4) : null,
        note: S.tool === "connect" ? "manual endpoint connection" : "manual wall" }));
      S.draft = [];
    }
  } else if (POLY_TOOLS.has(S.tool)) {
    S.draft.push(p);
  }
  drawDraft(p);
});
svg.addEventListener("dblclick", (ev) => { if (POLY_TOOLS.has(S.tool)) finishRoom(); });
window.addEventListener("keydown", (ev) => {
  if (ev.target && /INPUT|TEXTAREA|SELECT/.test(ev.target.tagName)) return;
  if (ev.target && ev.target.closest && ev.target.closest("#view3d")) return;     // the 3D editor has its own keys
  if (ev.key === "Escape") { S.draft = []; S.moveWall = null; drawDraft(null); }
  if (ev.key === "Enter" && POLY_TOOLS.has(S.tool)) finishRoom();
  if ((ev.key === "Delete" || ev.key === "Backspace") && S.selected && S.byId.has(S.selected) && S.model) {
    const it = S.byId.get(S.selected);
    if (["wall", "opening", "room", "column", "stair"].includes(it.kind)) {
      ev.preventDefault();
      addCorr(() => { S.corrections.status_overrides[S.selected] = "REJECTED"; }, true);
    }
  }
});
function finishRoom() {
  const pts = dedupe(S.draft);
  S.draft = [];
  drawDraft(null);
  if (pts.length < 3) return;
  if (S.tool === "addfloor") { addCorr(() => S.corrections.added_floors.push({ polygon: pts })); return; }
  if (S.tool === "cutfloor") { addCorr(() => S.corrections.floor_cuts.push({ polygon: pts })); return; }
  const name = prompt("Room name (optional):", "") || null;
  addCorr(() => S.corrections.room_overrides.push({ polygon: pts, name }));
}

// ---- editing tools: geometry helpers (model coordinates, metres)
function segDist(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy || 1e-12;
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2));
  return [Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy)), t];
}
function liveWalls() { return S.model.walls.filter((w) => w.status !== "REJECTED" && w.geometry && w.geometry.start); }
function wallAt(p) {            // the straight wall under a point (within its body + a few pixels)
  let best = null, bd = Infinity;
  for (const w of liveWalls()) {
    const [d] = segDist(p, w.geometry.start, w.geometry.end);
    if (d <= (w.thickness || 0.1) / 2 + pxToWorld(8) && d < bd) { bd = d; best = w; }
  }
  return best;
}
function onWall(w, p) {         // p projected onto the wall's centre line (clamped to the wall)
  const a = w.geometry.start, b = w.geometry.end, [, t] = segDist(p, a, b);
  return [+(a[0] + t * (b[0] - a[0])).toFixed(4), +(a[1] + t * (b[1] - a[1])).toFixed(4)];
}
function openingAt(p) {
  let best = null, bd = Infinity;
  for (const o of S.model.openings) {
    if (o.status === "REJECTED" || !o.position) continue;
    const [d] = segDist(p, o.position.start, o.position.end);
    if (d <= (o.depth || 0.15) / 2 + pxToWorld(8) && d < bd) { bd = d; best = o; }
  }
  return best;
}
function pickTool(p, ev) {
  if (S.tool === "closeop") {
    const o = openingAt(p);
    if (!o) { flashHint("No door, window or gap here."); return; }
    addCorr(() => { S.corrections.status_overrides[o.id] = "REJECTED"; }, true);
    return;
  }
  // delete: the element under the pointer (an opening first, then what was clicked, then the wall)
  const o = openingAt(p), t = ev.target.closest("[data-id]"), w = wallAt(p);
  const id = o ? o.id : (t && S.byId.has(t.getAttribute("data-id")) ? t.getAttribute("data-id") : (w ? w.id : null));
  const it = id && S.byId.get(id);
  if (!it || !["wall", "opening", "room", "column", "stair"].includes(it.kind)) { flashHint("Nothing to delete here."); return; }
  addCorr(() => { S.corrections.status_overrides[id] = "REJECTED"; }, true);
}
function twoPointTool(raw) {
  if (S.tool === "moveend") {
    if (!S.moveWall) {
      let best = null, bd = pxToWorld(14);
      for (const w of liveWalls()) for (const k of ["start", "end"]) {
        const q = w.geometry[k], d = Math.hypot(q[0] - raw[0], q[1] - raw[1]);
        if (d < bd) { bd = d; best = { w, k }; }
      }
      if (!best) { flashHint("Click closer to a wall end."); return; }
      S.moveWall = best;
      S.draft = [best.w.geometry[best.k === "start" ? "end" : "start"]];     // rubber line from the fixed end
      drawDraft(raw);
      return;
    }
    const { w, k } = S.moveWall, p = snap(raw);
    const fixed = w.geometry[k === "start" ? "end" : "start"];
    S.moveWall = null; S.draft = [];
    if (Math.hypot(p[0] - fixed[0], p[1] - fixed[1]) < 0.02) { drawDraft(null); return; }
    addCorr(() => {
      const ed = S.corrections.wall_edits[w.id] || {};
      S.corrections.wall_edits[w.id] = Object.assign(ed, k === "start" ? { start: p, end: fixed } : { start: fixed, end: p });
    });
    drawDraft(null);
    return;
  }
  // cut wall / add door / add window: two points on one wall
  if (!S.draft.length) {
    const w = wallAt(raw);
    if (!w) { flashHint("Click on a wall."); return; }
    S.editWall = w;
    S.draft = [onWall(w, raw)];
    drawDraft(raw);
    return;
  }
  const w = S.editWall, a = S.draft[0], b = onWall(w, raw);
  S.draft = []; S.editWall = null;
  drawDraft(null);
  if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.02) return;
  if (S.tool === "cutwall") addCorr(() => S.corrections.wall_cuts.push({ wall: w.id, start: a, end: b }));
  else addCorr(() => S.corrections.added_openings.push({ type: S.tool === "adddoor" ? "door" : "window", wall: w.id, start: a, end: b }));
}
let hintTimer = null;
function flashHint(t) {
  const h = $("#hint"), old = h.textContent;
  h.textContent = t; h.style.display = "block";
  clearTimeout(hintTimer);
  hintTimer = setTimeout(() => { h.textContent = TOOL_HINTS[S.tool] || old; h.style.display = TOOL_HINTS[S.tool] ? "block" : "none"; }, 1800);
}
function dedupe(pts) { return pts.filter((p, i) => i === 0 || Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]) > 1e-6); }

function snapPoints() {
  const out = [];
  for (const w of S.model.walls) if (w.status !== "REJECTED" && w.geometry.start) out.push(w.geometry.start, w.geometry.end);
  for (const l of S.view.lines) { out.push(l.p[0], l.p[l.p.length - 1]); }
  return out;
}
function snap(p) {
  const tolW = pxToWorld(10);
  let best = null, bd = tolW;
  for (const q of snapPoints()) {
    const d = Math.hypot(q[0] - p[0], q[1] - p[1]);
    if (d < bd) { bd = d; best = q; }
  }
  if (best) return [+best[0].toFixed(4), +best[1].toFixed(4)];
  if (S.draft.length && !POLY_TOOLS.has(S.tool)) {  // orthogonal assist
    const a = S.draft[S.draft.length - 1];
    const dx = Math.abs(p[0] - a[0]), dy = Math.abs(p[1] - a[1]);
    if (dy < pxToWorld(8)) return [p[0], a[1]];
    if (dx < pxToWorld(8)) return [a[0], p[1]];
  }
  return [+p[0].toFixed(4), +p[1].toFixed(4)];
}
function nearestWall(p) {
  let best = null, bd = Infinity;
  for (const w of S.model.walls) {
    if (w.status === "REJECTED" || !w.geometry.start) continue;
    for (const q of [w.geometry.start, w.geometry.end]) {
      const d = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (d < bd) { bd = d; best = w; }
    }
  }
  return best;
}
function drawDraft(cur) {
  const g = $("#draft");
  if (!g) return;
  g.innerHTML = "";
  const pts = S.draft.slice();
  if (cur && S.tool !== "select" && !PICK_TOOLS.has(S.tool)) {
    const s = S.editWall ? onWall(S.editWall, cur) : snap(cur);
    el("circle", { class: "snap", cx: s[0], cy: -s[1], r: pxToWorld(4) }, g);
    if (pts.length) pts.push(s);
  }
  if (pts.length >= 2) el("path", { class: "rubber", d: pathD(pts, POLY_TOOLS.has(S.tool) && pts.length > 2) }, g);
}
function drawPending() {
  const g = $("#pending");
  if (!g) return;
  g.innerHTML = "";
  const applied = (S.model && S.model.corrections) || emptyCorr();
  const c = Object.assign(emptyCorr(), S.corrections), ap = Object.assign(emptyCorr(), applied);
  const keys = ["added_walls", "room_overrides", "wall_edits", "wall_cuts", "added_openings", "added_floors", "floor_cuts"];
  if (keys.every((k) => JSON.stringify(ap[k]) === JSON.stringify(c[k]))) return;
  for (const w of c.added_walls) el("path", { class: "pending", d: pathD([w.start, w.end]) }, g);
  for (const r of c.room_overrides) el("path", { class: "pending", d: pathD(r.polygon, true) }, g);
  for (const e of Object.values(c.wall_edits)) if (e.start) el("path", { class: "pending add", d: pathD([e.start, e.end]) }, g);
  for (const w of c.wall_cuts) el("path", { class: "pending cut", d: pathD([w.start, w.end]) }, g);
  for (const o of c.added_openings) el("path", { class: "pending add", d: pathD([o.start, o.end]) }, g);
  for (const f of c.added_floors) el("path", { class: "pending add", d: pathD(f.polygon, true) }, g);
  for (const f of c.floor_cuts) el("path", { class: "pending cut", d: pathD(f.polygon, true) }, g);
}

// tools
const AFTER = " Then press “Re-run with corrections”.";
const TOOL_HINTS = { select: "", addwall: "Click the start and end point of the missing wall (snaps to end points). Esc cancels.",
  connect: "Click two wall end points to connect them with a wall of their average thickness.",
  room: "Click the room corners, double-click or press Enter to finish. Esc cancels.",
  delete: "Click a wall, door, window, column, stair or room to delete it (applied at once; Undo last + Re-run brings it back).",
  cutwall: "Click two points on a wall: the part between them is removed." + AFTER,
  moveend: "Click a wall end, then its new position." + AFTER,
  adddoor: "Click the two ends of the door on a wall." + AFTER,
  addwindow: "Click the two ends of the window on a wall." + AFTER,
  closeop: "Click a door, window or gap to close it: the wall runs through (applied at once).",
  addfloor: "Click the corners of the floor to add; double-click or Enter to finish." + AFTER,
  cutfloor: "Click the corners of the floor to remove (void, stair opening); double-click or Enter to finish." + AFTER };
for (const b of $$(".tool")) b.addEventListener("click", () => {
  $$(".tool").forEach((x) => x.classList.toggle("active", x === b));
  S.tool = b.dataset.tool; S.draft = []; S.moveWall = null; S.editWall = null; drawDraft(null);
  svg.className.baseVal = svg.className.baseVal.replace(/tool-\S+/g, "") + " tool-" + S.tool;
  const hints = TOOL_HINTS;
  $("#hint").textContent = hints[S.tool]; $("#hint").style.display = hints[S.tool] ? "block" : "none";
  applyLayerClasses();
});

// ------------------------------------------------------------------ layers
const LAYERS = [
  ["dxf", "Original DXF linework", "#a9b0bd"], ["hatch", "DXF hatches", "#c9b79c"], ["dxftext", "DXF text", "#8b92a1"],
  ["rooms", "Rooms", "#ffe9a8"], ["roomlabels", "Room labels", "#8a6d00"], ["exterior", "Exterior walls", "#1d4f91"],
  ["interior", "Interior walls", "#2f7d32"], ["partition", "Partition walls", "#7cb342"], ["review", "Uncertain walls", "#f2a33a"],
  ["rejected", "Rejected candidates", "#d32f2f"], ["doors", "Doors", "#ef6c00"], ["windows", "Windows", "#0288d1"],
  ["openings", "Unidentified openings", "#8e24aa"], ["columns", "Columns", "#6a1b9a"], ["stairs", "Stairs", "#a0522d"], ["hyps", "Missing-wall hypotheses", "#ff00aa"],
  ["issues", "Validation markers", "#ff9100"], ["axes", "Wall centre lines", "#555"],
];
const hidden = new Set(["rejected", "dxftext"]);
function renderLayers() {
  const box = $("#layers");
  box.innerHTML = "";
  const m = S.model;
  const cnt = {
    exterior: m.walls.filter((w) => w.classification === "exterior_wall" && w.status !== "REJECTED").length,
    interior: m.walls.filter((w) => w.classification === "interior_wall" && w.status !== "REJECTED").length,
    partition: m.walls.filter((w) => w.classification === "partition_wall" && w.status !== "REJECTED").length,
    review: m.walls.filter((w) => w.status === "NEEDS_REVIEW").length, rejected: m.walls.filter((w) => w.status === "REJECTED").length,
    doors: m.openings.filter((o) => o.type === "door" && o.status !== "REJECTED").length,
    windows: m.openings.filter((o) => o.type === "window" && o.status !== "REJECTED").length,
    openings: m.openings.filter((o) => o.type === "opening" && o.status !== "REJECTED").length,
    rooms: m.rooms.filter((r) => r.status !== "REJECTED").length, columns: m.columns.filter((c) => c.status !== "REJECTED").length,
    stairs: (m.stairs || []).filter((x) => x.status !== "REJECTED").length, hyps: m.hypotheses.walls.length, issues: m.validation.issues.filter((i) => i.severity !== "info").length,
  };
  for (const [key, label, color] of LAYERS) {
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" ${hidden.has(key) ? "" : "checked"}> <span class="sw" style="background:${color}"></span> ${label} ${cnt[key] !== undefined ? `<span class="muted">(${cnt[key]})</span>` : ""}`;
    l.querySelector("input").addEventListener("change", (e) => { e.target.checked ? hidden.delete(key) : hidden.add(key); applyLayerClasses(); });
    box.appendChild(l);
  }
}
function applyLayerClasses() {
  const base = svg.className.baseVal.split(/\s+/).filter((c) => c && !c.startsWith("hide-"));
  for (const k of hidden) base.push("hide-" + k);
  svg.className.baseVal = base.join(" ");
}

// ------------------------------------------------------------------ selection / details
function select(id) {
  S.selected = id;
  $$("#svg .selected").forEach((e) => e.classList.remove("selected"));
  $$("#svg .hl").forEach((e) => e.classList.remove("hl"));
  const e = $(`#svg [data-id="${CSS.escape(id)}"]`);
  if (e) e.classList.add("selected");
  const it = S.byId.get(id);
  if (!it) return;
  const o = it.obj;
  const srcIds = new Set((o.source_entities || []).map((s) => (typeof s === "string" ? s : s.id)));
  for (const p of $$("#svg .dxf path")) if (srcIds.has(p.getAttribute("data-r"))) p.classList.add("hl");
  viewer3d.highlight(id);
  renderDetails(it.kind, o);
}

function evidenceRows(ev) {
  return Object.entries(ev || {}).map(([k, v]) =>
    `<tr><td>${esc(k)}</td><td><div class="bar"><span style="width:${Math.round(v * 100)}%"></span></div><span class="small mono">${v.toFixed(2)}</span></td></tr>`).join("");
}
function sourceRows(src) {
  return (src || []).slice(0, 40).map((s) => typeof s === "string"
    ? `<tr><td colspan=2 class="mono small">${esc(s)}</td></tr>`
    : `<tr><td class="mono small">${esc(s.type)} #${esc(s.handle || "—")}</td><td class="small">layer <b>${esc(s.layer)}</b>${s.block ? ` · block ${esc(s.block)}` : ""}</td></tr>`).join("");
}
function renderDetails(kind, o) {
  const ov = S.corrections.status_overrides[o.id];
  let props = "";
  if (kind === "wall" || kind === "hypothesis") {
    const g = o.geometry;
    props = `<tr><td>kind</td><td>${esc(g.kind)}</td></tr><tr><td>length</td><td>${fmt(g.length)} m</td></tr>
      <tr><td>thickness</td><td>${fmt(o.thickness, 3)} m <span class="muted">(${esc(o.thickness_source)})</span></td></tr>
      <tr><td>height</td><td>${fmt(o.height)}</td></tr>
      <tr><td>openings</td><td>${(o.openings || []).map((x) => `<a href="#" data-goto="${x}">${x}</a>`).join(", ") || "—"}</td></tr>
      <tr><td>connected walls</td><td>${(o.connections || []).length}</td></tr>
      <tr><td>bounds rooms</td><td>${(o.rooms || []).map((x) => `<a href="#" data-goto="${x}">${x}</a>`).join(", ") || "—"}</td></tr>`;
    const rec = o.reconstruction || {};
    if (rec.extensions) props += `<tr><td>reconstruction</td><td class="small">${rec.extensions.map((e) => `extended ${e.end} by ${e.length ?? e.angle_rad} (${e.junction}${e.to_wall ? " → " + e.to_wall : ""})`).join("<br>")}</td></tr>`;
    if (rec.merged) props += `<tr><td>merged</td><td class="small">${rec.merged.map((m) => `${m.wall} (${esc(m.reason)})`).join("<br>")}</td></tr>`;
    if (rec.face_support) props += `<tr><td>face support</td><td class="small">left ${rec.face_support.left} · right ${rec.face_support.right}</td></tr>`;
    if (rec.hypothesis) props += `<tr><td>hypothesis</td><td class="small">${esc(rec.hypothesis.reason)} from ${esc(rec.hypothesis.from_wall)}</td></tr>`;
  } else if (kind === "stair") {
    props = `<tr><td>treads / risers</td><td>${o.treads} / ${o.risers}</td></tr><tr><td>going</td><td>${fmt(o.going, 3)} m</td></tr>
      <tr><td>width</td><td>${fmt(o.width)} m</td></tr><tr><td>rise</td><td>${fmt(o.rise, 3)} m <span class="muted">(${esc(o.rise_source)})</span></td></tr>
      <tr><td>walking direction</td><td>${o.direction_known ? "from UP marker" : "unknown"}</td></tr><tr><td>level</td><td>${esc(o.level || "—")}</td></tr>`;
  } else if (kind === "opening") {
    props = `<tr><td>type</td><td>${esc(o.type)} · ${esc(o.subtype)}</td></tr><tr><td>width</td><td>${fmt(o.width)} m</td></tr>
      <tr><td>height / sill</td><td>${fmt(o.height)} / ${fmt(o.sill_height)}</td></tr>
      <tr><td>host wall</td><td>${o.host_wall ? `<a href="#" data-goto="${o.host_wall}">${o.host_wall}</a>` : "<b>none</b>"}</td></tr>
      <tr><td>rooms</td><td>${(o.rooms || []).join(", ") || "—"}</td></tr>`;
  } else if (kind === "room" || kind === "room_hypothesis") {
    const bs = o.boundary_support || {};
    props = `<tr><td>name</td><td>${esc(o.name || "—")}</td></tr><tr><td>area</td><td>${fmt(o.area)} m²</td></tr>
      <tr><td>perimeter</td><td>${fmt(o.perimeter)} m</td></tr><tr><td>area label</td><td>${fmt(o.area_text)}</td></tr>
      <tr><td>boundary support</td><td class="small">${Object.entries(bs).map(([k, v]) => `${k}: ${(+v).toFixed(2)}`).join("<br>")}</td></tr>
      <tr><td>walls / openings</td><td>${(o.bounding_walls || []).length} / ${(o.openings || []).length}</td></tr>
      <tr><td>adjacent</td><td>${(o.adjacent_rooms || []).map((x) => `<a href="#" data-goto="${x}">${x}</a>`).join(", ") || "—"}</td></tr>`;
  } else if (kind === "column") {
    props = `<tr><td>shape</td><td>${esc(o.shape)}</td></tr><tr><td>size</td><td>${fmt(o.size[0])} × ${fmt(o.size[1])} m</td></tr>`;
  }
  let buttons = "";
  if (kind === "hypothesis") {
    buttons = `<button class="btn primary" id="accHyp">Accept as wall</button>`;
  } else if (kind !== "room_hypothesis") {
    buttons = `<button class="btn" data-set="ACCEPTED">Accept</button> <button class="btn" data-set="REJECTED">${kind === "opening" ? "Close (wall instead)" : "Delete"}</button>
      ${ov ? `<button class="btn" data-set="">Reset (${ov})</button>` : ""}`;
    if (kind === "wall" && o.geometry && o.geometry.start) buttons += `<div class="row small">thickness (m) <input id="editThick" type="number" step="0.01" min="0.02" style="width:70px" value="${o.thickness ? (+o.thickness).toFixed(3) : ""}"> <button class="btn small" id="setThick">Set</button></div>`;
    if (kind === "opening" && o.type !== "opening") buttons += `<div class="row"><button class="btn small" data-otype="${o.type === "door" ? "window" : "door"}">→ ${o.type === "door" ? "window" : "door"}</button><button class="btn small" data-otype="opening">→ open passage</button></div>`;
    if (kind === "opening" && o.type === "opening") buttons += `<div class="row"><button class="btn small" data-otype="door">→ door</button><button class="btn small" data-otype="window">→ window</button></div>`;
  }
  $("#details").innerHTML = `
    <div><b>${esc(o.id)}</b> · ${esc(kind)} ${o.classification ? "· " + esc(o.classification) : ""}</div>
    <div style="margin:4px 0"><span class="pill ${o.status}">${o.status}</span> confidence <b>${(o.confidence || 0).toFixed(2)}</b>
      ${o.status_reason ? `<div class="small muted">${esc(o.status_reason)}</div>` : ""}</div>
    <div>${buttons}</div>
    <table>${props}</table>
    <div class="small"><b>Detection methods:</b> ${(o.detection_methods || []).join(", ") || "—"}</div>
    ${o.notes && o.notes.length ? `<div class="small muted">${o.notes.map(esc).join("<br>")}</div>` : ""}
    <h3>Evidence</h3><table>${evidenceRows(o.evidence)}</table>
    <h3>Source DXF entities (${(o.source_entities || []).length})</h3><table>${sourceRows(o.source_entities)}</table>`;
  for (const b of $$("#details [data-set]")) b.addEventListener("click", () => addCorr(() => {
    if (b.dataset.set) S.corrections.status_overrides[o.id] = b.dataset.set; else delete S.corrections.status_overrides[o.id];
  }, true));
  for (const b of $$("#details [data-otype]")) b.addEventListener("click", () => addCorr(() => { S.corrections.opening_type_overrides[o.id] = b.dataset.otype; }, true));
  for (const a of $$("#details [data-goto]")) a.addEventListener("click", (e) => { e.preventDefault(); select(a.dataset.goto); });
  const st = $("#setThick");
  if (st) st.addEventListener("click", () => {
    const t = parseFloat($("#editThick").value);
    if (isFinite(t) && t >= 0.02) addCorr(() => { S.corrections.wall_edits[o.id] = Object.assign(S.corrections.wall_edits[o.id] || {}, { thickness: +t.toFixed(4) }); }, true);
  });
  const acc = $("#accHyp");
  if (acc) acc.addEventListener("click", () => addCorr(() => {
    const g = o.geometry;
    S.corrections.added_walls.push({ start: g.start, end: g.end, thickness: o.thickness, note: `accepted hypothesis ${o.id}` });
  }, true));
}

// ------------------------------------------------------------------ corrections
function countCorr() {
  const c = S.corrections;
  return Object.keys(c.status_overrides).length + c.added_walls.length + c.room_overrides.length + Object.keys(c.opening_type_overrides).length +
    Object.keys(c.wall_edits || {}).length + (c.wall_cuts || []).length + (c.added_openings || []).length +
    Object.keys(c.opening_edits || {}).length + (c.added_floors || []).length + (c.floor_cuts || []).length;
}
function addCorr(fn, autoRerun = false) {
  S.history.push(JSON.stringify(S.corrections));
  fn();
  renderCorr();
  drawPending();
  if (autoRerun) rerun();
}
function renderCorr() {
  scheduleSave();
  if (layer3) layer3.render();          // its "changed since the check" warning follows the corrections
  $("#corrCount").textContent = countCorr();
  $("#corrView").textContent = countCorr() ? JSON.stringify(S.corrections, null, 1) : "No corrections yet.";
}
$("#rerun").addEventListener("click", rerun);
$("#undoCorr").addEventListener("click", () => { if (S.history.length) { S.corrections = JSON.parse(S.history.pop()); renderCorr(); drawPending(); } });
$("#clearCorr").addEventListener("click", () => { S.history.push(JSON.stringify(S.corrections)); S.corrections = emptyCorr(); renderCorr(); drawPending(); });
$("#dlCorr").addEventListener("click", () => download((S.fileName || "drawing") + ".corrections.json", JSON.stringify(S.corrections, null, 1), "application/json"));
$("#ulCorr").addEventListener("change", async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  S.history.push(JSON.stringify(S.corrections));
  S.corrections = Object.assign(emptyCorr(), JSON.parse(await f.text()));
  renderCorr(); ev.target.value = ""; rerun();
});

// ------------------------------------------------------------------ issues / info
function renderIssues() {
  const sev = new Set($$(".sevf").filter((c) => c.checked).map((c) => c.value));
  const iss = S.model.validation.issues;
  $("#issueCount").textContent = iss.filter((i) => i.severity !== "info").length;
  const rows = iss.filter((i) => sev.has(i.severity)).map((i) =>
    `<tr class="${i.severity} clickable" data-issue="${i.id}"><td>${i.id}</td><td>${i.severity}</td><td>${esc(i.code)}</td><td>${esc(i.entity_id || "")}</td>
     <td>${esc(i.description)}</td><td>${esc(i.suggestion)}</td><td class="num">${(+i.confidence).toFixed(2)}</td>
     <td class="small">${i.source_entities.slice(0, 3).map((s) => `${esc(s.type)}#${esc(s.handle || "-")}@${esc(s.layer)}`).join("<br>")}</td></tr>`).join("");
  $("#issues").innerHTML = `<tr><th>id</th><th>severity</th><th>code</th><th>element</th><th>problem</th><th>suggested correction</th><th>conf.</th><th>source entities</th></tr>${rows}`;
  for (const tr of $$("#issues tr[data-issue]")) tr.addEventListener("click", () => { showTab("tab2d"); showIssue(tr.dataset.issue); });
}
for (const c of $$(".sevf")) c.addEventListener("change", () => S.model && renderIssues());
function showIssue(id) {
  const i = S.model.validation.issues.find((x) => x.id === id);
  if (!i) return;
  if (i.location) {
    const w = 6, r = svg.getBoundingClientRect(), h = w * r.height / r.width;
    setVB([i.location[0] - w / 2, -i.location[1] - h / 2, w, h]);
  }
  if (i.entity_id && S.byId.has(i.entity_id)) select(i.entity_id);
  setStatus(`${i.code}: ${i.description}`);
}
function renderInfo() {
  const m = S.model, src = m.source, st = m.statistics, ctx = S.data.context;
  const logs = st.logs || {};
  const tol = ctx.tolerances;
  $("#info").innerHTML = `
    <h3>Source</h3><table class="grid">
      <tr><td>file</td><td>${esc(src.file)}</td></tr>
      <tr><td>units</td><td>${esc(src.dxf_units)} (confidence ${src.unit_confidence}, $INSUNITS=${src.insunits_header})</td></tr>
      <tr><td>transform</td><td class="mono small">${esc(src.transform.formula)} · scale ${src.transform.scale_to_m} · offset ${src.transform.offset_drawing_units.join(", ")}</td></tr>
      <tr><td>raw entities</td><td class="mono small">${esc(JSON.stringify(src.summary.raw_entity_counts))}</td></tr>
      <tr><td>layers / blocks / inserts</td><td>${src.summary.layers} / ${src.summary.blocks} / ${src.summary.inserts}</td></tr></table>
    <h3>Result</h3><table class="grid"><tr><td>counts by status</td><td class="mono small">${esc(JSON.stringify(st.counts))}</td></tr>
      <tr><td>timings (s)</td><td class="mono small">${esc(JSON.stringify(st.timings_s))}</td></tr></table>
    ${levelsTable(m.building)}
    <h3>Adaptive tolerances (metres)</h3><table class="grid">
      <tr><td>duplicate</td><td>${tol.duplicate.toExponential(2)}</td></tr><tr><td>endpoint snap</td><td>${tol.snap.toFixed(4)}</td></tr>
      <tr><td>intersection</td><td>${tol.intersection.toFixed(4)}</td></tr><tr><td>parallel angle</td><td>${tol.angle_deg.toFixed(2)}° (max ${tol.angle_max_deg.toFixed(1)}°)</td></tr>
      <tr><td>thickness search</td><td>${tol.thickness_min} – ${tol.thickness_max}</td></tr>
      <tr><td>evidence</td><td class="mono small">${esc(JSON.stringify(tol.evidence))}</td></tr></table>
    <h3>Wall thickness classes found in this drawing</h3><table class="grid"><tr><th>thickness (m)</th><th>share</th><th>pieces</th><th>significant</th></tr>
      ${ctx.thickness_clusters.slice(0, 8).map((c) => `<tr><td class="num">${c.thickness.toFixed(3)}</td><td class="num">${(c.share * 100).toFixed(1)}%</td><td class="num">${c.count}</td><td>${c.significant ? "yes" : "no"}</td></tr>`).join("")}</table>
    <h3>Layer semantics (hints)</h3><table class="grid"><tr><th>layer</th><th>hint</th><th>wall evidence</th><th>entities</th><th>parallel share</th></tr>
      ${Object.values(S.view.layers).filter((l) => Object.keys(l.entity_counts).length).map((l) => `<tr><td>${esc(l.name)}</td><td>${esc(l.primary || "—")}</td><td class="num">${(+l.wall_evidence).toFixed(2)}</td><td class="mono small">${esc(JSON.stringify(l.entity_counts))}</td><td class="num">${(+l.parallel_share).toFixed(2)}</td></tr>`).join("")}</table>
    <h3>Block symbols</h3><div class="mono small">${esc(JSON.stringify(ctx.symbol_roles))}</div>
    ${S.data.sympoint ? `<h3>Approach 2: SymPointV2 labels → elements</h3><table class="grid">
      <tr><td>labelled share of line length</td><td>${(100 * S.data.sympoint.summary.labelled_length_share).toFixed(1)}%</td></tr>
      <tr><td>groups</td><td class="mono small">${esc(JSON.stringify(S.data.sympoint.summary.groups))}</td></tr>
      ${(S.data.sympoint.reasoning || []).map(([m, t]) => `<tr><td>reasoning: ${esc(m)}</td><td>${esc(t)}</td></tr>`).join("")}
      <tr><td>extraction</td><td class="mono small">${esc(JSON.stringify(S.data.sympoint.extract))}</td></tr></table>` : ""}
    <h3>Stage logs (${esc(METHOD_NAME[S.show] || "")})</h3><pre class="mono small">${esc(JSON.stringify(logs, null, 1))}</pre>`;
}

function levelsTable(b) {
  if (!b || !b.stacked) return `<h3>Floor levels</h3><p class="small muted">Single level (no set of floor plans with floor-level annotations was found).</p>`;
  return `<h3>Floor levels (stacked in 3D)</h3><table class="grid"><tr><th>level</th><th>view</th><th>FFL</th><th>z</th><th>height</th><th>shift (m)</th><th>conf.</th></tr>
    ${b.levels.map((l) => `<tr><td>${esc(l.name)} <span class="muted small">${esc(l.id)}</span></td><td>${esc(l.kind.replace(/_/g, " "))}</td>
      <td class="num">${l.elevation ?? "—"}</td><td class="num">${l.kind === "floor_plan" ? fmt(l.z) : "—"}</td><td class="num">${l.kind === "floor_plan" ? fmt(l.height) : "—"}</td>
      <td class="mono small">${l.kind === "floor_plan" ? (l.translation || []).map((v) => (+v).toFixed(2)).join(", ") : "not modelled"}</td><td class="num">${(+l.confidence).toFixed(2)}</td></tr>`).join("")}</table>`;
}

// ------------------------------------------------------------------ benchmark
async function renderBenchmark() {
  let html = `<p>The engine is regression-tested against synthetic DXF drawings generated from plan specifications, so the
    reference geometry is exact. Wall precision/recall are length-based (centre lines within max(0.6·t, 8 cm)); rooms match at IoU ≥ 0.5.
    <b>These drawings are synthetic</b> — add your own drawings with reference geometry to measure accuracy on real projects.</p>`;
  try {
    const b = await (await fetch(BASE + "benchmark.json", { cache: "no-cache" })).json();
    const keys = ["wall_precision", "wall_recall", "room_precision", "room_recall", "room_boundary_iou", "door_precision", "door_recall",
      "window_precision", "window_recall", "false_positive_walls", "missed_walls", "manual_corrections_required", "seconds"];
    const cls = (k, v) => typeof v !== "number" || k.includes("walls") || k.includes("corrections") || k === "seconds" ? "" : v >= 0.95 ? "good" : v >= 0.8 ? "mid" : "bad";
    html += `<table class="grid"><tr><th>drawing</th>${keys.map((k) => `<th>${k.replace(/_/g, " ")}</th>`).join("")}</tr>` +
      Object.entries(b).map(([n, m]) => `<tr><td><b>${esc(n)}</b><div class="small muted">${esc(m.description || "")}</div></td>${keys.map((k) =>
        `<td class="num ${cls(k, m[k])}">${typeof m[k] === "number" ? (Number.isInteger(m[k]) ? m[k] : m[k].toFixed(2)) : esc(m[k] ?? "")}</td>`).join("")}</tr>`).join("") + "</table>";
  } catch (e) { html += "<p class='muted'>benchmark.json not available.</p>"; }
  html += `<h3>Evaluate the loaded sample</h3><p class="small muted">Available when a benchmark sample is loaded (uses its reference geometry, including your corrections).</p>
    <button class="btn" id="evalBtn">Evaluate current result</button><div id="evalOut"></div>`;
  $("#bench").innerHTML = html;
  $("#evalBtn").addEventListener("click", async () => {
    if (!S.model || !S.sampleRef) { $("#evalOut").innerHTML = "<p class='muted'>Load a benchmark sample first.</p>"; return; }
    const ref = await (await fetch(BASE + "samples/" + S.sampleRef)).text();
    const m = JSON.parse(await call("evaluate", { reference: ref }));
    $("#evalOut").innerHTML = `<table class="grid">${Object.entries(m).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${typeof v === "number" ? (+v).toFixed(3) : esc(v)}</td></tr>`).join("")}</table>`;
  });
}

// ------------------------------------------------------------------ exports
for (const b of $$("[data-export]")) b.addEventListener("click", async () => {
  if (!S.model) return alert("Process a drawing first.");
  const base = (S.fileName || "drawing").replace(/\.[^.]+$/, "") + (S.show === "sympoint" ? ".sympoint" : "");
  const kind = b.dataset.export;
  try {
    if (kind === "json") download(base + ".model.json", await call("export_json"), "application/json");
    if (kind === "sqlite") download(base + ".model.sqlite", new Blob([await call("export_sqlite")], { type: "application/x-sqlite3" }));
    if (kind === "glb") download(base + ".glb", new Blob([await call("export_glb")], { type: "model/gltf-binary" }));
    if (kind === "report") download(base + ".report.html", await call("export_report"), "text/html");
  } catch (e) { alert("Export failed: " + e.message); }
});

// ------------------------------------------------------------------ tabs + 3D
// The 3D view needs WebGL. When the browser cannot create it (GPU busy or blocked, hardware
// acceleration off), the rest of the app keeps working and the 3D tab says why.
let viewer3d;
try {
  viewer3d = new Editor3D($("#view3d"), (id) => { if (S.byId.has(id)) select(id); });
  validator = new Validator(viewer3d, () => ({ model: S.model, view: S.view }));   // room check by a local vision model (key C)
  viewer3d.onChange = scheduleSave;
  validator.onChange = scheduleSave;
} catch (e) {
  console.error("3D viewer unavailable:", e);
  viewer3d = { setData() {}, setVisible() {}, highlight() {}, resize() {} };
  $("#view3d").innerHTML = `<p class="small" style="padding:16px"><b class="err">The 3D view could not start:</b> ${esc(e.message || e)}<br>
    The browser did not give this page a WebGL context. Close other tabs that use 3D / the GPU, check that hardware
    acceleration is on (chrome://gpu), then reload. 2D review, validation and all exports (including .glb) still work.</p>`;
}
// Layer 3 panel: findings of a local vision model drawn on the 2D view; approved corrections re-run here
try {
  layer3 = new Layer3Panel({
    root: $("#l3Panel"),
    getRun: () => ({ fileName: S.fileName, fileBytes: S.fileBytes, method: S.show, corrections: S.corrections,
      sympoint: { ...spConfig(), url: spEndpoint() } }),
    world: () => $("#world"),
    has: (id) => S.byId.has(id),
    zoomTo: (bb) => {
      showTab("tab2d");
      const pad = 1.0, r = svg.getBoundingClientRect(), aspect = r.width / Math.max(r.height, 1);
      let w = bb[2] - bb[0] + 2 * pad, h = bb[3] - bb[1] + 2 * pad;
      if (w / h < aspect) w = h * aspect; else h = w / aspect;
      setVB([(bb[0] + bb[2]) / 2 - w / 2, -(bb[1] + bb[3]) / 2 - h / 2, w, h]);
    },
    select: (id) => select(id),
    applyCorrections: async (c) => {
      S.history.push(JSON.stringify(S.corrections));
      S.corrections = Object.assign(emptyCorr(), c);
      if (S.show) S.corrByMethod[S.show] = S.corrections;
      renderCorr(); drawPending();
      await rerun();
    },
    setStatus,
  });
} catch (e) { console.error("Layer 3 panel unavailable:", e); }
function showTab(id) {
  $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === id));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === id));
  if (id === "tab3d") viewer3d.resize();
  if (id === "tab2d" && S.view && !S.vb) fit();
}
for (const b of $$(".tabs button")) b.addEventListener("click", () => showTab(b.dataset.tab));
$("#show3dFloors").addEventListener("change", (e) => viewer3d.setVisible("floor", e.target.checked));
$("#show3dReview").addEventListener("change", (e) => viewer3d.setVisible("review", e.target.checked));
$("#show3dRoofs").addEventListener("change", (e) => viewer3d.setVisible("roof", e.target.checked));
function updateRoofBox(mesh) {
  $("#roof3dBox").style.display = mesh.meshes.some((m) => m.type === "roof") ? "" : "none";
  viewer3d.setVisible("roof", $("#show3dRoofs").checked);
}
$("#levels3d").addEventListener("change", (e) => viewer3d.setVisible("maxLevel", +e.target.value));
$("#show3dGlass").addEventListener("change", (e) => viewer3d.setVisible("window", e.target.checked));
$("#stack3d").addEventListener("change", async (e) => {
  if (!S.model || S.busy) return;
  // an edited 3D scene is re-arranged in place (instant, edits kept) instead of being rebuilt by Python
  if (viewer3d.dirty && viewer3d.setStacked && viewer3d.setStacked(e.target.checked)) return;
  S.busy = true;
  startJob(e.target.checked ? "Stacking the floors at their levels…" : "Laying the floors side by side as drawn…", false);
  try {
    const mesh = JSON.parse(await call("sp_mesh", { stack: e.target.checked }));
    S.data.mesh = mesh;
    viewer3d.setData(mesh, S.model);
    updateRoofBox(mesh);
    viewer3d.setVisible("maxLevel", +$("#levels3d").value);
  } catch (err) { alert("3D rebuild failed: " + err.message); }
  finally { setLoading(null); S.busy = false; }
});
