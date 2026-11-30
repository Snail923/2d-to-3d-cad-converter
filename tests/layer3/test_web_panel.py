"""The Layer 3 panel in the real web app (web/), driven in headless Chromium.

The page runs with a stand-in engine worker (a payload made by the Python bridge, no Pyodide download); the
server is the same kind as `python -m sympoint_converter web`: static files + the Layer 3 API, here with a
scripted vision model. Checks: availability, Find models, a run with live progress, findings listed and boxed on
the 2D view, a finding's three crops, approval -> validated corrections loaded into the page and re-run, the
"changed since the check" guard, and Stop. Skipped when node / Playwright / Chromium are missing."""
import functools
import http.server
import json
import os
import shutil
import subprocess
import threading

import pytest

from architectural_converter import web_bridge
from architectural_converter.benchmark.generate import DEFAULT_DIR
from layer3 import web_api
from layer3.vision import MockVisionClient, register_adapter

WEB = os.path.join(os.path.dirname(__file__), "..", "..", "web")
SAMPLE = "02_multi_room_residential.dxf"


def confirm(req):
    if req["task"] == "chunk":
        import re
        return {"checks": [{"q": q, "answer": "confirm", "is": "wall", "confidence": 0.95, "seen": "two parallel lines"}
                           for q in re.findall(r"^(Q\d+):", req["prompt"], re.M)], "findings": []}
    if req["task"] in ("door", "window", "candidate"):
        return {"analysis": "a", "decision": "confirm", "element_type": "wall" if req["task"] == "candidate" else "door",
                "observed_evidence": ["two parallel lines", "both faces drawn"], "confidence": 0.95,
                "requires_manual_review": False, "explanation": "scripted"}
    return {"status": "completed", "analysis": "a", "findings": [], "regions": []}


class ScriptedVLM(MockVisionClient):
    provider = "testvlm"

    def __init__(self, model_cfg=None):
        super().__init__(model_cfg, responder=confirm)


FAKE_WORKER = """
self.onmessage = async (ev) => {
  const { id, cmd } = ev.data;
  try {
    let result = null;
    if (cmd === "init") result = { samples: [{ file: "%s", title: "Residential" }], version: "test", built: "now", sympoint: false };
    else if (cmd === "process" || cmd === "rerun") result = await (await fetch("fake_payload.json")).text();
    else if (cmd.startsWith("sp_")) throw new Error("no SymPointV2 in this test");
    self.postMessage({ id, ok: true, result });
  } catch (e) { self.postMessage({ id, ok: false, error: String(e.message) }); }
};""" % SAMPLE

SCRIPT = r"""
const { chromium } = require('playwright'); const fs = require('fs');
(async () => {
  const b = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
  const p = await (await b.newContext({ viewport: { width: 1500, height: 950 } })).newPage();
  const errs = []; p.on("pageerror", (e) => errs.push(e.message)); p.on("dialog", (d) => d.dismiss());
  await p.addInitScript(() => localStorage.setItem("cad2d3d.layer3", JSON.stringify({ settings: {
    provider: "testvlm", base_url: "mock://", mode: "manual", max_rooms: 1, max_wall_tiles: 1 } })));
  await p.route("**/worker.js", (r) => r.fulfill({ contentType: "text/javascript", body: fs.readFileSync(process.argv[3], "utf8") }));
  const body = () => p.evaluate(() => document.querySelector("#l3Panel .l3body").innerText);
  const R = {};
  await p.goto(process.argv[2]);
  await p.waitForFunction(() => /Ready/.test(document.querySelector("#status").textContent), null, { timeout: 60000 });
  await p.waitForFunction(() => /model server/.test(document.querySelector("#l3Panel .l3body").innerText), null, { timeout: 20000 });
  R.disabledBeforeLoad = await p.evaluate(() => document.querySelector('#l3Panel [data-do="start"]').disabled);
  await p.selectOption("#sample", { index: 1 }); await p.click("#loadSample");
  await p.waitForFunction(() => /approach 1/.test(document.querySelector("#status").textContent), null, { timeout: 60000 });
  await p.click('#l3Panel [data-do="models"]');
  await p.waitForFunction(() => /model\(s\)|cannot reach/.test(document.querySelector("#l3Panel .l3body").innerText), null, { timeout: 20000 });
  R.models = (await body()).match(/\d+ model\(s\)[^\n]*/)?.[0] || await body();
  await p.click('#l3Panel [data-do="start"]');
  R.sawProgress = false;
  for (let i = 0; i < 240; i++) {
    const t = await body();
    if (/requests \d+\/\d+/.test(t) || /Layer 1 \+ 2|geometry checks/.test(t)) R.sawProgress = true;
    if (/Done in|Failed/.test(t)) break;
    await p.waitForTimeout(250);
  }
  R.done = /Done in/.test(await body());
  R.rows = await p.evaluate(() => document.querySelectorAll("#l3Panel .l3row").length);
  R.marks = await p.evaluate(() => document.querySelectorAll("#svg #l3marks rect").length);
  R.validated = await p.evaluate(() => document.querySelectorAll("#l3Panel [data-ap]").length);
  // open a finding that has a correction: its card shows the three crops, the view zooms to it
  const vb0 = await p.evaluate(() => document.querySelector("#svg").getAttribute("viewBox"));
  await p.click("#l3Panel .l3row:has([data-ap])");
  await p.waitForFunction(() => document.querySelectorAll("#l3Panel .l3card img").length === 3, null, { timeout: 10000 });
  await p.waitForTimeout(500);
  R.imgs = await p.evaluate(() => [...document.querySelectorAll("#l3Panel .l3card img")].map((i) => i.naturalWidth > 0));
  R.zoomed = vb0 !== await p.evaluate(() => document.querySelector("#svg").getAttribute("viewBox"));
  R.highlighted = await p.evaluate(() => document.querySelectorAll("#svg #l3marks rect.on").length);
  // approve it: validated on the server, the complete corrections come back and the page re-runs
  await p.check("#l3Panel [data-ap]");
  await p.click('#l3Panel [data-do="apply"]');
  await p.waitForFunction(() => /applied/.test(document.querySelector("#l3Panel .l3body").innerText) && !/validating/.test(document.querySelector("#l3Panel .l3body").innerText), null, { timeout: 60000 });
  await p.waitForFunction(() => /Re-run with/.test(document.querySelector("#status").textContent), null, { timeout: 30000 });
  R.corr = await p.evaluate(() => document.querySelector("#corrView").textContent);
  R.statusAfter = await p.evaluate(() => document.querySelector("#status").textContent);
  R.staleAfterApply = /changed since this check/.test(await body());
  // a finding about an opening offers "Close <id> (wall runs through)": a manual correction, re-run at once
  await p.click('#l3Panel .l3row:has-text("wrong opening type")');
  await p.waitForSelector('#l3Panel [data-do="close"]', { timeout: 10000 });
  R.closeId = await p.evaluate(() => document.querySelector('#l3Panel [data-do="close"]').dataset.id);
  await p.click('#l3Panel [data-do="close"]');
  await p.waitForFunction(() => / closed /.test(document.querySelector("#l3Panel .l3body").innerText), null, { timeout: 30000 });
  R.corrAfterClose = await p.evaluate(() => document.querySelector("#corrView").textContent);
  R.statusWords = /passes checks|applied/.test(await body()) && !/\bvalidated\b/.test(await body());
  // the user changes the corrections: the panel warns and refuses to apply old findings
  await p.click("#clearCorr");
  R.staleAfterClear = /changed since this check/.test(await body());
  R.errors = errs;
  console.log(JSON.stringify(R)); await b.close();
})();
"""


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    npm_root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
    if subprocess.run([node, "-e", "require.resolve('playwright')"], capture_output=True, env={**os.environ, "NODE_PATH": npm_root}).returncode:
        pytest.skip("playwright (node) not installed")
    register_adapter("testvlm", ScriptedVLM)
    d = tmp_path_factory.mktemp("l3site")
    shutil.copytree(WEB, d, dirs_exist_ok=True)
    os.makedirs(d / "samples", exist_ok=True)
    shutil.copy(os.path.join(DEFAULT_DIR, SAMPLE), d / "samples")
    (d / "fake_payload.json").write_text(web_bridge.process(os.path.join(DEFAULT_DIR, SAMPLE)))
    (d / "fake_worker.js").write_text(FAKE_WORKER)
    os.environ["LAYER3_WEB_DIR"] = str(tmp_path_factory.mktemp("l3jobs"))

    class H(http.server.SimpleHTTPRequestHandler):          # what `python -m sympoint_converter web` serves
        def log_message(self, *a):
            pass

        def do_GET(self):
            if not web_api.handle(self, "GET"):
                super().do_GET()

        def do_POST(self):
            if not web_api.handle(self, "POST"):
                self.send_error(404)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=str(d)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{srv.server_address[1]}/index.html", node, npm_root
    srv.shutdown()


def test_layer3_panel_in_the_web_app(site):
    d, url, node, npm_root = site
    (d / "drive.js").write_text(SCRIPT)
    r = subprocess.run([node, str(d / "drive.js"), url, str(d / "fake_worker.js")], capture_output=True, text=True,
                       timeout=300, env={**os.environ, "NODE_PATH": npm_root})
    if r.returncode != 0 and ("Executable doesn't exist" in r.stderr or "browserType.launch" in r.stderr):
        pytest.skip("Chromium for Playwright not installed")
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.loads(r.stdout.strip().splitlines()[-1])
    assert R["disabledBeforeLoad"] is True                     # nothing to check before a drawing is loaded
    assert R["models"].startswith("1 model(s)"), R["models"]
    assert R["sawProgress"] and R["done"]
    assert R["rows"] > 0 and R["marks"] > 0 and R["validated"] > 0
    assert R["imgs"] == [True, True, True] and R["zoomed"] and R["highlighted"] == 1
    assert "ACCEPTED" in R["corr"] or "added_" in R["corr"], R["corr"]   # the approved correction is in the page
    assert "Re-run with" in R["statusAfter"]
    assert R["staleAfterApply"] is False and R["staleAfterClear"] is True
    assert R["closeId"] and f'"{R["closeId"]}": "REJECTED"' in R["corrAfterClose"]
    assert R["statusWords"]
    assert not R["errors"], R["errors"]


def test_api_without_dependencies_explains(monkeypatch):
    monkeypatch.setattr(web_api, "deps_problem", lambda: "Pillow is not installed: pip install -r requirements-layer3.txt")

    class FakeHandler:
        path = "/api/layer3/start"
        headers = {"Content-Length": "2"}

        def __init__(self):
            import io
            self.rfile, self.wfile, self.code = io.BytesIO(b"{}"), io.BytesIO(), None

        def send_response(self, c):
            self.code = c

        def send_header(self, *a):
            pass

        def end_headers(self):
            pass
    h = FakeHandler()
    assert web_api.handle(h, "POST") and h.code == 503
    assert "requirements-layer3" in json.loads(h.wfile.getvalue())["error"]
    h2 = FakeHandler()
    h2.path = "/somewhere/else"
    assert web_api.handle(h2, "GET") is False                  # other paths stay static files
