# Layer 3: local vision-based verification and correction

Layer 3 checks the building model that Layer 1 + 2 built (either approach: rules, or SymPointV2)
against the original drawing, and proposes corrections. A **local** vision-language model
(LM Studio, Ollama or any OpenAI-compatible server) acts as an inspector. It never edits the model and
never invents geometry: it judges what is drawn, while the coordinates of every correction come from
the CAD linework, and every correction is validated and applied through Layer 2's own corrections
and re-run, so it can always be rolled back.

> **Status.** The pipeline is complete and tested with mocked and oracle answers. It has **not** been
> measured with a real local vision model yet (this environment has no GPU or model server). The
> benchmark below says what the deterministic part and the plumbing achieve; how much a real model
> adds must be measured on your machine with `python -m layer3 benchmark` (see *Benchmark*).
> Nothing here supports a claim of 95 % accuracy.

## 1. How it connects to Layer 1 and Layer 2

```
DXF ─ Layer 1 (ingest, units, normalisation: RawEntity keeps handle/layer/block) ─┐
      Layer 2 approach 1 (rules)  or  approach 2 (SymPointV2 labels) ─────────────┴─ PipelineState / archmodel
                                                                                    │
layer3/core/layer2_adapter.PlanView  (read-only: elements, status, evidence, source DXF entities, DXF→model transform)
   │
   ├─ preprocessing/discrepancy_detector   deterministic regions (+ exact CAD candidates)      no model
   ├─ preprocessing/crop_generator         original / reconstructed / overlay images per view   no model
   ├─ inspection/*                         Stage A overview → B rooms → C wall strips → D doors / windows
   │                                       → geometric candidates (closed questions)           local VLM
   ├─ core/finding_manager                 findings in DXF world coordinates, real handles only
   ├─ corrections/correction_engine        proposals; geometry from the CAD, never from the model
   ├─ corrections/correction_validator     static checks, then trial re-run checks
   └─ corrections/correction_executor      Layer 2 corrections + pipeline.rerun() (apply / roll back)
```

* **No Layer 1 / Layer 2 code was changed.** Layer 3 is a separate package (`layer3/`), CPython only;
  it is not bundled into the browser app (which zips `architectural_converter/` only).
* **Input** is the live `PipelineState` (it needs the original linework to render the drawing, so the
  exported JSON alone is not enough: Layer 3 re-runs Layer 1 + 2 on the DXF, which is deterministic).
* **Corrections** compile into the corrections format Layer 2 already supports
  (`architectural_converter/pipeline/corrections.py`): `status_overrides`, `added_walls`, `wall_edits`,
  `wall_cuts`, `added_openings`, `opening_edits`, `opening_type_overrides`, `room_overrides`. Applying is
  `pipeline.rerun(state, base + fragments)`; rolling back is the same re-run without the fragment. The DXF
  and the detection cache are never modified.
* **Approach 2** (`--method sympoint`) works the same way: `SymPointPipeline` has the same `rerun`.
  Its own settings can be passed as `{"_sympoint": {...}}` in the Layer 2 configuration.
* **The browser room check** (`web/validator.js`, key **C** in the 3D editor) stays as it is. Layer 3
  reuses its drawing conventions: the symbol catalog takes its descriptions from
  `web/validation_guideline.md` and its reference images from `web/validation_examples.json`, so they are
  written once. Layer 3's output can be loaded into the web app with **Load corrections**.

## 2. Hierarchical inspection

| stage | view | what the model is asked | output |
|---|---|---|---|
| geometry (no model) | – | – | regions: Layer 2 validation issues + `unexplained_wall_linework`, `rejected_wall_with_support`, `unexplained_door_arc`, `door_arc_on_non_door`, `glazing_in_wall`, `glazing_in_opening`, `unsupported_wall_interval`, `window_on_interior_wall`, `door_not_connecting` |
| A overview | whole floor, 8×8 labelled grid, legend | which AREAS need a closer look | regions (grid cells) that raise the priority of rooms / walls there |
| **B chunks** (default) | square chunks of fixed size (5 m core + 0.8 m faded context), 3×3 grid, tags only inside the core, numbered question boxes | every geometric question of the chunk (Q1..Qn) + up to 5 other problems inside the core | verdicts on the regions + findings |
| B′ rooms (off by default) | one room + margin, 4×4 grid, tags | boundaries, gaps, duplicates, doors, windows, outline, neighbours, misclassified objects | findings |
| C walls (off by default) | oriented strips along each wall (wall horizontal), 4 m tiles overlapping 25 %, full length | continuity, thickness, junctions, openings, false / missing openings, duplicates | findings with a position along the strip |
| D doors / windows | square crop around each candidate, framed | closed question: confirm / reject / uncertain + what the linework actually is | verdict on a candidate |
| candidates | same, for wall / room regions | closed question | verdict |

Candidates come from **active search**: arcs, gaps and glazing that *no* element explains, not only from
what Layer 2 already found. Regions are inspected in priority order within configurable limits.

**What the model sees.** Three images of exactly the same frame: ORIGINAL (black on white), RECONSTRUCTED
(coloured, every element tagged W1 / D1 / N1 / O1 / R1 / C1 / S1 / H1), OVERLAY (original light grey,
reconstruction on top, unexplained original lines red, conflicts magenta, uncertain yellow, openings blue,
rooms orange); for candidate checks up to two catalog reference images. Plus JSON metadata (tagged
elements with type / status / size, the geometric checks inside the crop, entity counts by type / layer /
block) and the relevant symbol catalog section.

**What the model may answer.** Only tags shown in the images and grid cells (or a 0–1 position along a wall
strip). Unknown tags / cells are refused and the model is asked again with the error. It cannot give
coordinates, handles or ids.

### Chunk inspection and speed

Room crops had two problems: a crop always shows parts of the neighbouring rooms, which the model then reported
as if they belonged to the room, and a large room shrinks small symbols. A room request was also large (about
15 000 characters of text and three images of about 1 340 vision tokens each, plus a long written analysis), so a
local model needed 200-400 s per room.

Chunks fix both:

* **Fixed scale, no neighbours.** Every chunk covers `chunks.size_m` of the drawing at `chunks.px` pixels, so a door
  looks the same everywhere. Only the core counts: the `overlap_m` border is faded, only elements inside the core get
  tags, and a finding is placed on the part of its element inside the core. A geometric question belongs to the
  chunk whose core holds its centre (asked exactly once); the same problem seen by two chunks is one finding.
* **One small request per chunk.** All questions of the chunk are answered together (numbered red boxes Q1..Qn;
  several checks about one opening become one typed question). Two images (original + overlay) at 672 px ≈ 576
  vision tokens each, about 2 300 characters of text (one line per element), the symbol catalog in the system prompt
  (identical for every request, so the server can keep it in its prompt cache), and a 700-token answer cap.
* **Nothing to check, nothing sent.** Chunks without a geometric check and without an uncertain element are
  skipped (`chunks.skip_clean`). On the real apartment plan: 24 requests for the whole floor.
* **Visible cost.** Every request is logged with its seconds and token counts, including the characters of hidden
  "thinking" when the server reports them; the web panel draws the chunks on the drawing as they are checked.

Settings (`chunks.*`, also in the web panel under *what to check*): `size_m` (smaller = more detail, more requests),
`overlap_m`, `px`, `images` (add `reconstructed` for a third image), `skip_clean`, `max_chunks`, `max_questions`
(the rest are asked one by one by the separate stages), `max_findings`, `max_output_tokens`.

If requests are still slow, the log tells why:

* many **output tokens** or **thinking characters**: a reasoning model is thinking before it answers. Tick
  *short answers: no hidden thinking* (`model.no_think`: appends `/no_think`, honoured by Qwen3-style models) or
  use a non-reasoning vision model (e.g. Qwen2.5-VL 7B Instruct).
* many **prompt tokens**: lower `chunks.px` (e.g. 560) or keep two images.
* seconds high with few tokens: the model is not fully on the GPU, or is reloaded per request. In LM Studio raise
  *GPU offload* to the maximum, keep the model loaded (no auto-unload / JIT), and give it a context length of at least
  8 192 tokens so the system prompt stays cached.

## 3. Coordinates

`preprocessing/coordinate_transform.py`: every view is an `ImageFrame` (3×3 affine). Chain:
`dxf_world --Layer 1 transform--> model (m) --frame--> image pixels` (origin top-left, **y down**), with
optional rotation (wall strips). `crop_to_parent()` maps crop pixels to overview pixels; `to_dxf(px)` maps
pixels to DXF. Every frame is stored in the report (`model_to_px`, `dxf_to_model`, `crop_to_parent_px`).
Findings are located by element (exact), grid cell (cell box) or strip position (≈ 1.2 m box), and the
precision is recorded. Corrections never use model pixels: their geometry is the CAD candidate.

## 4. Findings and corrections

Schemas: `layer3/schemas/` (`inspection_response`, `candidate_response` = model output;
`finding`, `correction` = internal records, validated).

Example finding and correction (abridged; full record in [`layer3_example.json`](layer3_example.json)). Real output of a
run on benchmark drawing 02 with the window detector disabled; the model answer was **mocked** (a confirming
answer with confidence 0.96), everything else (region, geometry, handles, validation, application) is real.
Drawing units are cm at a 1000 m / 2000 m survey offset, hence the DXF coordinates. The three images the model got:

| original CAD | reconstructed (tags) | overlay (red: unexplained lines) |
|---|---|---|
| ![](layer3_example/window_region_0029.original.png) | ![](layer3_example/window_region_0029.reconstructed.png) | ![](layer3_example/window_region_0029.overlay.png) |

```json
{
 "finding_id": "finding_0003",
 "inspection_type": "window",
 "category": "window",
 "issue_type": "missing_window",
 "origin": "vision+deterministic",
 "verdict": "error",
 "decision": "confirm",
 "element_type": "window",
 "description": "Lines run inside the band of exterior_wall wall_0167 over 1.50 m with no window or opening there (glazing, or a sliding door / closet front in an interior wall).",
 "original_cad_evidence": [
  "2 line(s) parallel to the wall strictly inside its 0.30 m band",
  "wall classification: exterior_wall",
  "10 original entities in the area; types {'LWPOLYLINE': 6, 'LINE': 4}; layers {'MURS': 6, 'FENETRES': 4}"
 ],
 "model_evidence": [
  "both wall face lines stop at the frame",
  "two thin parallel lines inside the wall thickness"
 ],
 "source_entities": [
  {
   "handle": "C1",
   "type": "LINE",
   "layer": "FENETRES",
   "block": null
  },
  {
   "handle": "C2",
   "type": "LINE",
   "layer": "FENETRES",
   "block": null
  }
 ],
 "reconstructed_element_ids": [
  "wall_0167"
 ],
 "location": {
  "coordinate_system": "dxf_world",
  "x": 100000.0,
  "y": 200625.0,
  "bbox": [99900.0, 200450.0, 100100.0, 200800.0],
  "precision": "exact_cad"
 },
 "confidence": 0.96,
 "combined_confidence": 0.912,
 "proposed_correction": {
  "operation": "ADD_WINDOW",
  "value": "window",
  "correction_id": "correction_0001",
  "geometry_status": "exact_cad"
 },
 "requires_manual_review": false,
 "images": {
  "original": "layer3_example/window_region_0029.original.png",
  "reconstructed": "images/window_region_0029.reconstructed.png",
  "overlay": "images/window_region_0029.overlay.png"
 }
}
```

```json
{
 "correction_id": "correction_0001",
 "operation": "ADD_WINDOW",
 "target_element_ids": [
  "wall_0167"
 ],
 "parameters": {
  "start": [0.15, 5.65],
  "end": [0.15, 7.15],
  "host_wall": "wall_0167",
  "type": "window",
  "width": 1.5
 },
 "parameters_dxf": {
  "start": [100000.0, 200550.0],
  "end": [100000.0, 200700.0]
 },
 "geometry_status": "exact_cad",
 "source_finding_ids": [
  "finding_0003"
 ],
 "confidence": {
  "model": 0.96,
  "geometric_support": 0.8,
  "evidence_quality": 1.0,
  "combined": 0.912,
  "band": "strong",
  "basis": "model + geometry"
 },
 "action": "auto_eligible",
 "layer2_corrections": {
  "added_openings": [
   {
    "type": "window",
    "start": [0.15, 5.65],
    "end": [0.15, 7.15],
    "wall": "wall_0167"
   }
  ]
 },
 "status": "applied",
 "validation": {
  "static": {
   "passed": true,
   "checks": [
    "coordinates_finite",
    "coordinates_in_drawing",
    "target_category",
    "target_unchanged",
    "host_wall",
    "width_plausible",
    "on_host_axis",
    "along_host",
    "no_overlapping_opening"
   ]
  },
  "trial": {
   "passed": true,
   "checks": {
    "layer2_applied_it": "",
    "opening_hosted": "hosted manual openings 0 -> 1",
    "no_new_errors": "errors 0 -> 0",
    "few_new_warnings": "warnings 22 -> 22",
    "rooms_kept": "live rooms 14 -> 14"
   }
  }
 }
}
```

| operation | geometry from | compiles to |
|---|---|---|
| ADD_WALL | parallel CAD pair / rejected candidate / Layer 2 hypothesis | `added_walls` / `status_overrides: ACCEPTED` |
| REMOVE_FALSE_WALL, REMOVE_FALSE_OPENING | the element | `status_overrides: REJECTED` |
| MOVE_WALL, RECONNECT_WALL (free end extended along its axis to the next wall) | CAD / walls | `wall_edits` |
| MERGE_WALL_SEGMENTS (collinear only) | the two walls | `wall_edits` + `status_overrides` |
| SPLIT_WALL (wall bridged across an undrawn gap) | the gap interval | `wall_cuts` |
| ADD_DOOR / ADD_WINDOW | swing arc + host wall / glazing interval | `added_openings` (hosted by Layer 2) |
| MOVE_DOOR / MOVE_WINDOW / RESIZE_OPENING | – (manual geometry) | `opening_edits` |
| RECLASSIFY_OPENING | the element | `opening_type_overrides` |
| MERGE_ROOM / SPLIT_ROOM / REPAIR_ROOM_BOUNDARY / RECLASSIFY_ROOM | rooms | `room_overrides` |

When the model reports a problem but no CAD geometry defines the fix (`needs_refinement`), the finding stays
a manual-review item with its candidate area; it is never compiled or applied.

**Validation.** Static: coordinates finite and inside the drawing; targets exist, have the expected category and
did not move since the finding (earlier corrections can renumber elements); not a decision a person made;
plausible lengths / widths / thicknesses; opening along and on its host wall, no overlap with another opening;
new wall not a duplicate; CAD support of restored walls; room polygons valid and not overlapping others.
Trial (after `rerun`): Layer 2 did not skip the edit, the change is visible (wall added, opening hosted, element
rejected / re-typed), no new validation errors, ≤ 2 new warnings, no room lost unless the operation merges or
removes boundaries. A failed trial is rolled back.

## 5. Confidence policy and modes

`combined = (0.45 · model + 0.35 · CAD support + 0.20 · evidence quality)`, capped below *strong* without CAD
support (≥ 0.6) and at 0.8 without a model. Bands (provisional, **not calibrated**): ≥ 0.90 strong (eligible
for automatic application), ≥ 0.70 probable (validate, then review), ≥ 0.40 ambiguous (manual), below: do not
apply. "uncertain" answers are capped at 0.5 model confidence. Outcomes are logged to `calibration_log.jsonl`
to fit the bands later.

| mode | what happens |
|---|---|
| `suggest` (default) | findings + validated proposals; the model is never changed |
| `auto` | proposals in band *strong* that pass static and trial validation are applied (one by one, rollback on failure) |
| `manual` | validated proposals wait; tick them in the HTML report → **Download approvals** → `python -m layer3 approve` |

## 6. Setup of the local model

```bash
pip install -r requirements.txt -r requirements-layer3.txt      # Pillow, PyYAML, jsonschema
```

**LM Studio** (default): download a vision model (e.g. a Qwen2.5-VL 7B or Gemma 3 build; the *type* column must
say **vlm**), load it, *Developer* tab → *Start server* (`http://localhost:1234`). Layer 3 reads
`/api/v0/models` to find the loaded vision model and its context length, and uses structured output
(`response_format: json_schema`).

**Ollama** (≥ 0.5 for JSON-schema output): `ollama pull qwen2.5vl:7b`, then provider `ollama`
(`http://localhost:11434`). Vision support is read from `/api/show` (`capabilities`).

**Other servers** (llama.cpp server, vLLM, LocalAI): provider `openai_compatible`; they do not report vision
support, so use `--probe` (a test image is sent). A new server type is one adapter class
(`layer3.vision.register_adapter`).

Configuration: defaults in `layer3/config/layer3_config.yaml`; your settings in `./layer3.local.yaml`
(git-ignored) or the path in `LAYER3_CONFIG`; environment variables `LAYER3_PROVIDER`, `LAYER3_BASE_URL`,
`LAYER3_MODEL`, `LAYER3_API_KEY`, `LAYER3_TIMEOUT_S`, `LAYER3_MODE`. Example `layer3.local.yaml`:

```yaml
model:
  provider: lmstudio
  base_url: http://localhost:1234
  model: qwen2.5-vl-7b-instruct       # empty: the loaded vision model
  timeout_s: 300
  max_image_side_px: 1024             # lower for small context windows
  context_window: 16384               # Ollama num_ctx
limits: {max_rooms: 20, max_wall_tiles: 60}
```

```bash
python -m layer3 check-model --probe          # reachable? which model? vision? structured output?
```

## 7. Running

```bash
python -m layer3 run plan.dxf -o out/                         # suggestion only
python -m layer3 run plan.dxf -o out/ --method sympoint       # on approach 2's result
python -m layer3 run plan.dxf -o out/ --mode auto             # apply strong, validated corrections
python -m layer3 run plan.dxf -o out/ --no-vision             # deterministic checks only (no model)
python -m layer3 run plan.dxf -o out/ --corrections plan.corrections.json   # on top of your own corrections
python -m layer3 approve out/plan.layer3/report.json --approvals approvals.json
```

Outputs in `out/<drawing>.layer3/`: `report.html` (summary, overview, every finding with its three crops,
evidence, confidence, proposed correction and validation status, approval checkboxes), `report.json`
(everything, incl. the frames and every model request / answer), `images/`, `correction_history.jsonl`,
`layer3.corrections.json` (only Layer 3's changes) and `<drawing>.corrected.corrections.json` (your
corrections + Layer 3's: use it with `--corrections`, or in the web app: *2D review* → **Load corrections**,
which re-runs with it).

### In the web app (live)

```bash
pip install -r requirements-layer3.txt
python -m sympoint_converter web            # add --no-gpu if you only use approach 1
```

1. Start your model server (LM Studio: load a vision model, *Developer* → *Start server*; Ollama: `ollama serve`).
   CORS is **not** needed: the page talks to its own local server, which calls the model.
2. Load a drawing and choose the method as usual.
3. In the **Layer 3 · vision check** panel (right side): model server, address, **Find models**, mode
   (*suggest only*, *suggest, I approve*, *apply strong, validated corrections*). Keep the limits small for a first
   try (*what to check*: 3 rooms, 6 wall strips, 10 door / 10 window candidates).
4. **Check approach 1 / 2 result.** The page sends the drawing, the method and its current corrections; the server
   re-runs the same pipeline and runs Layer 3. Progress (stage, requests done / planned, log) and the findings appear
   while it runs; **Stop** ends it with what has been found so far.
5. Findings are numbered boxes on the 2D drawing (red error, orange possible error, yellow uncertain, violet not
   reviewed by a model, green dismissed). Click one (box or list row): the view zooms to it, the elements and their DXF
   lines are highlighted, and the card shows the three images the model got, its answer and observations, the CAD
   evidence and the proposed correction with its validation.
6. **Apply this correction** / tick several and **Apply selected**: the server validates and trial-applies them
   (same checks as `layer3 approve`) and returns the complete corrections; the page loads them and re-runs. Undo with
   *Undo last* in *Manual corrections*. In auto mode, **Load result** loads what Layer 3 applied.
7. If you change the drawing, the method or the corrections after a check, the panel says so and refuses to apply
   its (now possibly outdated) corrections until you check again. **Full report** opens the HTML report of the run.

The API (`layer3/web_api.py`, under `/api/layer3/` on 127.0.0.1 only) is optional: without `requirements-layer3.txt`
or on a static server (GitHub Pages) the panel explains what is missing and the rest of the app is unchanged.

Python:

```python
from layer3.config import Layer3Config
from layer3.core.verification_pipeline import VerificationPipeline, run_layer2

pipe, state = run_layer2("plan.dxf", method="rules")
report = VerificationPipeline(Layer3Config({"mode": "suggest"})).run(pipe, state, "out/")
```

**Cost.** On the real `samples/real/apartment-building-plan.dxf` (18 k entities, 40 rooms, 144 walls) the
default limits give ≈ 260 requests (1 overview, 40 rooms, 120 wall strips, ≈ 100 candidates). Layer 3's own
work (detection, rendering) takes ≈ 70 s; the model time comes on top (a 7 B VLM on a consumer GPU: roughly
5–20 s per request). Answers are cached: unchanged regions are not sent again. Lower `limits.*` or disable
stages for faster runs.

## 8. Benchmark

`python -m layer3 benchmark` injects faults into the 13 benchmark drawings (window detector off, door detector
off, 20 % of the correct walls rejected; and a clean run for false alarms), then measures per category before /
after Layer 3, how many missed elements Layer 3 flags, and how many applied corrections are right or wrong
(judged against the reference geometry). Answers from the configured model, `--no-vision` (deterministic only;
validated suggestions of band *probable* or better accepted) or `--oracle` (answers from the reference: an
upper bound of the pipeline, **not a model result**).

Results on the 13 synthetic benchmark drawings (52 cases per table; precision / recall averaged over drawings,
counts summed). Same acceptance policy in both: validated corrections of band *probable* or better are applied
(*strong* is what `--mode auto` applies by itself).

Layer 3 benchmark - answers: **none (deterministic checks only)**; applied: validated corrections of band probable or better

| scenario | stage | wall_recall | wall_precision | door_recall | door_precision | window_recall | window_precision | room_recall | room_boundary_iou | manual_corrections_required |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | Layer 1+2 | 1.0 | 0.9883 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9932 | 4 |
| clean | + Layer 3 applied | 1.0 | 0.9883 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9932 | 4 |
| no_windows | Layer 1+2 | 0.9946 | 0.9884 | 1.0 | 1.0 | 0.0 | 0.0 | 0.9872 | 0.993 | 95 |
| no_windows | + Layer 3 applied | 0.9946 | 0.9884 | 1.0 | 1.0 | 0.7751 | 0.8462 | 0.9872 | 0.993 | 26 |
| no_doors | Layer 1+2 | 0.9983 | 0.9872 | 0.0 | 0.0 | 1.0 | 1.0 | 0.9905 | 0.993 | 119 |
| no_doors | + Layer 3 applied | 0.9983 | 0.9872 | 0.9851 | 0.9823 | 1.0 | 1.0 | 0.9905 | 0.993 | 14 |
| dropped_walls | Layer 1+2 | 0.9057 | 0.986 | 1.0 | 1.0 | 0.8974 | 1.0 | 0.5129 | 0.8943 | 96 |
| dropped_walls | + Layer 3 applied | 0.9893 | 0.9849 | 1.0 | 1.0 | 0.9615 | 1.0 | 0.9542 | 0.9909 | 16 |

| scenario | missed doors flagged | missed windows flagged | missed walls flagged | corrections applied | applied wrong | false correction rate | rolled back | rejected |
|---|---|---|---|---|---|---|---|---|
| clean | 0/0 | 0/0 | 0/0 | 0 | 0 | None | 1 | 1 |
| no_windows | 0/0 | 80/90 | 0/0 | 69 | 0 | 0.0 | 2 | 0 |
| no_doors | 106/106 | 0/0 | 0/0 | 113 | 7 | 0.062 | 1 | 1 |
| dropped_walls | 0/0 | 0/6 | 22/23 | 45 | 1 | 0.022 | 9 | 1 |

Layer 3 benchmark - answers: **oracle (reference geometry; upper bound, not a model)**; applied: validated corrections of band probable or better

| scenario | stage | wall_recall | wall_precision | door_recall | door_precision | window_recall | window_precision | room_recall | room_boundary_iou | manual_corrections_required |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | Layer 1+2 | 1.0 | 0.9883 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9932 | 4 |
| clean | + Layer 3 applied | 1.0 | 0.9915 | 1.0 | 1.0 | 1.0 | 0.989 | 1.0 | 0.9939 | 4 |
| no_windows | Layer 1+2 | 0.9946 | 0.9884 | 1.0 | 1.0 | 0.0 | 0.0 | 0.9872 | 0.993 | 95 |
| no_windows | + Layer 3 applied | 0.9946 | 0.9915 | 1.0 | 0.989 | 0.845 | 0.9231 | 0.9872 | 0.9935 | 17 |
| no_doors | Layer 1+2 | 0.9983 | 0.9872 | 0.0 | 0.0 | 1.0 | 1.0 | 0.9905 | 0.993 | 119 |
| no_doors | + Layer 3 applied | 0.9983 | 0.9903 | 0.9494 | 0.9872 | 1.0 | 0.989 | 0.9905 | 0.9937 | 15 |
| dropped_walls | Layer 1+2 | 0.9057 | 0.986 | 1.0 | 1.0 | 0.8974 | 1.0 | 0.5129 | 0.8943 | 96 |
| dropped_walls | + Layer 3 applied | 0.9864 | 0.9876 | 1.0 | 1.0 | 0.9487 | 0.9872 | 0.9432 | 0.9925 | 18 |

| scenario | missed doors flagged | missed windows flagged | missed walls flagged | corrections applied | applied wrong | false correction rate | rolled back | rejected |
|---|---|---|---|---|---|---|---|---|
| clean | 0/0 | 0/0 | 0/0 | 4 | 0 | 0.0 | 0 | 1 |
| no_windows | 0/0 | 80/90 | 0/0 | 84 | 0 | 0.0 | 1 | 0 |
| no_doors | 106/106 | 0/0 | 0/0 | 110 | 0 | 0.0 | 0 | 1 |
| dropped_walls | 0/0 | 0/6 | 22/23 | 45 | 0 | 0.0 | 9 | 24 |

How to read them:

* **Detection** (what Layer 3 flags, independent of any model): 106 / 106 missing doors, 80 / 90 missing windows,
  22 / 23 dropped walls. The unflagged windows are drawn so that, once the window detector is off, neither glazing
  inside a wall band nor a gap with glazing remains. The 6 windows lost in `dropped_walls` sit in walls that were
  removed, so no host wall is left to find them in.
* **Deterministic only** repairs most faults but makes wrong corrections (7 in `no_doors`, for example re-typing
  passages as doors in the single-line drawing; 1 in `dropped_walls`). This is why deterministic-only proposals
  never reach the *strong* band and are never applied automatically.
* **Oracle** answers (a perfect inspector) bring that to 0 wrong corrections out of 243 applied: that gap is what
  a real model has to fill. Window precision dips to 0.989 on clean drawings although every applied correction was
  judged right: the per-correction truth check (an opening within 0.6 m of a reference opening of that type) is
  looser than the repository's opening metric. Door recall with the oracle (0.95) is below the deterministic run
  (0.985) because the oracle rejects some door candidates whose chord is more than 0.6 m from the reference door.
* `manual_corrections_required` (the repository's count of false positives + missed elements, summed over the 13
  drawings) falls from 95-119 to 14-26 per scenario.
* These are **synthetic** drawings with injected faults. They show that the mechanism works and is safe; they do
  not measure accuracy on real, messy drawings, and they say nothing yet about a real local model.

Run it with your model: `python -m layer3 benchmark -o out/bench` (uses `layer3.local.yaml`; add
`--drawings 02 04 --scenarios no_windows` for a short run). Results: `layer3_benchmark.md` / `.json`, plus one
full report per case under `runs/`.

## 9. Tests

`tests/layer3/` (no model needed; mocked answers): coordinate transforms, response parsing / malformed answers,
schema validation, catalog / prompts / config, every adapter against a local stub server (LM Studio / OpenAI and
Ollama protocols, structured-output fallback, retries, unreachable endpoint, model without vision, probe),
rendering and wall-tile coverage, discrepancy detection on injected faults, correction validation, execution,
rollback and trial rollback, full pipeline in suggest / auto / manual modes, failure isolation, unreachable
model → deterministic partial report, cache, approach 2, and the web panel in the real app in headless Chromium
(`test_web_panel.py`: run, live progress, boxes, crops, approve → corrections + re-run, stale-check guard). `test_local_model_integration.py` runs against your
configured model with `LAYER3_INTEGRATION=1`.

## 10. Known limitations

* **Not measured with a real vision model.** The oracle numbers are an upper bound of the plumbing; a real
  local model will be wrong sometimes, and validation can only catch errors that break geometry or topology.
* Chunk answers are judged per chunk: a problem that only shows across a chunk border (a wall continuing into the
  next chunk) is seen as two partial views; the overlap border helps, and findings are merged per element.
* The free-form stages (overview, chunks, rooms, wall strips) can only produce exact corrections when a deterministic
  CAD candidate exists near what the model reports, or when the fix names existing elements; otherwise they
  produce manual-review items.
* Missing-wall detection needs both faces drawn (parallel pair) or a rejected Layer 2 candidate; single-line
  walls that Layer 2 missed are only reported through Layer 2's own hypotheses.
* Windows drawn only as two face lines with no glazing are invisible to the geometric checks (same limit as
  Layer 2); a model can still report them in the wall strips, as a manual-review item.
* Curved walls are rendered and inspected, but openings / reconnections in curved walls are not proposed.
* Room splits / boundary repairs and moving / resizing openings are always manual (no CAD geometry defines them).
* The confidence bands are provisional; the calibration log must be collected on real drawings.
* Local models differ a lot in how well they read line drawings; small models may need `max_image_side_px`
  lowered and fewer images per request.
* The web panel needs the local server (`python -m sympoint_converter web`); one Layer 3 run at a time.
  Runs are kept in a temporary folder (`LAYER3_WEB_DIR`) until the server is restarted.

## 11. Recommended next steps

1. Run `python -m layer3 benchmark` with your LM Studio model (and `--drawings` / `--scenarios` to keep it short),
   compare with the oracle and deterministic tables, and tune prompts (versioned in `layer3/prompts/`).
2. Collect `calibration_log.jsonl` over real drawings with manual review, and fit the confidence bands.
3. Add real drawings with verified reference JSON to the benchmark (the runner picks up any `*.reference.json`).
4. Merge the browser-only room check (key C in the 3D editor) into the Layer 3 panel, so its direct 3D edits go
   through the same validated corrections.
5. More deterministic candidates: single-line wall gaps, sliding-door symbols, window symbols drawn as blocks.
