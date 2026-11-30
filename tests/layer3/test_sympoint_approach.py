"""Layer 3 on an approach 2 (SymPointV2) result. The labels come from an oracle reading the benchmark's
layer names, with every WINDOW label removed (the real model often leaves window lines unlabelled)."""
import os

import pytest

from architectural_converter.benchmark.dxf_writer import LAYER_SCHEMES
from architectural_converter.benchmark.generate import DEFAULT_DIR
from layer3.config import Layer3Config
from layer3.core.verification_pipeline import VerificationPipeline, run_layer2
from layer3.vision import MockVisionClient

sp = pytest.importorskip("sympoint_converter")
from sympoint_converter import CLASSES, load_config  # noqa: E402
from sympoint_converter.sympoint_io import export_tiles, load_drawing  # noqa: E402

ROLE = {"wall": "wall", "door": "single door", "column": "wall", "furniture": "bed", "hatch": "wall"}   # no "window"
ORACLE = {}
for _sch in LAYER_SCHEMES.values():
    for _role, _ly in _sch.items():
        if _role in ROLE and _ly != "0":
            ORACLE.setdefault(_ly, ROLE[_role])


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("SYMPOINT_STATE_DIR", str(tmp_path / "state"))


def answer_without_windows(req):
    tiles = []
    for t in req["tiles"]:
        sem = []
        for lid in t["sympoint"]["layerIds"]:
            c = ORACLE.get(t["layer_names"][lid - 1])
            sem.append([CLASSES.index(c), 0.95, 1.0] if c else [CLASSES.index("wall"), 0.1, 0.05])
        tiles.append({"id": t["id"], "semantic": sem, "instances": []})
    return {"model": "oracle-without-windows", "tiles": tiles}


def confirm_windows(req):
    if req["task"] == "chunk":
        import re
        return {"checks": [{"q": q, "answer": "confirm", "is": "window", "confidence": 0.96, "seen": "glazing"}
                           for q in re.findall(r"^(Q\d+):", req["prompt"], re.M)], "findings": []}
    if req["task"] in ("window", "door", "candidate"):
        return {"analysis": "a", "decision": "confirm", "element_type": "window", "observed_evidence": ["glazing", "jambs"],
                "confidence": 0.96, "requires_manual_review": False, "explanation": "e"}
    return {"status": "completed", "analysis": "a", "findings": [], "regions": []}


def test_layer3_restores_windows_missed_by_the_learned_labels(tmp_path):
    path = os.path.join(DEFAULT_DIR, "02_multi_room_residential.dxf")
    resp = answer_without_windows(export_tiles(load_drawing(path), load_config()))
    # approach 2's reasoning would recover the windows from the layer names: switch it off to keep the fault
    pipe, st = run_layer2(path, "sympoint", config_overrides={"_sympoint": {"use_reasoning": False}},
                          sympoint_response=resp)
    assert getattr(st, "sp_labels", None) is not None
    n0 = sum(1 for o in st.model["openings"] if o["type"] == "window" and o["status"] != "REJECTED")
    cfg = Layer3Config({"mode": "auto", "model": {"provider": "mock"}, "stages": {"overview": False, "rooms": False,
                                                                                  "walls": False}}, use_env=False)
    rep = VerificationPipeline(cfg, client=MockVisionClient(responder=confirm_windows)).run(pipe, st, str(tmp_path))
    assert rep["method"] == "sympoint" and not rep["errors"]
    n1 = sum(1 for o in rep["_state"].model["openings"] if o["type"] == "window" and o["status"] != "REJECTED")
    assert n1 >= n0 + 8, (n0, n1, rep["summary"])
