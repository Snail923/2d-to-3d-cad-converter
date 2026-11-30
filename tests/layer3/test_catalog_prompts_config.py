"""Symbol catalog, prompts, configuration, confidence bands, operation compilation."""
import json
import os

import pytest

from layer3 import prompts
from layer3.config import Layer3Config
from layer3.core.confidence_manager import ConfidenceManager
from layer3.corrections.correction_schemas import OPERATIONS, compile_fragment, merge_fragments
from layer3.schemas import load
from layer3.symbols.symbol_catalog import SymbolCatalog


def test_catalog_loads_and_uses_the_shared_guideline():
    c = SymbolCatalog()
    assert not c.errors
    assert {"single_swing_door", "window_in_wall", "stairs", "furniture"} <= set(c.symbols)
    d = c.symbols["single_swing_door"]
    assert d["description_source"] == "web/validation_guideline.md" and "ARC" in d["description_full"]
    assert "single_swing_door" in c.prompt_text("door")
    assert c.reference_image("window_in_wall").size == (384, 384)
    assert c.deterministic("single_swing_door")["arc_radius_m"] == [0.55, 1.4]


def test_catalog_is_extendable_without_code(tmp_path):
    (tmp_path / "mine.json").write_text(json.dumps({"symbols": [
        {"symbol_id": "pivot_door", "category": "door", "description": "Pivot door: leaf rotating about its centre."},
        {"category": "door"}]}))
    c = SymbolCatalog([str(tmp_path)])
    assert "pivot_door" in c.symbols and "pivot_door" in c.prompt_text("door")
    assert any("symbol without" in e for e in c.errors)


def test_prompts_are_versioned_and_render():
    v = prompts.versions()
    assert {"system", "overview", "room_inspection", "wall_inspection", "door_inspection", "window_inspection",
            "correction_proposal", "discrepancy_check"} <= set(v)
    assert all(x != "0" for x in v.values())
    t = prompts.load("door_inspection").render(question="Q?", catalog="C", metadata="{}")
    assert t.startswith("TASK: door") and "Q?" in t and "{question}" not in t
    assert "{missing}" in prompts.Prompt("x", "a {missing}", "1").render()


def test_config_layers_and_secret_redaction(tmp_path, monkeypatch):
    p = tmp_path / "local.json"
    p.write_text(json.dumps({"model": {"base_url": "http://gpu-box:1234"}}))
    monkeypatch.setenv("LAYER3_MODEL", "qwen2.5-vl-7b")
    monkeypatch.setenv("LAYER3_API_KEY", "secret")
    c = Layer3Config({"mode": "manual"}, local_path=str(p))
    assert c["model"]["base_url"] == "http://gpu-box:1234" and c["model"]["model"] == "qwen2.5-vl-7b"
    assert c["mode"] == "manual" and c.redacted()["model"]["api_key"] == "***"
    assert Layer3Config(use_env=False)["mode"] == "suggest"            # suggestion-only by default
    with pytest.raises(ValueError):
        Layer3Config({"mode": "yolo"}, use_env=False)


def test_confidence_bands_need_cad_support():
    cm = ConfidenceManager(Layer3Config(use_env=False))
    strong = cm.combine(0.98, 1.0, 3, 2)
    assert strong["band"] == "strong"
    no_cad = cm.combine(0.99, 0.0, 5, 5)                                  # model alone never reaches "strong"
    assert no_cad["band"] != "strong"
    det_only = cm.combine(None, 1.0, 0, 5)                                # deterministic only: capped at 0.8
    assert det_only["combined"] <= 0.8 and det_only["band"] != "strong"
    assert cm.combine(0.95, 1.0, 3, 3, decision="uncertain")["band"] != "strong"
    assert cm.action("strong", "needs_refinement") == "manual_review"
    assert cm.band(0.3) == "weak" and cm.action("weak", "exact_cad") == "do_not_apply"


def test_every_operation_compiles_into_layer2_corrections():
    seg = {"start": [0, 0], "end": [1, 0]}
    poly = {"polygon": [[0, 0], [3, 0], [3, 3], [0, 3]], "name": "kitchen"}
    cases = {"ADD_WALL": ({**seg, "thickness": 0.2}, []), "REMOVE_FALSE_WALL": ({}, ["wall_1"]),
             "MOVE_WALL": (seg, ["wall_1"]), "MERGE_WALL_SEGMENTS": (seg, ["wall_1", "wall_2"]),
             "SPLIT_WALL": (seg, ["wall_1"]), "RECONNECT_WALL": (seg, ["wall_1"]),
             "ADD_DOOR": ({**seg, "host_wall": "wall_1"}, ["wall_1"]), "ADD_WINDOW": (seg, ["wall_1"]),
             "REMOVE_FALSE_OPENING": ({}, ["door_1"]), "MOVE_DOOR": (seg, ["door_1"]), "MOVE_WINDOW": (seg, ["window_1"]),
             "RESIZE_OPENING": (seg, ["door_1"]), "RECLASSIFY_OPENING": ({"type": "door"}, ["window_1"]),
             "SPLIT_ROOM": (poly, ["room_1"]), "MERGE_ROOM": (poly, ["room_1", "room_2"]),
             "REPAIR_ROOM_BOUNDARY": (poly, []), "RECLASSIFY_ROOM": (poly, ["room_1"])}
    assert set(cases) == set(OPERATIONS)
    corr_keys = {"status_overrides", "added_walls", "room_overrides", "opening_type_overrides", "wall_edits",
                 "wall_cuts", "added_openings", "opening_edits"}
    for op, (prm, tg) in cases.items():
        fr = compile_fragment(op, prm, tg)
        assert fr and set(fr) <= corr_keys, op
    assert compile_fragment("ADD_WALL", {"restore_element": "wall_9"}, []) == {"status_overrides": {"wall_9": "ACCEPTED"}}
    with pytest.raises(ValueError):
        compile_fragment("MOVE_WALL", {}, ["wall_1"])
    m = merge_fragments({"status_overrides": {"a": "REJECTED"}, "added_walls": [1]},
                        [{"status_overrides": {"b": "ACCEPTED"}}, {"added_walls": [2]}])
    assert m == {"status_overrides": {"a": "REJECTED", "b": "ACCEPTED"}, "added_walls": [1, 2]}


def test_correction_schema_lists_the_same_operations():
    ops = set(load("correction")["properties"]["operation"]["enum"])
    assert ops == set(OPERATIONS)
