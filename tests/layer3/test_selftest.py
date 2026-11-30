"""The self-test provider (scripted answers, no model): a person can check, on their own drawing, that answers
become corrections, pass the checks and are injected into Layer 2's corrections when approved."""
import json
import os

from architectural_converter.benchmark.generate import DEFAULT_DIR
from layer3.config import Layer3Config
from layer3.core.verification_pipeline import VerificationPipeline, approve, run_layer2
from layer3.vision import SelfTestClient, create_client

D02 = os.path.join(DEFAULT_DIR, "02_multi_room_residential.dxf")
NO_WINDOWS = {"runtime": {"disabled_detectors": ["window_detector"]}}


def test_selftest_is_a_provider_and_passes_the_model_test():
    c = create_client(Layer3Config({"model": {"provider": "selftest", "probe_vision": True}}, use_env=False))
    assert isinstance(c, SelfTestClient)
    caps = c.check_capabilities()
    assert caps.usable and caps.probe["passed"]


def test_selftest_answers_become_injected_corrections(tmp_path):
    pipe, st = run_layer2(D02, config_overrides=NO_WINDOWS)
    cfg = Layer3Config({"model": {"provider": "selftest"}, "mode": "manual", "stages": {"overview": False}}, use_env=False)
    rep = VerificationPipeline(cfg).run(pipe, st, str(tmp_path), layer2_config=NO_WINDOWS)
    assert rep["vision_used"] and not [c for c in rep["chunks"] if c.get("error")]
    windows = [p for p in rep["corrections"] if p["operation"] == "ADD_WINDOW" and p["status"] == "validated"]
    assert len(windows) >= 5
    res = approve(rep["outputs"]["report_json"], [p["correction_id"] for p in windows], cfg)
    assert all(r["status"] == "applied" for r in res["results"])
    corr = json.load(open(res["corrections_file"]))
    assert len(corr["added_openings"]) == len(windows)                 # injected into Layer 2's corrections
    hosted = [o for o in res["state"].model["openings"] if o["id"].startswith("manual_window") and o["host_wall"]]
    assert len(hosted) == len(windows)                                 # and Layer 2 built them into the walls
