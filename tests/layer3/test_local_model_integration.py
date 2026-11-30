"""OPTIONAL: Layer 3 against the locally configured model (LM Studio / Ollama).

Skipped unless LAYER3_INTEGRATION=1. Uses the same configuration as the CLI (layer3.local.yaml, LAYER3_*
environment variables), for example:

    LAYER3_INTEGRATION=1 LAYER3_PROVIDER=lmstudio LAYER3_BASE_URL=http://localhost:1234 \\
        python -m pytest tests/layer3/test_local_model_integration.py -s
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("LAYER3_INTEGRATION") != "1",
                                reason="set LAYER3_INTEGRATION=1 to test against the configured local model")


def test_configured_model_sees_images_and_answers_json():
    from layer3.config import Layer3Config
    from layer3.vision import create_client
    cfg = Layer3Config({"model": {"probe_vision": True}})
    caps = create_client(cfg).check_capabilities()
    print(caps.to_dict())
    assert caps.reachable, caps.errors
    assert caps.usable, f"model not usable for Layer 3: {caps.errors or caps.notes}"
    assert caps.vision_probe_passed


def test_end_to_end_on_a_benchmark_drawing(tmp_path):
    from architectural_converter.benchmark.generate import DEFAULT_DIR
    from layer3.config import Layer3Config
    from layer3.core.verification_pipeline import VerificationPipeline, run_layer2
    path = os.path.join(DEFAULT_DIR, "02_multi_room_residential.dxf")
    pipe, st = run_layer2(path, config_overrides={"runtime": {"disabled_detectors": ["window_detector"]}})
    cfg = Layer3Config({"limits": {"max_rooms": 2, "max_wall_tiles": 2, "max_window_candidates": 4,
                                   "max_door_candidates": 2}})
    rep = VerificationPipeline(cfg).run(pipe, st, str(tmp_path))
    print(rep["summary"], rep["inspection_summary"])
    assert rep["vision_used"]
    done = sum(v["completed"] for v in rep["inspection_summary"].values())
    assert done > 0, rep["inspections"][:3]
