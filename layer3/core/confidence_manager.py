"""Combine model confidence, deterministic geometric support and evidence quality into a decision.

Bands (configurable, provisional, NOT calibrated probabilities):

    >= strong    (0.90)  eligible for automatic application (only after validation passes)
    >= probable  (0.70)  requires geometric validation; applied automatically only in manual approval
    >= ambiguous (0.40)  manual review
    <  ambiguous         weak evidence: do not apply

Model confidence alone never authorises a correction: the combined score needs deterministic CAD
support (a correction without exact CAD geometry is capped below ``strong``), and the validator
must pass. Without a model (deterministic-only runs) the score is capped at 0.8, so nothing is
applied automatically. Outcomes are appended to a calibration log so the bands can be fitted
to benchmark data later."""
from __future__ import annotations

import json
import os
import time


class ConfidenceManager:
    def __init__(self, cfg, log_path: str | None = None):
        c = cfg["confidence"]
        self.bands = c["bands"]
        self.w = c["weights"]
        self.min_items = c["min_evidence_items"]
        self.min_support = c["min_geometric_support"]
        self.log_path = log_path

    def evidence_quality(self, n_observed: int, n_cad: int) -> float:
        n = n_observed + n_cad
        return round(min(1.0, n / max(1, self.min_items + 1)), 3)

    def combine(self, model_conf: float | None, support: float | None, n_observed: int = 0, n_cad: int = 0,
                decision: str | None = None) -> dict:
        q = self.evidence_quality(n_observed, n_cad)
        s = float(support or 0.0)
        if model_conf is None:
            score = min(0.8, 0.7 * s + 0.3 * q)
            basis = "deterministic only"
        else:
            m = float(model_conf)
            if decision == "uncertain":
                m = min(m, 0.5)
            w = self.w
            score = (w["model"] * m + w["geometric_support"] * s + w["evidence_quality"] * q) / sum(w.values())
            basis = "model + geometry"
        if s < self.min_support:
            score = min(score, self.bands["strong"] - 0.01)   # no automatic application without CAD support
        return {"model": None if model_conf is None else round(float(model_conf), 3), "geometric_support": round(s, 3),
                "evidence_quality": q, "combined": round(score, 3), "band": self.band(score), "basis": basis}

    def band(self, score: float) -> str:
        b = self.bands
        if score >= b["strong"]:
            return "strong"
        if score >= b["probable"]:
            return "probable"
        if score >= b["ambiguous"]:
            return "ambiguous"
        return "weak"

    @staticmethod
    def action(band: str, geometry_status: str) -> str:
        if geometry_status in ("needs_refinement", "none"):
            return "manual_review"
        return {"strong": "auto_eligible", "probable": "validate_then_review", "ambiguous": "manual_review",
                "weak": "do_not_apply"}[band]

    def record_outcome(self, correction: dict, outcome: str, truth: str | None = None) -> None:
        """Append (score, band, outcome[, ground truth]) for threshold calibration."""
        if not self.log_path:
            return
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        rec = {"time": time.time(), "operation": correction.get("operation"),
               "confidence": correction.get("confidence"), "outcome": outcome, "truth": truth}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
