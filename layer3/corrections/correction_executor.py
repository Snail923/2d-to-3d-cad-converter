"""Apply / roll back corrections through Layer 2's own re-run.

State = the user's base corrections + the fragments of the Layer 3 corrections applied so far,
in order. ``apply`` validates statically, re-runs the pipeline with the fragment added, checks the
result, and rolls back (re-run without it) if any trial check fails. ``rollback`` removes one
applied correction later. The DXF and the detection cache are never modified."""
from __future__ import annotations

import copy
import logging
import time

from ..core.layer2_adapter import PlanView
from .correction_schemas import merge_fragments

log = logging.getLogger("layer3.corrections")


class CorrectionExecutor:
    def __init__(self, pipeline, state, validator, history, trial_rerun: bool = True):
        self.pipe = pipeline
        self.st = state
        self.base = copy.deepcopy(state.corrections)
        self.validator = validator
        self.history = history
        self.trial_rerun = trial_rerun
        self.applied: list[tuple[str, dict]] = []
        self.view = PlanView(state, pipeline)
        self.seconds = 0.0

    def corrections(self, extra: dict | None = None) -> dict:
        frs = [fr for _, fr in self.applied] + ([extra] if extra else [])
        return merge_fragments(self.base, frs)

    def layer3_only(self) -> dict:
        """Only the Layer 3 changes, in Layer 2's corrections format (to keep or to hand to the web app)."""
        return merge_fragments({}, [fr for _, fr in self.applied])

    def _rerun(self, corr: dict) -> None:
        t0 = time.perf_counter()
        self.st = self.pipe.rerun(self.st, corr)
        self.view = PlanView(self.st, self.pipe)
        self.seconds += time.perf_counter() - t0

    def apply(self, p: dict) -> bool:
        res = self.validator.static(p, self.view)
        p["validation"] = {"static": res}
        if not res["passed"]:
            p["status"] = "rejected"
            p["status_reason"] = "validation: " + "; ".join(f"{c['name']} ({c['detail']})" for c in res["checks"]
                                                           if not c["passed"])
            self.history.record("rejected", p, validation=p["validation"])
            return False
        frag = p["layer2_corrections"]
        if not self.trial_rerun:
            self.applied.append((p["correction_id"], frag))
            p["status"] = "applied"
            self.history.record("applied", p, validation=p["validation"], trial=False)
            return True
        before = self.validator.snapshot(self.st, self.view)
        prev = self.corrections()
        try:
            self._rerun(self.corrections(frag))
        except Exception as e:  # noqa: BLE001
            self._rerun(prev)
            p["status"], p["status_reason"] = "rejected", f"Layer 2 re-run failed: {type(e).__name__}: {e}"
            self.history.record("rejected", p)
            return False
        tr = self.validator.trial(p, before, self.st, self.view)
        p["validation"]["trial"] = tr
        if not tr["passed"]:
            self._rerun(prev)
            p["status"] = "rolled_back"
            p["status_reason"] = "trial: " + "; ".join(f"{c['name']} ({c['detail']})" for c in tr["checks"] if not c["passed"])
            self.history.record("rolled_back", p, validation=p["validation"])
            return False
        self.applied.append((p["correction_id"], frag))
        p["status"] = "applied"
        self.history.record("applied", p, validation=p["validation"])
        return True

    def rollback(self, correction_id: str, proposal: dict | None = None) -> bool:
        keep = [(cid, fr) for cid, fr in self.applied if cid != correction_id]
        if len(keep) == len(self.applied):
            return False
        self.applied = keep
        self._rerun(self.corrections())
        if proposal is not None:
            proposal["status"] = "rolled_back"
            proposal["status_reason"] = "rolled back on request"
            self.history.record("rolled_back", proposal)
        return True
