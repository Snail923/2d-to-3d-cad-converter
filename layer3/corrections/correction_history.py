"""Append-only history of every correction event (JSON lines): proposed, validated, rejected,
applied, rolled back, approved, declined. Each event keeps the original element records, the
change in Layer 2's corrections format, the validation result and the reason."""
from __future__ import annotations

import json
import os
import time


class CorrectionHistory:
    def __init__(self, path: str | None = None):
        self.path = path
        self.events: list[dict] = []
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def record(self, event: str, proposal: dict, **extra) -> dict:
        ev = {"time": round(time.time(), 3), "event": event, "correction_id": proposal.get("correction_id"),
              "operation": proposal.get("operation"), "targets": proposal.get("target_element_ids"),
              "status": proposal.get("status"), "reason": proposal.get("status_reason"),
              "original_elements": proposal.get("original_elements"),
              "layer2_corrections": proposal.get("layer2_corrections"), **extra}
        self.events.append(ev)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, default=str) + "\n")
        return ev

    @staticmethod
    def load(path: str) -> list[dict]:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
