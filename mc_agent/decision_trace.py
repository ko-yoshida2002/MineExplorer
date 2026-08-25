"""Persistent analysis-only trace for structured decisions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DecisionTraceWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: list[dict[str, Any]] = []

    def append(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(temporary_path, "w", encoding="utf-8") as trace_file:
            json.dump(self.records, trace_file, ensure_ascii=False, indent=2)
        temporary_path.replace(self.path)
