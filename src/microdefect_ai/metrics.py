from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class StageMetrics:
    stage: str
    map50: str = ""
    precision: str = ""
    recall: str = ""
    f1: str = ""
    model_size_kb: str = ""
    macc: str = ""
    flash_kb: str = ""
    ram_kb: str = ""
    latency_ms: str = ""
    fps: str = ""
    notes: str = ""


DEFAULT_STAGES = (
    StageMetrics("teacher_yolov8s", notes="PC accuracy ceiling"),
    StageMetrics("student_baseline", notes="Micro detector without KD"),
    StageMetrics("student_kd", notes="Distilled micro detector"),
    StageMetrics("student_int8_gd32", notes="INT8 model measured on GD32H759"),
)


def write_metrics_csv(path: str | Path, rows: list[StageMetrics] | None = None) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = rows or list(DEFAULT_STAGES)
    fieldnames = [field.name for field in fields(StageMetrics)]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: getattr(row, name) for name in fieldnames})
    return output
