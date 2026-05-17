from __future__ import annotations

from microdefect_ai.metrics import write_metrics_csv


def test_metrics_csv_contains_four_stages(tmp_path) -> None:
    output = write_metrics_csv(tmp_path / "metrics.csv")
    text = output.read_text(encoding="utf-8")
    assert "teacher_yolov8s" in text
    assert "student_baseline" in text
    assert "student_kd" in text
    assert "student_int8_gd32" in text
