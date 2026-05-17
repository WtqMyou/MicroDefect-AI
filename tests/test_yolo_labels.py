from __future__ import annotations

from microdefect_ai.yolo_labels import validate_yolo_label_file


def test_valid_yolo_label_file(tmp_path) -> None:
    label = tmp_path / "ok.txt"
    label.write_text("0 0.5 0.5 0.2 0.1\n", encoding="utf-8")
    assert validate_yolo_label_file(label, num_classes=4) == []


def test_invalid_yolo_label_file_reports_errors(tmp_path) -> None:
    label = tmp_path / "bad.txt"
    label.write_text("9 1.2 0.5 0.0 0.1\n", encoding="utf-8")
    errors = validate_yolo_label_file(label, num_classes=4)
    assert any("class id out of range" in error for error in errors)
    assert any("coordinates must be normalized" in error for error in errors)
    assert any("width and height must be positive" in error for error in errors)
