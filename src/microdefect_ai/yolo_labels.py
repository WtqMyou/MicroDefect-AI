from __future__ import annotations

from pathlib import Path


def validate_yolo_label_file(path: str | Path, num_classes: int) -> list[str]:
    label_path = Path(path)
    errors: list[str] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path}:{line_number}: expected 5 columns")
            continue
        try:
            class_id = int(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"{label_path}:{line_number}: non-numeric value")
            continue
        if class_id < 0 or class_id >= num_classes:
            errors.append(f"{label_path}:{line_number}: class id out of range")
        if any(value < 0.0 or value > 1.0 for value in coords):
            errors.append(f"{label_path}:{line_number}: coordinates must be normalized")
        if coords[2] <= 0.0 or coords[3] <= 0.0:
            errors.append(f"{label_path}:{line_number}: width and height must be positive")
    return errors


def validate_label_tree(root: str | Path, num_classes: int) -> list[str]:
    label_root = Path(root)
    errors: list[str] = []
    for label_file in sorted(label_root.rglob("*.txt")):
        errors.extend(validate_yolo_label_file(label_file, num_classes))
    return errors
