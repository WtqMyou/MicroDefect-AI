from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microdefect_ai.config import load_project_config
from microdefect_ai.yolo_labels import validate_label_tree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate YOLO label files.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--labels", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_project_config(args.config)
    label_root = Path(args.labels or Path(cfg["dataset"]["root"]) / "labels")
    errors = validate_label_tree(label_root, len(cfg["dataset"]["classes"]))
    for error in errors:
        print(error)
    if errors:
        print(f"Found {len(errors)} label errors.")
        return 1
    print(f"Label tree is valid: {label_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
