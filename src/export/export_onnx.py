from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microdefect_ai.config import load_project_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export distilled student weights to ONNX.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--weights", default="artifacts/models/student_kd.pt")
    parser.add_argument("--output", default="artifacts/models/student_kd.onnx")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_project_config(args.config)
    try:
        from ultralytics import YOLO  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("Install optional dependency `ultralytics` to export YOLO weights.") from exc

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    model.export(
        format="onnx",
        imgsz=(cfg["model"]["input_height"], cfg["model"]["input_width"]),
        opset=cfg["export"]["onnx_opset"],
        nms=False,
        simplify=True,
    )
    print("Export complete. Move/rename the generated ONNX to:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
