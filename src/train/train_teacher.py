from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microdefect_ai.config import load_project_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the YOLOv8s teacher model.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--data", default=None, help="YOLO dataset yaml passed to Ultralytics.")
    parser.add_argument("--output", default="artifacts/models/teacher_yolov8s.pt")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def update_teacher_metrics(metrics_csv: Path, results_csv: Path, weights_path: Path) -> None:
    if not results_csv.exists():
        return

    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return

    last = rows[-1]
    updated_rows = []
    with metrics_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        for row in reader:
            if row["stage"] == "teacher_yolov8s":
                row["map50"] = last.get("metrics/mAP50(B)", "")
                row["precision"] = last.get("metrics/precision(B)", "")
                row["recall"] = last.get("metrics/recall(B)", "")
                precision = float(row["precision"] or 0.0)
                recall = float(row["recall"] or 0.0)
                row["f1"] = f"{(2 * precision * recall / (precision + recall)):.6f}" if (precision + recall) else ""
                if weights_path.exists():
                    row["model_size_kb"] = f"{weights_path.stat().st_size / 1024:.2f}"
                row["notes"] = f"weights={weights_path.as_posix()}"
            updated_rows.append(row)

    if fieldnames is None:
        return
    with metrics_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)


def normalize_teacher_run_dir(save_dir: Path) -> Path:
    expected = Path("runs/train/teacher_yolov8s")
    expected.parent.mkdir(parents=True, exist_ok=True)
    resolved_save_dir = save_dir.resolve()
    resolved_expected = expected.resolve()
    if resolved_save_dir == resolved_expected:
        return expected
    if expected.exists():
        shutil.rmtree(expected)
    shutil.copytree(save_dir, expected)
    return expected


def main() -> int:
    args = parse_args()
    cfg = load_project_config(args.config)
    try:
        from ultralytics import YOLO, settings  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("Install optional dependency `ultralytics` to train the teacher.") from exc

    data = args.data or str(Path(cfg["dataset"]["root"]) / "dataset.yaml")
    settings.update({"runs_dir": "."})
    model = YOLO(f"{cfg['model']['teacher']}.pt")
    result = model.train(
        data=data,
        imgsz=args.imgsz or cfg["training"]["image_size"],
        epochs=cfg["training"]["epochs"],
        batch=args.batch or cfg["training"]["batch_size"],
        workers=args.workers if args.workers is not None else 8,
        device=args.device,
        project="runs/train",
        name="teacher_yolov8s",
        seed=cfg["training"]["seed"],
        exist_ok=True,
    )
    normalized_run_dir = normalize_teacher_run_dir(Path(result.save_dir))
    best = Path(result.save_dir) / "weights" / "best.pt"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_bytes(best.read_bytes())
    update_teacher_metrics(
        Path("artifacts/reports/metrics.csv"),
        normalized_run_dir / "results.csv",
        Path(args.output),
    )
    print(f"Teacher weights saved to {args.output}")
    print(f"Teacher run directory: {normalized_run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
