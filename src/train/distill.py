from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microdefect_ai.config import load_project_config
from microdefect_ai.distillation import DistillationTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill YOLO teacher into the micro student.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--teacher", default="artifacts/models/teacher_yolov8s.pt")
    parser.add_argument("--student", default="artifacts/models/student_baseline.pt")
    parser.add_argument("--output", default="artifacts/models/student_kd.pt")
    parser.add_argument("--name", default="student_kd")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--metric-stage", default="student_kd")
    parser.add_argument("--preset", choices=("default", "industrial"), default="industrial")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--pseudo-conf", type=float, default=0.25)
    parser.add_argument("--pseudo-iou", type=float, default=0.45)
    parser.add_argument("--pseudo-max-det", type=int, default=20)
    return parser.parse_args()


def update_stage_metrics(metrics_csv: Path, stage: str, metrics: dict[str, float], weights_path: Path) -> None:
    updated_rows = []
    with metrics_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        for row in reader:
            if row["stage"] == stage:
                row["map50"] = f"{metrics.get('metrics/mAP50(B)', 0.0):.5f}"
                row["precision"] = f"{metrics.get('metrics/precision(B)', 0.0):.5f}"
                row["recall"] = f"{metrics.get('metrics/recall(B)', 0.0):.5f}"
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


def normalize_run_dir(save_dir: Path, run_name: str) -> Path:
    expected = Path("runs/train") / run_name
    expected.parent.mkdir(parents=True, exist_ok=True)
    resolved_save_dir = save_dir.resolve()
    resolved_expected = expected.resolve()
    if resolved_save_dir == resolved_expected:
        return expected
    if expected.exists():
        shutil.rmtree(expected)
    shutil.copytree(save_dir, expected)
    return expected


def build_train_kwargs(args: argparse.Namespace) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if args.preset == "industrial":
        kwargs.update(
            {
                "single_cls": True,
                "mosaic": 0.0,
                "mixup": 0.0,
                "copy_paste": 0.0,
                "erasing": 0.0,
                "close_mosaic": 0,
                "fliplr": 0.0,
                "translate": 0.02,
                "scale": 0.10,
                "hsv_h": 0.0,
                "hsv_s": 0.15,
                "hsv_v": 0.10,
            }
        )
    return kwargs


def main() -> int:
    args = parse_args()
    cfg = load_project_config(args.config)

    try:
        from ultralytics import YOLO, settings  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("Install optional dependency `ultralytics` to run distillation.") from exc

    settings.update({"runs_dir": "."})
    data = args.data or str(Path(cfg["dataset"]["root"]) / "dataset.yaml")
    kd_cfg = cfg["training"]["distillation"]
    train_kwargs = build_train_kwargs(args)
    trainer = DistillationTrainer(
        teacher_weights=args.teacher,
        kd_params={
            "alpha_cls": float(kd_cfg["alpha_cls"]),
            "beta_box": float(kd_cfg["beta_box"]),
            "gamma_feat": float(kd_cfg["gamma_feat"]),
            "temperature": float(kd_cfg["temperature"]),
        },
        pseudo_conf=args.pseudo_conf,
        pseudo_iou=args.pseudo_iou,
        pseudo_max_det=args.pseudo_max_det,
        overrides={
            "model": args.student,
            "data": data,
            "imgsz": args.imgsz or cfg["training"]["image_size"],
            "epochs": args.epochs or cfg["training"]["epochs"],
            "batch": args.batch or cfg["training"]["batch_size"],
            "workers": args.workers if args.workers is not None else 8,
            "device": args.device,
            "project": args.project,
            "name": args.name,
            "cache": args.cache,
            "exist_ok": True,
            "seed": cfg["training"]["seed"],
            **train_kwargs,
        },
    )
    trainer.train()

    normalized_run_dir = normalize_run_dir(trainer.save_dir, args.name)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_bytes(trainer.best.read_bytes())

    best_model = YOLO(str(args.output))
    best_metrics = best_model.val(
        data=data,
        imgsz=args.imgsz or cfg["training"]["image_size"],
        batch=args.batch or cfg["training"]["batch_size"],
        workers=args.workers if args.workers is not None else 8,
        device=args.device,
        plots=False,
        save_json=False,
    )
    update_stage_metrics(
        Path("artifacts/reports/metrics.csv"),
        args.metric_stage,
        best_metrics.results_dict,
        Path(args.output),
    )
    print(f"Distilled student weights saved to {args.output}")
    print(f"Distillation run directory: {normalized_run_dir}")
    print(f"Distilled student metrics: {best_metrics.results_dict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
