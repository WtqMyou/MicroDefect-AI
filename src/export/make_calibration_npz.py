from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microdefect_ai.config import load_project_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a GD32 Embedded AI NPZ calibration set.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--images", default=None)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_project_config(args.config)
    try:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("Install optional dependencies `numpy` and `pillow` to build NPZ data.") from exc

    image_dir = Path(args.images or Path(cfg["dataset"]["root"]) / cfg["dataset"]["val_images"])
    output = Path(args.output or cfg["export"]["calibration_npz"])
    width = cfg["model"]["input_width"]
    height = cfg["model"]["input_height"]
    limit = cfg["export"]["calibration_samples"]

    samples = []
    for image_path in sorted(image_dir.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        image = Image.open(image_path).convert("RGB").resize((width, height))
        samples.append(np.asarray(image, dtype=np.float32) / 255.0)
        if len(samples) >= limit:
            break

    if not samples:
        raise SystemExit(f"No calibration images found in {image_dir}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, data=np.stack(samples, axis=0))
    print(f"Wrote {len(samples)} calibration samples to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
