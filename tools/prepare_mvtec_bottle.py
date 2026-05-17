from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microdefect_ai.mvtec import generate_robustness_splits, prepare_yolo_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MVTec AD bottle into YOLO detection format.")
    parser.add_argument("--source", default="datasets/mvtec_ad_raw/bottle")
    parser.add_argument("--dest", default="datasets/microdefect_yolo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-robustness", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    counts = prepare_yolo_dataset(args.source, args.dest, seed=args.seed)
    print(f"Prepared YOLO dataset at {args.dest}: {counts}")
    if not args.skip_robustness:
        robustness_counts = generate_robustness_splits(args.dest)
        print(f"Prepared robustness splits: {robustness_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
