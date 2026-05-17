from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microdefect_ai.metrics import write_metrics_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the four-stage metrics CSV scaffold.")
    parser.add_argument("--output", default="artifacts/reports/metrics.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = write_metrics_csv(args.output)
    print(f"Wrote metrics scaffold to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
