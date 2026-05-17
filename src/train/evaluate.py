from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record model evaluation metrics.")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--metrics-json", required=True)
    parser.add_argument("--output", default="artifacts/reports/eval_metrics.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    payload["stage"] = args.stage
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
    print(f"Appended {args.stage} metrics to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
