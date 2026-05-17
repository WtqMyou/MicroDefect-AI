from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microdefect_ai.gd32_ops import forbidden_ops, unsupported_ops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check model ops against GD32 Embedded AI support.")
    parser.add_argument("--onnx", default=None, help="Path to ONNX model.")
    parser.add_argument("--ops", nargs="*", default=None, help="Manual op list for smoke checks.")
    return parser.parse_args()


def extract_onnx_ops(path: str | Path) -> set[str]:
    try:
        import onnx  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit("Install optional dependency `onnx` to inspect ONNX graphs.") from exc
    model = onnx.load(str(path))
    return {node.op_type for node in model.graph.node}


def main() -> int:
    args = parse_args()
    if args.ops:
        ops = set(args.ops)
    elif args.onnx:
        ops = extract_onnx_ops(args.onnx)
    else:
        raise SystemExit("Provide --onnx or --ops.")

    blocked = forbidden_ops(ops)
    missing = unsupported_ops(ops)
    print("Ops:", ", ".join(sorted(ops)))
    if blocked:
        print("Forbidden edge ops:", ", ".join(sorted(blocked)))
    if missing:
        print("Unsupported ops:", ", ".join(sorted(missing)))
    return 1 if blocked or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
