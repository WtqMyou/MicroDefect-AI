from __future__ import annotations

from pathlib import Path
from typing import Any


def load_project_config(path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Load the project YAML with a small fallback parser.

    PyYAML is used when available. The fallback supports the simple mapping/list
    shape used by `configs/project.yaml`, which keeps smoke tests runnable on a
    fresh workstation.
    """

    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"{config_path} did not parse to a mapping")
        return data
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"true", "false"}:
        return value == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        lines.append((indent, raw_line.strip()))

    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    for index, (indent, line) in enumerate(lines):
        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if line.startswith("- "):
            item = _parse_scalar(line[2:])
            if not isinstance(parent, list):
                raise ValueError("List item found outside a list")
            parent.append(item)
            continue

        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"Unsupported YAML line: {raw_line}")
        key = key.strip()
        value = value.strip()

        if value:
            parent[key] = _parse_scalar(value)
            continue

        next_line = lines[index + 1] if index + 1 < len(lines) else None
        child: dict[str, Any] | list[Any]
        if next_line and next_line[0] > indent and next_line[1].startswith("- "):
            child = []
        else:
            child = {}
        parent[key] = child
        stack.append((indent, child))

    return root


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]
