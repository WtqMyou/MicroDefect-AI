from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REQUIRED_TOP_LEVEL_KEYS = {"name", "version", "task", "input", "outputs", "classes", "postprocess"}


def load_contract(path: str | Path = "model_contract.json") -> dict[str, Any]:
    contract_path = Path(path)
    data = json.loads(contract_path.read_text(encoding="utf-8"))
    validate_contract(data)
    return data


def validate_contract(contract: dict[str, Any]) -> None:
    missing = REQUIRED_TOP_LEVEL_KEYS - set(contract)
    if missing:
        raise ValueError(f"Model contract missing keys: {sorted(missing)}")

    input_info = contract["input"]
    if input_info["shape"] != [1, 160, 160, 3]:
        raise ValueError("Expected input shape [1, 160, 160, 3]")
    if input_info["layout"] != "NHWC":
        raise ValueError("MCU contract requires NHWC layout")
    if contract["postprocess"].get("include_nms_in_graph") is not False:
        raise ValueError("NMS must stay outside the model graph")

    classes = contract["classes"]
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Classes must be non-empty and unique")
