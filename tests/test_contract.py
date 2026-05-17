from __future__ import annotations

from microdefect_ai.config import load_project_config
from microdefect_ai.contract import load_contract


def test_project_config_loads() -> None:
    cfg = load_project_config()
    assert cfg["project"]["board"] == "CIMC-GD32H759IMK6"
    assert cfg["model"]["input_width"] == 160
    assert cfg["model"]["include_nms_in_graph"] is False
    assert cfg["dataset"]["source"] == "mvtec_ad_bottle"
    assert cfg["dataset"]["classes"] == ["defect"]


def test_model_contract_loads_and_matches_edge_input() -> None:
    contract = load_contract()
    assert contract["input"]["shape"] == [1, 160, 160, 3]
    assert contract["input"]["layout"] == "NHWC"
    assert contract["postprocess"]["include_nms_in_graph"] is False
    assert contract["classes"] == ["defect"]
