# MicroDefect-AI

MicroDefect-AI is a scaffold for the CIMC industrial edge AI challenge. The
target is 2D industrial visual defect detection on the CIMC-GD32H759IMK6
platform, with a PC-side YOLO teacher and a GD32H759-friendly lightweight
student model. The current baseline uses the `MVTec AD / bottle` category and
converts anomaly masks into a single-class YOLO detection dataset.

The first version is intentionally a runnable project skeleton: it defines the
data contract, training/export/reporting flow, GD32 Embedded AI handoff, and
firmware integration points without committing large datasets, weights, or
generated Keil projects.

## Workflow

1. Prepare `MVTec AD / bottle` under `datasets/mvtec_ad_raw/` and convert it to
   YOLO detection format.
2. Train a YOLOv8s teacher model on PC.
3. Train a YOLO-FastestV2-style student baseline.
4. Distill teacher knowledge into the student with class, box, and feature KD.
5. Export the student to ONNX without NMS.
6. Validate the ONNX graph against the GD32 Embedded AI operator subset.
7. Create an NPZ calibration set and quantize to INT8 in GD32 Embedded AI.
8. Generate the H759I Keil project, run Benchmark, and collect Flash/RAM/FPS.
9. Integrate the generated invoke files with `firmware/gd32h759`.

## Repository Layout

- `configs/project.yaml` - scenario, classes, model, export, and edge settings.
- `model_contract.json` - stable PC/MCU tensor and postprocess contract.
- `src/train` - teacher, student, distillation, and evaluation entrypoints.
- `src/export` - ONNX export, calibration NPZ, operator checks, reporting.
- `src/edge` - PC mirror of MCU postprocess logic.
- `src/microdefect_ai` - shared config, contract, metrics, and label utilities.
- `firmware/gd32h759` - C interface stubs for H759 firmware integration.
- `docs` - architecture, GD32 Embedded AI flow, and competition traceability.
- `tests` - smoke tests for config, labels, metrics, contract, and NMS.

## Quick Start

```powershell
pytest
python tools\prepare_mvtec_bottle.py --source datasets\mvtec_ad_raw\bottle --dest datasets\microdefect_yolo
python src\export\generate_metrics_report.py --output artifacts\reports\metrics.csv
python src\export\check_gd32_ops.py --ops Conv DepthConv Relu Resize Softmax
```

Training and export scripts are safe entrypoints with clear errors when optional
ML dependencies such as `ultralytics`, `torch`, `onnx`, `numpy`, or `Pillow` are
not installed.

On Windows, replace `python` with your active interpreter path if the launcher is
not registered.

## GD32 Notes

Do not commit the GD32 Embedded AI toolchain or generated Keil output. Copy
`.env.example` to `.env`, point `GD32_EMBEDDED_AI_HOME` to an ASCII-only path,
and use the tool to generate a H759I project from the final ONNX/TFLite model.

The firmware contract is:

```c
microdefect_status_t microdefect_infer(
    const microdefect_frame_t *frame,
    microdefect_result_t *result,
    microdefect_metrics_t *metrics);
```

The model graph must not include NMS. MCU-side code performs thresholding and
NMS after inference so unsupported operators stay out of the GD32 graph.
