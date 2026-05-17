# Architecture

MicroDefect-AI uses a two-stage system:

1. PC training and compression pipeline.
2. GD32H759 real-time inference pipeline.

## PC Pipeline

The teacher model is YOLOv8s. It establishes the accuracy ceiling and produces
soft targets for a much smaller student detector. The student keeps only
operators supported by GD32 Embedded AI: convolution, depthwise convolution,
pooling, reshape, resize, add, concatenation, activation, and simple arithmetic.

The distillation loss is:

```text
total = gt_loss + alpha_cls * cls_kd + beta_box * box_kd + gamma_feat * feat_kd
```

After training, the student exports to ONNX without NMS. GD32 Embedded AI then
converts and quantizes the model to INT8.

## Edge Pipeline

```text
camera -> DMA frame buffer -> resize/normalize -> int8 tensor
       -> GD32 Embedded AI invoke -> C postprocess -> closed-loop output
```

Closed-loop outputs are OLED status, LED/alarm GPIO, and UART JSON logs. The
same postprocess behavior is mirrored in `src/edge/postprocess.py` for PC tests.

## Resource Strategy

- Use H759 Cortex-M7 at 600 MHz.
- Keep weights in Flash by default; move selected arrays to RAM only after
  Benchmark proves a speed gain fits memory.
- Use SDRAM for frame buffers and intermediate image staging.
- Keep the model input at 160x160 for first bring-up; raise only after timing and
  RAM margins are measured.
