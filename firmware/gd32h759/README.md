# GD32H759 Firmware Integration

This folder contains the stable application-facing interface for the generated
GD32 Embedded AI H759I project.

Expected integration steps:

1. Start GD32 Embedded AI with `tools\launch_gd32embeddedai.cmd`.
2. Analyze `artifacts\models\student_kd.onnx`.
3. Quantize to INT8 with `artifacts\calibration\microdefect_calib.npz`.
4. Generate a `GD32H759I_CIMC` Keil project with `balanced` optimization.
5. Copy the generated AI invoke files into `firmware/gd32h759/generated/`.
6. Add `Core/Include` and `Core/Src` files from this folder to the Keil project.
7. Replace the weak hook functions in `microdefect_ai.c` with board drivers:
   camera frame capture, preprocessing, AI invoke, OLED, LED/GPIO, and UART.
8. Keep NMS outside the model graph and call `microdefect_nms` after invoke.

Board-driver references in the CIMC kit package:

- UART log: `04 例程模板\05_SerialPortSend_driver.zip`
- OLED: `04 例程模板\19_OLED_driver.zip`
- Camera input: `04 例程模板\35_OV7670_driver.zip`
- SDRAM buffer placement: `04 例程模板\29_SDRAM_driver.zip`

The public API is:

```c
microdefect_status_t microdefect_infer(
    const microdefect_frame_t *frame,
    microdefect_result_t *result,
    microdefect_metrics_t *metrics);
```
