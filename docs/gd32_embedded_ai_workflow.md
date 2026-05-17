# GD32 Embedded AI Workflow

# GD32 Embedded AI Workflow

Current local tool path:

- Tool: `external\GD32EmbeddedAI_V1.2.0.39432`
- Workspace: `external\GD32EmbeddedAI-workspace`
- Launcher: `external\GD32EmbeddedAI_V1.2.0.39432\GD32EmbeddedAI.exe`
- Board template: `GD32H759I_CIMC`
- Target IDE: Keil / MDK-ARM

The official package stores `GD32EmbeddedAI.exe` inside the p2 root artifact. If
the launcher is missing after copying the package, extract `GD32EmbeddedAI.exe`
from:

```text
external\GD32EmbeddedAI_V1.2.0.39432\p2\org.eclipse.equinox.p2.core\cache\binary\rcpprotest-AI_root.win32.win32.x86_64_1.0.0.202605081113
```

If Windows shows `The GD32EmbeddedAI executable launcher was unable to locate
its companion shared library`, check that this file exists:

```text
external\GD32EmbeddedAI_V1.2.0.39432\plugins\org.eclipse.equinox.launcher.win32.win32.x86_64_1.2.800.v20231003-1442\eclipse_11802.dll
```

If the process starts but no workbench window appears, also check that the
bundled JRE has `jre\bin\javaw.exe`. In the local setup these native files were
restored from the CIMC kit `GD32EmbeddedAI_V1.1.0.35007.zip`, which contains the
same Eclipse launcher/JRE versions.

Start the tool from the project root:

```cmd
tools\launch_gd32embeddedai.cmd
```

1. Prepare the bottle dataset:

```powershell
python tools\prepare_mvtec_bottle.py --source E:\kagglehub\datasets\ipythonx\mvtec-ad\versions\2\bottle --dest datasets\microdefect_yolo
```

2. Export the distilled student model:

```powershell
.\.conda-teacher\python.exe src\export\export_onnx.py --weights artifacts\models\student_kd.pt --output artifacts\models\student_kd.onnx
```

Current exported ONNX contract:

- Input: `images`, shape `[1, 3, 160, 160]`
- Output: `output0`, shape `[1, 5, 2100]`
- NMS is not in the model graph.
- Operators observed locally: `Add`, `Concat`, `Conv`, `Div`, `MaxPool`,
  `Mul`, `Reshape`, `Resize`, `Sigmoid`, `Slice`, `Softmax`, `Split`, `Sub`,
  `Transpose`.

3. Check the model operators:

```powershell
.\.conda-teacher\python.exe src\export\check_gd32_ops.py --onnx artifacts\models\student_kd.onnx
```

The local whitelist currently flags `Sigmoid` and `Slice`; treat GD32 Embedded
AI's Analyze step as the authority. If Analyze fails on `Slice`, use the fallback
route through TinyNeuralNetwork / TFLite export before generating firmware.

4. Build the calibration set:

```powershell
.\.conda-teacher\python.exe src\export\make_calibration_npz.py --images datasets\microdefect_yolo\images\val --output artifacts\calibration\microdefect_calib.npz
```

For the final deployment run, prefer a mixed calibration folder with normal and
defect images and up to 100 samples. The current validation-only NPZ contains 9
samples because the first bottle validation split is small.

5. In GD32 Embedded AI:
   - Create a new project.
   - Import `artifacts\models\student_kd.onnx`.
   - Analyze the model and review unsupported operators.
   - Confirm the converted TFLite input is NHWC. The MCU preprocessing path
     must feed the generated model in the TFLite layout even though the ONNX
     source is NCHW.
   - Quantize to INT8 with the NPZ calibration set.
   - Generate a `GD32H759I_CIMC` Keil project with `balanced` optimization first.
   - Run AutoVerify or DatasetVerify Benchmark.
   - Generate the report and copy key numbers into `artifacts/reports`.

6. Integrate generated invoke files with `firmware/gd32h759`.

Use the CIMC kit examples as driver references:

- UART log: `04 例程模板\05_SerialPortSend_driver.zip`
- OLED: `04 例程模板\19_OLED_driver.zip`
- External SDRAM if activation buffers exceed SRAM: `04 例程模板\29_SDRAM_driver.zip`
- Camera input: `04 例程模板\35_OV7670_driver.zip`

Keep Benchmark logs. The competition report must include model size, latency,
FPS, Flash, RAM, accuracy metrics, and optimization before/after comparison.
