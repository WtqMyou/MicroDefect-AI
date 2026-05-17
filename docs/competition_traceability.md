# Competition Traceability

This project maps directly to the challenge requirements:

- Data acquisition and labeling: `datasets/README.md`, `configs/project.yaml`,
  and `tools/prepare_mvtec_bottle.py`.
- Model selection: YOLOv8s teacher plus micro student detector.
- Optimization: distillation, operator-aware architecture, INT8 PTQ.
- Deployment: GD32 Embedded AI H759I generated project.
- Performance metrics: `src/export/generate_metrics_report.py`.
- Robustness: named splits for low light, exposure, noise, occlusion, blur, and
  tiny defects.
- Explainability: teacher/student comparison and defect heat or box overlays can
  be added to the demo report.
- Closed loop: OLED, LED/alarm GPIO, and UART JSON result reporting.
- Resource analysis: GD32 report plus compiler RO/RW/ZI numbers.
