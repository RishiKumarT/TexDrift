# TexDrift

TexDrift is a research capstone for textile defect detection and monitored adaptation. It uses a verified FabriD v5 dataset, CPU-served YOLO11n, ordered inspection replay, frozen Page-Hinkley monitoring, independent delayed-label performance audits and a cost-aware recommendation policy.

YOLO11n v1 is active at generation 1. Version 2 is inactive. Operator-initiated research v3 was independently evaluated and rejected. The final protected run compared static, periodic and cost-aware strategies. All kept v1 and measured clean mAP@50:95 of 0.0830. Both frozen detectors detected both simulated brightness shifts. Successful policy-driven training, recovery and live redeployment remain undemonstrated.

- [Demo and startup runbook](docs/DEMO_RUNBOOK.md)
- [Dataset and baseline training](docs/P1_VERIFICATION.md) · [YOLO training and inference](docs/P2_VERIFICATION.md)
- [Research training and validated rejection](docs/P6_2_VERIFICATION.md)
- [Final comparative evaluation and verified artifacts](docs/P8_VERIFICATION.md)
- [Development roadmap](docs/DEVELOPMENT_ROADMAP.md) · [Research limitations](docs/RISKS_AND_LIMITATIONS.md)
