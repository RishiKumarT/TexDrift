# Project overview

TexDrift investigates whether selective, cost-aware adaptation can recover textile detection performance on chronological inspection replays while using less compute than periodic retraining. A YOLO detector localizes defects. A fixed visual encoder and model-output summaries monitor changes. Delayed labelled audits establish whether performance declined. The policy can collect labels, propose calibrated scores, or start a training workflow. Independent validation controls activation.

The demonstration starts with a real trained baseline and follows inspection, drift evidence, a recorded decision, actual candidate training or import, candidate evaluation, promotion or rejection, and continued inspection. Include a rollback demonstration and a stable control. The experimental outcome can favor any strategy.

The target is one local workstation and a single operator. Real camera integration and industrial qualification are outside capstone scope. See [requirements](REQUIREMENTS.md), [evaluation](EXPERIMENTAL_EVALUATION.md), and [roadmap](DEVELOPMENT_ROADMAP.md).
