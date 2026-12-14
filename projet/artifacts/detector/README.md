# YOLO11n validation experiment

These files retain the 2,000-image checkpoint, the full-training continuation
checkpoint, trainer settings, epoch histories, tuning predictions, comparison
predictions and exploratory CPU timing. The `.pt` checkpoints use Git LFS.
Trainer settings include paths from the original machine; generate new dataset
paths through the training runner when reproducing the experiment.

The full checkpoint used the earlier 2,000-image checkpoint as initialization.
Its threshold, 0.07305776327848434, was selected on the 626-image validation
tuning subset. Its comparison AP50 was 0.20214, with 417 TP, 1,021 FP and
560 FN on the 626 comparison images. It detected no class-2 reference boxes at
that threshold. These are repeatedly inspected validation results.

Checkpoint SHA-256 hashes:

- `yolo11n-2k-best.pt`: `830b52344f6597f70d9fefb9f0fe105c3b1c179a1f7489f8774249852b56949c`
- `yolo11n-full-best.pt`: `2efd6c9080c8bb2eb0e70633b533837aefd0ca2a9a035579324da22c976ddeaa`

With the prepared data and project environment available, rerun the fixed
comparison from the repository root in PowerShell. The retained full checkpoint
exactly reproduced saved predictions on the first five comparison images in the
local environment:

```powershell
.\.venv\Scripts\python.exe -m projet.training.detector --weights projet/artifacts/detector/yolo11n-full-best.pt --validation-ids projet/artifacts/baselines/image-alert/results.json --validation-id-key comparison_ids --validation-count 626 --evaluate-only --fixed-threshold 0.07305776327848434 --image-size 512 --threads 4 --output .cache/yolo11-replay
```

This command requires a new output directory. Comparison predictions and metrics
can also be inspected from `comparison.json` without rerunning inference. A
clean-clone replay has not yet been verified. The final test remains sealed.
Ultralytics and its model weights have license conditions that require review
before distribution or deployment.
