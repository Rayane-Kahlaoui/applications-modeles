# Final submission plan: NEU-DET, rare defects, and SKAB

**Starting point (run 8):** Keep standard YOLO11n at 640 as the NEU-DET reference. Validation mAP50–95 was **0.4460**, versus **0.4256** for P2 and **0.4184** for P2 with hard-class sampling and loss changes. The selected baseline scored **0.7825 mAP50** and **0.4259 mAP50–95** on 600 test images. These are existing results, not targets or evidence that another model will beat them.

Use the [training notebook](./notebooks/gpu_finetuning_experiments.ipynb) for implementation and the [report record](../../Base/04-report-record.md) for decisions and results. The [handoff](./HANDOFF.md) covers the earlier runs through run 6.

## 1. Verify the protocol before retraining

- [ ] Compare the actual train, validation, and test image IDs with the professor’s `tp.decoupage_neu()`. Save differences per split; matching counts (1,080 / 120 / 600) alone do not prove equivalence.
- [ ] If IDs differ, regenerate from the official split and re-establish the baseline. Mark previous scores as historical rather than directly comparable.
- [ ] Confirm the current brief’s rare-defect conditions, SKAB split, required metrics, and submission format. Disable routine final-test evaluation during development: the NEU test has already been inspected.

## 2. Diagnose the two weak classes without training

- [ ] Load the run 8 baseline checkpoint and evaluate the 20 crazing and 20 rolled-in-scale **validation** images (regenerate this list if the split changes). Save side-by-side ground truth and predictions with class and confidence.
- [ ] At a documented confidence threshold, match predictions to boxes one-to-one. Count correct detections, missed boxes, wrong classes, poor localization, and unmatched predictions. Record the IoU rules and keep ambiguous examples for visual review.
- [ ] Compare original XML against converted boxes on representative training and validation examples, including filename/XML class disagreements. If conversion is wrong, correct it and rerun the reference before attributing errors to the model.

**Deliverable:** a 40-image gallery and a per-class error table. Use these to choose the next experiment.

## 3. Test one targeted change

| Dominant validation finding | Controlled comparison |
|---|---|
| Faint defects are missed entirely | Baseline versus the same model with mild local contrast enhancement, applied consistently in training and inference. |
| Defects are found but boxes fit poorly, and annotations check out | Standard YOLO11n at 640 versus 768; keep the detection head unchanged. |

- [ ] Hold split, initialization source, optimizer, augmentation, batch size and training budget fixed where possible. Record any unavoidable difference.
- [ ] Screen on validation. Compare the strongest challenger with the baseline using the same three training seeds and fixed image IDs. Report paired per-seed differences, mean mAP50–95, and AP and recall for both weak classes.
- [ ] Promote only a repeatable overall gain and explain any class-level trade-off. Otherwise keep YOLO11n at 640. Defer more P2, SAM and optional Severstal segmentation work.

## 4. Complete the rare-inclusion study

- [ ] Compare nested training subsets of **5, 10, 15, and all inclusion images**, retaining every non-inclusion training image and identical validation IDs. Save the sampled IDs. Match the baseline training recipe, including optimizer and augmentation.
- [ ] Plot inclusion AP50–95 and recall versus the number of examples, alongside overall mAP50–95. The run 8 pilot gave inclusion validation AP50–95 **0.360 with 15 images versus 0.514 with full data**; training settings also differed, so this is not yet a controlled estimate.

## 5. Finish the other graded comparisons in parallel

- [ ] **Classical NEU detector:** adapt the existing classical localization work to predict six NEU classes and boxes. Compare it with YOLO on identical IDs using the same evaluator; an image-only classifier is not a detection reference.
- [ ] **SKAB:** start while the detector trains. Follow the prescribed time-series split; avoid overlapping windows across partitions. Fit preprocessing on training data and select anomaly thresholds on validation. Compare a simple statistical baseline with one challenger using the brief’s metrics. Include an annotated timeline showing detections, misses and false alarms.

## 6. Freeze, evaluate, and package

- [ ] Freeze each method, preprocessing, thresholds and checkpoint-selection rule before final evaluation. Do not select the best seed on test.
- [ ] Report NEU overall and per-class test results, the controlled rare-defect comparison, and SKAB results. Separate validation from test throughout and disclose prior inspection of the NEU test set.
- [ ] Export executed notebooks, split IDs, configs, package versions, class mapping, metrics, plots and uniquely named checkpoints. Verify that the archived winner reloads and produces predictions without retraining.

**First milestone:** verified official split IDs plus the validation error gallery. **Submission milestone:** reproducible results for all three required tracks, even if the original detector remains the winner.
