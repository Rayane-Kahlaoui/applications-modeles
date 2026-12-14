# Steel-defect project handoff

**Date:** 2026-12-11  
**Workspace scope:** `ADL/Project` and `ADL/Base` only.

## Purpose

This document records the work completed in this session, the professor's updated requirements, the measured results from each recorded run, known failures and fixes, and the next actions for continuing the project.

## Current project direction

The graded steel-sheet task is now **NEU-DET object detection**. The principal model is YOLO11n; the model must predict the defect class and its bounding box. Severstal remains useful as an optional segmentation/pretraining study, but its results are not the primary graded result. The image-level EfficientNet classifier is retained because its performance was already strong.

The active notebook is [gpu_finetuning_experiments.ipynb](./notebooks/gpu_finetuning_experiments.ipynb). The research decisions and literature notes are also recorded in [04-report-record.md](../../Base/04-report-record.md).

## Professor's guidance

The professor explained that the subject changed recently and that the latest [SUJET.md](./SUJET.md) must be used. The relevant requirements and recommendations are:

- CPU-time/industrialisation constraints were removed.
- SKAB time series and rare defects are mandatory, in addition to steel sheets.
- Steel sheets use NEU-DET and `tp.decoupage_neu()`.
- Severstal may be used for pretraining, but the result assessed for steel sheets is the NEU-DET test result.
- NEU-DET supplies bounding boxes, not masks. The required task is detection of defect type and box, so YOLO11n is an appropriate baseline.
- Include a non-deep-learning reference method beside YOLO.
- For optional Severstal segmentation, preserve the original 1600×256 geometry; use full-resolution 256×256 or 256×512 crops rather than stretching the strip into a square.
- A detector does not produce masks; use YOLO11n-seg or a pretrained-encoder U-Net if segmentation is retained.
- For Severstal class 2, count images containing the class and oversample before changing resolution.
- Use a five-image overfit test: failure to memorize it indicates a data/mask pipeline problem before an architecture problem.

## Data and evaluation protocol

Kaggle NEU-DET input path:

`/kaggle/input/datasets/rdsunday/neu-urface-defect-database/NEU-DET`

The notebook prepares a deterministic, disjoint split of the 1,800 NEU images:

| Split | Images | Role |
|---|---:|---|
| Train | 1,080 | Model fitting and augmentation |
| Validation | 120 | Model selection and early stopping |
| Test | 600 | Locked until final evaluation |

The six NEU classes are `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`. The notebook converts Pascal VOC XML annotations to YOLO labels. Because the source dataset has one canonical defect class per image while some XML annotations are inconsistent or unknown, the current preparation policy uses the filename/class convention consistently and records the mismatch counts.

The final test is run only after selecting the validation winner. Do not use test metrics to tune hyperparameters.

## Results by run

### Severstal experiments

| Track | Best recorded result | Assessment |
|---|---:|---|
| EfficientNet-B0 image-level classification | Validation AP **0.965861** at epoch 19 | Strong enough to retain as the classification model |
| Four-channel segmentation | Validation mean IoU **0.093981** at epoch 9 | Poor; not suitable as the main project result |

The classification target is image-level defect/no-defect. The segmentation target has four independent mask channels. Earlier failures included an ambiguous NumPy array truth-value (`bool(labels)`), a segmentation `pos_weight` shape mismatch, invalid YOLO label/image paths, missing `ultralytics`, and a resume YAML path being duplicated. These were fixed in successive notebook versions.

### NEU-DET initial baseline

An earlier NEU baseline reported approximately validation precision **0.784**, recall **0.719**, mAP50 **0.794**, and mAP50-95 **0.450**. One earlier held-out result reported precision **0.750**, recall **0.720**, mAP50 **0.772**, and mAP50-95 **0.412**. Its per-class test mAP50-95 was approximately: crazing **0.169**, inclusion **0.439**, patches **0.578**, pitted_surface **0.524**, rolled-in_scale **0.289**, scratches **0.474**. Treat these numbers as historical because the preparation protocol was subsequently corrected.

### `test-run-3 (4)`

The run completed without runtime errors and selected `neu_yolo11s_full`. Final held-out test metrics:

| Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| 0.680155 | 0.698529 | 0.739097 | 0.394340 |

Preparation reported 1,800 records, 3 duplicate XML objects removed, 188 XML/filename class mismatches retained, and 628 unknown XML boxes using the filename fallback.

### `test-run-3 (5)` — corrected NEU labeling and comparison run

Preparation reported 1,800 records, 3 duplicate XML objects removed, 816 XML labels replaced by filename class, and 628 unknown XML boxes.

Validation comparison:

| Experiment | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `neu_yolo11n_full` | 0.762013 | 0.723813 | 0.799849 | **0.446028** |
| `neu_yolo11s_full` | 0.684358 | 0.692617 | 0.751507 | 0.429672 |
| `neu_yolo11n_no_mosaic` | 0.695929 | **0.773246** | 0.776117 | 0.431445 |
| `neu_yolo11n_weak_classes` | 0.753422 | 0.677763 | 0.762986 | 0.433017 |

The selected validation winner was `neu_yolo11n_full`. Final held-out test metrics:

| Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| **0.743584** | **0.723561** | **0.782488** | **0.425861** |

Per-class final test mAP50-95:

| Class | mAP50-95 | Interpretation |
|---|---:|---|
| crazing | 0.196 | Main weakness |
| inclusion | 0.461 | Moderate |
| patches | 0.592 | Strong |
| pitted_surface | 0.495 | Good |
| rolled-in_scale | 0.304 | Second weakness |
| scratches | 0.507 | Strong |

Compared with `test-run-3 (4)`, the corrected run improved precision from 0.680 to 0.744, recall from 0.699 to 0.724, mAP50 from 0.739 to 0.782, and mAP50-95 from 0.394 to 0.426. This is a credible baseline, but not yet excellent: `crazing` and `rolled-in_scale` remain substantially weaker than the other classes.

### `test-run-3 (6)`

The baseline `neu_yolo11n_full` began and reproduced validation mAP50-95 **0.446028**. The P2 experiment then failed before training because Kaggle's Ultralytics installation did not contain `yolo11-p2.yaml`. No P2 or hard-class result and no final test result should be claimed from this run. The current project notebook embeds the P2 model YAML directly to remove that dependency; rerun it from the first cell.

## Current notebook changes

The current notebook includes:

- exact NEU-DET Kaggle path;
- deterministic train/validation/test preparation and an integrity audit;
- canonical filename-based class handling for inconsistent XML labels;
- validation-only model selection and a final locked test evaluation;
- YOLO11n full-image baseline;
- embedded YOLO11n-P2 high-resolution head experiment;
- hard-class experiment with oversampling for `crazing` and `rolled-in_scale`, class-weighted training emphasis, and higher DFL weight;
- optional older comparison experiments disabled by default;
- robust checkpoint lookup and export support;
- optional Severstal segmentation code kept separate from the NEU-DET main path.

These changes are motivated by the class-level results and by the literature, but they are hypotheses until the new run is completed.

## Literature and model decisions

The most relevant evidence reviewed was:

- [ATFL-Swin-YOLO](https://www.nature.com/articles/s41598-026-61060-1): high-resolution P2 detection, Swin-style feature extraction, and adaptive focal weighting; it reports an improvement on its NEU-DET protocol, but the split and implementation differ from ours.
- [Generalized Focal Loss](https://proceedings.neurips.cc/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf): motivates better handling of localization-quality and classification imbalance.
- [VarifocalNet](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.pdf): IoU-aware classification is a possible future detector change, but should not be added before the P2/oversampling ablation is measured.
- [Focal Loss](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf): supports focusing learning on hard/rare examples.
- [SAHI](https://arxiv.org/abs/2202.06934): tiled inference can help small or thin defects, but must be evaluated without changing the official test protocol.
- [Segment Anything](https://openaccess.thecvf.com/content/ICCV2023/papers/Kirillov_Segment_Anything_ICCV2023_paper.pdf): useful as an optional annotation/mask-assistance tool, not a substitute for NEU-DET's required box detector.
- [Industrial SAM evaluation](https://www.sciencedirect.com/org/science/article/pii/S1546221824003394): supports treating SAM as an industrial-domain adaptation/annotation experiment rather than assuming zero-shot masks will improve the graded detector.

The literature review and decision record are in [04-report-record.md](../../Base/04-report-record.md). The current implementation is intentionally conservative: it tests P2, hard-class sampling and high-resolution inputs before introducing a custom loss or a new backbone.

## Next run checklist

1. Start a fresh Kaggle session with the NEU-DET dataset attached at the path above.
2. Copy or upload the current [gpu_finetuning_experiments.ipynb](./notebooks/gpu_finetuning_experiments.ipynb).
3. Run every cell from the top; do not execute only the failed P2 cell because the embedded YAML and prepared paths are defined earlier.
4. Keep `DATASET_MODE='neu'`, `RUN_DETECTION=True`, and the final test flag enabled only in the final evaluation cell.
5. Let the baseline, P2, and hard-class experiments finish, or resume only from a checkpoint created by the same experiment and dataset YAML.
6. Compare validation mAP50-95 first, then inspect per-class validation metrics. Use the test split once, after selecting the winner.
7. Export the notebook outputs, metrics, plots, configs, checkpoints, and `neu_prepared` manifest for the next analysis.
8. Add SKAB and a non-deep-learning NEU reference method before final submission; neither is represented by the detector metrics above.

## Do not claim yet

- Do not claim that P2, SAM, VarifocalNet, or SAHI improved the result until a completed, comparable experiment proves it.
- Do not use `test-run-3 (6)` as a P2 result; it failed before P2 training.
- Do not treat the Severstal segmentation IoU as the NEU-DET grade.
- Do not tune on the locked NEU test split.
- Do not claim the project is complete until SKAB, rare-defect work, and the classical reference are added.

