# Usine 4.0 — NEU-DET and SKAB

This project was completed for the Applied Deep Learning module (ING3 AI option) at CY Tech, taught by Franklin Brasa. It addresses three required problems: locating and classifying steel-surface defects in NEU-DET, detecting the rare `inclusion` class with only 15 positive training images, and detecting pump anomalies in SKAB time series.

I developed and ran the experimental Jupyter notebooks on Kaggle. The Marimo applications present that work locally using the saved models, predictions, configurations and results; opening them does not retrain anything. Group members and individual contributions are not listed here because they could not be verified from the project files.

## Repository layout

| Location | Purpose |
|---|---|
| `projet/neu_det.py`, `projet/skab.py` | Interactive Marimo applications, written in French |
| `projet/run.py` | Common command for replaying the development evaluations |
| `projet/neu/`, `projet/maintenance.py` | Data handling, inference and evaluation code |
| `projet/notebooks/NEU_DET.ipynb`, `projet/notebooks/SKAB.ipynb` | Executed Kaggle notebooks, including their original outputs |
| `projet/artefacts/neu_det/`, `projet/artefacts/skab/` | Exported checkpoints, classical models, scaler, predictions, scores, training histories, figures and experiment metadata |
| `projet/artefacts/final_freeze.json` | Model choices and configurations frozen before the official tests |
| `projet/artefacts/neu_det/final_test/`, `projet/artefacts/skab_test/` | Saved official test results, kept separate from validation |
| `TD/TP1`–`TD/TP4` | The four supplied Marimo TP files; `TD/outils/` contains their course utilities and test modules |

The artifact directories are part of the experimental record, not disposable caches. The manifests link models to weights, class order, splits, rare-defect selections and operating thresholds. Hashes in the exports and the freeze manifest support integrity checks. Both selected and non-selected experiments are retained so the comparisons can be traced back to the Kaggle runs. The raw datasets are **not** committed.

## Setup

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --locked
```

Place the unmodified NEU-DET dataset under `donnees/NEU/NEU-DET/` so that its `IMAGES` and `ANNOTATIONS` directories remain in their original layout. SKAB CSV files belong under `donnees/SKAB/`. To download and verify the SKAB development files on the first run, add `--download-skab` to the SKAB command below. Subsequent runs use the local files and do not require a network connection. Both `donnees/` and `.venv/` are excluded from Git.

## Open and test the project

Run each command from the repository root:

```sh
uv run marimo run projet/neu_det.py
uv run marimo run projet/skab.py
```

The applications let you inspect the saved validation results and figures. NEU-DET also provides an annotated-image viewer and inference using the saved classical and YOLO weights; SKAB provides recording and model selectors with a time-series view. The official-test sections read saved test results. Their **Run final evaluation** buttons do nothing unless clicked.

The four supplied course practicals can be opened separately:

```sh
uv run marimo run TD/TP1/tp1_vision.py
uv run marimo run TD/TP2/tp2_detection.py
uv run marimo run TD/TP3/tp3_series_temporelles.py
uv run marimo run TD/TP4/tp4_foundation_models.py
```

Their shared `tp_utils.py` and `tests_tp1.py`–`tests_tp4.py` are under `TD/outils/`, where the TP files expect them. The files are the versions supplied for this submission; syntax and Marimo structure were checked, but individual exercise completion and every data-dependent cell were not independently verified.

For command-line checks and reproducibility:

```sh
uv run marimo check projet/neu_det.py
uv run marimo check projet/skab.py
uv run python -m projet.neu.verify
uv run python -m projet.run --task all
```

`projet.neu.verify` checks artifact hashes and recalculates NEU-DET validation metrics from the saved predictions; it does not run inference. `projet.run --task all` runs the existing NEU-DET validation replay and SKAB development replay with saved weights and configurations. Use `--task neu` or `--task skab` to run one part. On a first SKAB run without local CSVs, use `--task skab --download-skab`. The replay may reuse local prediction caches in `sorties/`; it never trains or tunes on the official tests. The saved official results remain in the artifact directories above.

On the local development machine, a common replay with a NEU-DET cache and fresh SKAB CPU inference took **22.53 seconds**. The first inference of seven NEU-DET models on the 120 validation images took **54.77 seconds**. These are local measurements, not timings from a school computer.

## Scope and limitations

NEU-DET images are only 200 × 200 pixels, and two training files have identical content. The SKAB validation comparison has four anomaly events and learns normal behavior from one recording. The operating costs are experimental assumptions, not demonstrated factory savings. Reading back the saved `zshift_32` CSV scores adds one validation false alarm at the unchanged threshold. Earlier exploratory access to the NEU-DET test set in V1 is also a limitation. Official test results are reported separately and were not used to change the selected models or thresholds.

## Use of AI tools

I designed, implemented and ran the original experimental Kaggle notebooks myself. When I encountered technical problems I could not resolve through documentation or forum discussions, I used AI tools for occasional assistance. AI assistance was also used extensively **after the experiments** to migrate the notebooks and saved artifacts to Python and Marimo, write documentation, and build verification checks. The trained weights and experimental results come from the Kaggle runs or calculations on the saved, authentic data. I remain responsible for reviewing and understanding the submitted work.
