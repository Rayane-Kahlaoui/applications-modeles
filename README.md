# Projet Usine 4.0 — NEU-DET et SKAB

Ce dépôt contient l'étude académique d'inspection de tôles du projet Usine 4.0. Le volet NEU-DET reconstruit les expériences Kaggle V3.1 avec une référence classique, des détecteurs YOLO11n, une étude de robustesse, une calibration économique et un protocole de défaut rare. Le volet SKAB existant est conservé séparément ; ce notebook ne le remplace pas.

## Organisation

- `projet/neu_det.py` : notebook Marimo principal, rédigé en français.
- `projet/neu/` : lecture du dataset, métriques, calibration, inférence, référence classique, entraînement optionnel et verrou du test.
- `projet/artefacts/neu_det/` : poids, prédictions, annotations, métriques, figures, configurations et inventaire V3.1.
- `projet/notebooks/` : notebooks sources existants, conservés comme références.
- `projet/preprocessing/`, `projet/training/`, `projet/tests/`, `projet/mlops/` : travaux existants du groupe, préservés.
- `DataPrep/` : préparation et preuves existantes, notamment SKAB/Severstal historiques.

## Installation

Python 3.12 ou 3.13 et [uv](https://docs.astral.sh/uv/) sont recommandés. Depuis la racine :

```powershell
uv sync --locked
```

Le notebook utilise l'environnement déclaré dans `pyproject.toml`. Les poids et prédictions du bundle sont locaux ; aucune installation ni connexion réseau n'est déclenchée par le notebook.

## Dataset NEU-DET

Le dataset original n'est pas versionné. Il doit être récupéré depuis le dataset Kaggle du projet et placé dans `donnees/NEU/`, ou exposé via `NEU_ROOT` vers un dossier nommé `NEU` contenant les images et XML Pascal VOC.

```powershell
$env:NEU_ROOT = "C:\chemin\vers\NEU"
```

Le dépôt vérifie ensuite les 1 800 images, les XML, les dimensions, les doublons, les classes et l'identité exacte avec `tp.decoupage_neu()`. Il refuse toute partition différente du manifeste V3.1. Le dataset brut est ignoré par Git.

## Notebook et validation

```powershell
uv run marimo edit projet/neu_det.py
uv run marimo run projet/neu_det.py
uv run marimo check projet/neu_det.py
uv run marimo export html projet/neu_det.py -o projet/neu_det_validation.html
```

Le mode par défaut charge les artefacts et ne lance aucun entraînement. Le bouton d'audit active seulement les contrôles XML quand `NEU_ROOT` est disponible. L'inférence interactive accepte une image NEU-DET 200 × 200, charge C03 ou la référence classique et met en cache le modèle.

## Reproduire les résultats disponibles

```powershell
uv run python -m projet.neu.verify
```

Cette commande recalcule les métriques sur les prédictions de validation sauvegardées et vérifie les SHA256, l'ordre des classes, les cas fonctionnels IoU/AP, la sélection C03, les coûts hors pli et les seuils. Elle ne relance pas d'inférence massive et ne touche pas au test.

Pour reconstruire le bundle après une nouvelle copie de l'archive originale :

```powershell
uv run python projet/prepare_neu.py "C:\chemin\vers\results_v31.zip"
```

## Poids et inférence

- C03 : `projet/artefacts/neu_det/6f56d90fe8c8fa2a97c3.pt`.
- Standard : `projet/artefacts/neu_det/569be6025954ad50d309.pt`.
- Baseline classique locale : `projet/artefacts/neu_det/a55273d3caa3bfa26c5b.joblib`.

Les scripts exportés `predict.py` et `evaluate.py` sont conservés dans le bundle pour la provenance. L'application utilise les adaptateurs de `projet/neu/` et force les coordonnées 200 × 200, le plancher 0,001 et la limite de 100 détections.

## Entraînement optionnel

L'entraînement n'est jamais automatique. Le worker original et un lanceur vérifiant les poids initiaux sont conservés :

```powershell
uv run python -m projet.neu.training --model C03 --data donnees/NEU --pretrained C:\poids\yolo11n.pt --output cache/replay_C03 --gpu 0 --train
```

Cette commande nécessite un environnement PyTorch CUDA adapté et un poids générique dont le SHA256 correspond à la configuration historique. Aucun entraînement n'a été lancé pendant la migration.

## Test officiel

Les scores exportés sont des scores de validation. Le test officiel de 600 images reste verrouillé et n'a pas été exécuté. Après finalisation expérimentale et confirmation du responsable uniquement :

```powershell
uv run python -m projet.neu.final_test --data donnees/NEU --freeze bd9664c8d3341ba2 --choices-finalized
```

Le lanceur vérifie le split, applique les seuils gelés, écrit un verrou et refuse une configuration différente. Il ne sert pas à sélectionner le modèle ou le seuil.

## Résultats et limites

Le recalcul local retrouve les métriques Kaggle à 10⁻⁶ : mAP50–95 0,109722 (classique), 0,411546 (Standard), 0,414087 (Texture), 0,393645 (Hard), 0,368540 (Mixed) et 0,405900 (C03). C03 est le choix formel selon robustesse et coût, avec coût réajusté 2 810 € sous les hypothèses 5 €/FP et 50 €/FN.

Le dataset original n'était pas présent lors de cette migration et l'URL Kaggle fournie n'a pas permis de téléchargement public sans authentification. Les contrôles XML, l'inférence sur images réelles, la galerie locale et la comparaison image-par-image sont donc prêts mais restent à exécuter dès que `NEU_ROOT` est disponible. Les résultats ne démontrent ni économies industrielles ni performance finale sur le test. Le volet SKAB et le rapport de dix pages restent des livrables distincts.

Voir [projet/VERIFICATION_NEU.md](projet/VERIFICATION_NEU.md) pour le journal de vérification et les limites exactes.

## Utilisation d'outils d'IA

Des outils d'IA ont été utilisés pour assister l'audit, la migration du notebook, la documentation et les vérifications automatisées. Les résultats expérimentaux proviennent exclusivement des artefacts Kaggle et des recalculs locaux documentés.
