# Projet Usine 4.0 — NEU-DET et SKAB

Ce dépôt contient l'étude académique d'inspection de tôles du projet Usine 4.0. Le volet NEU-DET reconstruit les expériences Kaggle V3.1 avec une référence classique, des détecteurs YOLO11n, une étude de robustesse, une calibration économique et un protocole de défaut rare. Le volet SKAB existant est conservé séparément ; ce notebook ne le remplace pas.

## Organisation

### SKAB : export Kaggle exact intégré

Le notebook exécuté donne 110 € et 22 fausses alertes pour Isolation Forest.
L’archive `SKAB_V3_standard_local.zip` est une exécution distincte et n’est
pas utilisée. L’export officiel `SKAB_V3_standard.zip` a été vérifié et intégré.

Les dossiers `config/`, `models/`, `tables/` et `figures/` sont dans
`projet/artefacts/skab/`. Les empreintes et la provenance sont vérifiées
avant le chargement des poids.

```sh
uv sync --locked
uv run marimo run projet/skab.py
uv run python -m projet.run --task neu
uv run python -m projet.run --task skab --download-skab
uv run python -m projet.run --task all
```

Le téléchargement explicite conserve les CSV de développement dans
`donnees/SKAB/`. Ensuite, ne plus passer `--download-skab` pour rejouer
hors connexion. Les nouvelles mesures restent séparées des exports Kaggle.

Une fois l’évaluation SKAB explicitement autorisée, la commande préparée
(volontairement non exécutée) est :

```sh
uv run python -m projet.run --task skab --final-skab --download-skab
```

Les seuils restent figés ; les sorties de test sont séparées. La procédure
NEU-DET est décrite dans la section « Test officiel » ci-dessous.

La commande commune a pris **22,53 s** sur la machine locale, avec le cache
NEU-DET et une nouvelle inférence SKAB CPU (1,48 s pour SKAB). Les trois
sources sont comparées dans `sorties/skab_validation/comparison.csv`.
Isolation Forest : AP 0,38038, 4 événements sur 4, 22 fausses alertes,
délai médian 61 s et coût hypothétique 110 € dans les trois sources.
Les neuf coûts sont reproduits par la nouvelle inférence. La relecture
des scores CSV de `zshift_32` ajoute une fausse alerte (265 € contre 260 €)
avec le même seuil strict ; la divergence est conservée dans
`cached_metric_drift.csv`, sans recalibration.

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

La copie originale a maintenant été vérifiée : extraire l'archive sans changer son arborescence dans `donnees/NEU/` (donc `donnees/NEU/NEU-DET/IMAGES` et `ANNOTATIONS`). Les 1 800 empreintes correspondent à l'audit Kaggle. Deux images d'apprentissage sont identiques : il existe 1 799 contenus distincts.

Pour une nouvelle inférence CPU sur les 120 images de validation, puis la comparaison aux exports :

```sh
uv run python -m projet.neu.replay
```

Les nouvelles prédictions et comparaisons sont dans `sorties/neu_validation/`, sans écraser les résultats Kaggle. Le script reprend les modèles déjà calculés ; conserver ce dossier uniquement avec les mêmes poids, données et environnement. Un premier passage a pris 54,77 secondes. Les coûts aux seuils exacts peuvent différer malgré des AP identiques ; voir le rapport de vérification.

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

Le dataset original est désormais disponible et les contrôles XML, de partitions et l'inférence réelle de sept modèles ont été exécutés. Les résultats ne démontrent ni économies industrielles ni performance finale sur le test. Le volet SKAB et le rapport de dix pages restent des livrables distincts.

Voir [projet/VERIFICATION_NEU.md](projet/VERIFICATION_NEU.md) pour le journal de vérification et les limites exactes.

## Utilisation d'outils d'IA

L’ensemble des notebooks a été conçu, développé et exécuté par mes soins. Le recours à des outils d’intelligence artificielle dans leur développement s’est limité à une assistance ponctuelle pour résoudre des erreurs techniques lorsque les recherches dans les documentations officielles et les forums spécialisés ne permettaient pas de trouver une solution satisfaisante.

Des outils d’IA ont également été utilisés pour assister la migration des notebooks, la documentation et les vérifications automatisées. Les résultats expérimentaux proviennent exclusivement des artefacts Kaggle et des recalculs locaux documentés.
