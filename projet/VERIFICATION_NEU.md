# Vérifications locales — 20 décembre 2026

## Exécuté avec succès

- Extraction non destructive : 549 membres inventoriés dans les archives externe et imbriquée, CRC lus, 21 empreintes de modèles comparées au manifeste.
- Environnement uv installé : Python 3.12, Marimo 0.25.2, scikit-learn 1.6.1, scikit-image 0.25.2, Ultralytics 8.4.243, TorchMetrics 1.9.0, PyCOCOTools 2.0.11. PyTorch CPU 2.16.0 et torchvision CPU 0.29.2 diffèrent de Kaggle ; le chargement et l'inférence technique ont réussi.
- Recalcul COCO et comptes opérationnels pour les 21 modèles du bundle : accord avec les exports à 10⁻⁶.
- Cas fonctionnels : prédiction parfaite, aucune prédiction, mauvaise classe, mauvaise localisation, doublon ; tenseurs mono-classe aplatis explicitement.
- Chargement des 21 checkpoints ; ordre des six classes vérifié sur les modèles YOLO.
- Inférence classique et C03 sur une image synthétique 200 × 200 : respectivement 2 et 100 propositions brutes. Ce contrôle technique n'est pas une mesure NEU-DET.
- Sélection recalculée depuis le leaderboard : C03, seul modèle éligible.
- Recalcul des cinq plis C03 : class 2 940 €, global 2 895 €, half 2 785 €. Les seuils half réajustés correspondent à l'export.
- Contrôle syntaxique des modules et contrôle Marimo sans erreur.
- Export HTML non interactif réussi ; sortie de session Marimo sauvegardée. Aucun entraînement ni téléchargement de poids à l'ouverture.
- Les trois poids préexistants suivis par Git LFS ont des SHA256 identiques aux pointeurs du commit initial ; ils n'ont pas été modifiés.
- Recherche du dataset : aucun dossier NEU-DET n'existe dans le parent ADL, le dépôt des TD, `Project/donnees` ou les caches. L'endpoint public Kaggle fourni renvoie HTTP 404 sans authentification ; aucun identifiant Kaggle local n'est configuré.
- Durée mesurée du recalcul `uv run python -m projet.neu.verify` : environ 28 secondes après résolution de l'environnement uv. Cette mesure couvre les 21 modèles de validation et la calibration, sans entraînement ni test.

## Comparaison des métriques de validation

| Modèle | Kaggle mAP50–95 | Recalcul local | Coût local réajusté |
|---|---:|---:|---:|
| Local | 0,109722488 | 0,109722488 | 10 830 € |
| Standard | 0,411546230 | 0,411546230 | 2 925 € |
| Texture | 0,414086521 | 0,414086521 | 2 990 € |
| Hard | 0,393644780 | 0,393644780 | 3 425 € |
| Mixed | 0,368540139 | 0,368540139 | 3 200 € |
| C03 | 0,405899704 | 0,405899704 | 2 810 € |

Ces valeurs proviennent du recalcul effectivement exécuté. Les détails sont conservés dans `artefacts/neu_det/local_verification.json`. Les tableaux et graphiques de l'application lisent les artefacts et non ce document.

Les moyennes rares et les quantiles bootstrap sont retrouvés par agrégation des CSV. Le bootstrap n'a pas été réexécuté. L'archive ne contient que 120 images de vérité terrain, toutes de validation.

## Non vérifié / reste à faire

- Dataset NEU-DET original absent des dossiers examinés : pas de vérification locale des 1 800 images, XML, hashes inter-partitions ni des sélections rares à partir des annotations.
- L'appartenance du manifeste est sans chevauchement, mais son identité avec `tp.decoupage_neu()` sur les fichiers réels n'est pas encore démontrée.
- L'inférence sur images réelles, les galeries locales et les propositions sur images originales restent à vérifier une fois NEU_ROOT disponible.
- Le worker YOLO et l'apprentissage classique sont conservés, mais aucun entraînement n'a été exécuté. Le lanceur GPU et sa reprise ne sont pas validés en conditions GPU.
- Le lanceur test est implémenté mais volontairement non exécuté. Les confirmations full prévues par le protocole original ne sont pas présentes.
- L'export HTML fonctionne ; les interactions navigateur avec téléversement n'ont pas été testées manuellement.
- La durée de relance sur une machine de l'école et un clonage propre complet n'ont pas été mesurés.
- Les prédictions des variantes non retenues et les checkpoints hors bundle ne sont pas tous exposés dans le visualiseur ; leurs résultats et métadonnées sont conservés. Le notebook corrigé distinct n'a pas été retrouvé.
- SKAB et rapport final restent hors de cette migration.

## Nettoyage effectué

- Retirés : `projet/PLAN_MIGRATION_NEU.md` (contenu intégré au README et à ce rapport), `projet/neu_det_validation.html` (export régénérable ignoré par Git), ainsi que les `__pycache__` générés pendant les contrôles.
- Conservés : `projet/__marimo__/` car le sujet demande une copie Marimo avec sorties, les notebooks sources, les scripts d'entraînement, les résultats CSV/JSON/figures et tous les poids nécessaires.
- Aucune archive originale, donnée brute, contribution SKAB, poids ou résultat expérimental n'a été supprimé.

La migration ne peut donc pas être déclarée entièrement vérifiée selon la définition de fin tant que les données originales ne sont pas disponibles.
