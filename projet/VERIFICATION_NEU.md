# Vérifications locales — 20 décembre 2026

## Complément : données originales et nouvelle inférence CPU

Cette section remplace les limitations historiques ci-dessous concernant l'absence du dataset.

- Archive `archive (1).zip` : 3 600 membres, contrôle CRC réussi ; SHA256 `322f16d86e5b2e1be0a2e3a6363218acce56ba0570f869e74654c30fe907888a`.
- Extraction non destructive dans `donnees/NEU/`, arborescence interne conservée. Git ignore ce dossier.
- 1 800 noms d'images, 1 799 contenus SHA256 distincts : `patches_101.jpg` et `patches_105.jpg` sont identiques, tous deux dans l'apprentissage.
- Les 1 800 SHA256 correspondent à `audit.csv` Kaggle. Découpage exact 1 080/120/600 conforme à la copie des fonctions officielles ; aucune évaluation du test.
- 123 images multiclasses, 188 divergences, 3 annotations dupliquées confirmées. Les 263 objets de validation sont identiques aux annotations exportées.
- Sélections enregistrées 0, 42, 123 : 15 images positives inclusion chacune ; 866 images conservées par sélection.
- Inférence réelle sur 120 images pour classique, Standard, Texture, C03, Target2 graines 0/42/123 : 54,77 secondes, audit et métriques inclus. Relecture des caches : 23,45 secondes.

| Modèle | mAP Kaggle | mAP depuis cache | mAP nouvelle inférence | Coût Kaggle/cache | Coût nouvelle inférence |
|---|---:|---:|---:|---:|---:|
| Local | 0,109722 | 0,109722 | 0,109722 | 10830 | 10930 |
| Standard | 0,411546 | 0,411546 | 0,411546 | 2925 | 2975 |
| Texture | 0,414087 | 0,414087 | 0,414087 | 2990 | 3140 |
| C03 | 0,405900 | 0,405900 | 0,405900 | 2810 | 2810 |

Les AP50 et AP75 concordent également. Les tableaux complets, dont les modèles rares, précision, rappel, FP/FN et coûts, sont reproductibles par `python -m projet.neu.replay` dans `sorties/neu_validation/comparison.csv`. Les résultats historiques ne sont pas modifiés.

Les comparaisons de scores par rang montrent des écarts jusqu'à environ 4,9e-6 pour YOLO et 2,3e-15 pour le classique. Les seuils ont parfois exactement la valeur d'un score historique : respectivement 2/1/3/0 franchissements pour Local/Standard/Texture/C03 expliquent leurs coûts différents. Aucun epsilon ni seuil retouché n'est appliqué. Pour les quatre modèles principaux, mêmes classes et nombres de boîtes ; écarts de coordonnées inférieurs à 0,002 pixel. Target2 graine 0 présente un changement de rang (la comparaison brute par rang ne suffit pas à mesurer sa localisation), et Target2 graine 123 un nombre de détections différent sur une image. Une analyse par appariement reste nécessaire pour ces deux exceptions. Tolérances descriptives, pas une garantie universelle CPU/GPU.

`uv sync --locked`, `git status`, `git lfs status` et `git lfs fsck` réussissent sans désactiver les filtres. Les refus DLL/LFS du sandbox ne se reproduisent pas hors sandbox. Aucun correctif des filtres Git n'est nécessaire. Un nouvel environnement intégral et Linux restent à tester.

Marimo a été lancé réellement sur localhost:2718 : les 18 sections sont rendues sans erreur détectée par le sélecteur `marimo-error`. Sélection d'image, changement de modèle de coût, curseur de seuil, bouton d'audit, téléversement d'une image réelle et déclenchement de l'inférence ont été exercés dans le navigateur. La vérification visuelle exhaustive des résultats après chaque interaction, des FP/FN et de chaque figure reste à terminer ; ces actions seules ne constituent pas une certification complète de l'interface.

Aucune suppression supplémentaire, aucun commit/push, aucun entraînement, aucune modification SKAB/TD et aucune évaluation officielle. Le protocole full, le rapport final et SKAB restent des livrables distincts.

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
