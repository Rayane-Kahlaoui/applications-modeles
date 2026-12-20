# NEU-DET V3.1 — migration Marimo

Ce volet traite la détection sur tôles et les défauts rares. SKAB reste un volet obligatoire séparé. Les fichiers préexistants ne sont pas remplacés.

## Installation et ouverture

Depuis la racine du dépôt, sur Windows ou Linux :

```sh
uv sync --locked
uv run marimo edit projet/neu_det.py
uv run marimo run projet/neu_det.py
```

L'environnement uv est distinct de l'ancien environnement décrit par requirements.txt. Les versions scikit-learn, scikit-image, Ultralytics et TorchMetrics sont alignées sur les exports. PyTorch utilise une distribution CPU locale, différente du build CUDA Kaggle. Le verrou uv enregistre les versions réellement installées. Aucun paquet ni poids n'est téléchargé par le notebook après installation.

## Artefacts et provenance

`artefacts/neu_det/selection.json` décrit les 21 modèles retenus dans le bundle de validation, leurs seuils, l'ordre des classes et les empreintes des poids. `registry.json` en est l'index lisible. `inventory.json` inventorie les 549 fichiers des archives externe et imbriquée, avec taille et SHA256. Tous les membres sont lus pour vérifier leur CRC ; les poids sont comparés aux SHA256 exportés. L'archive originale reste intacte.

Poids principaux :

- C03 : `artefacts/neu_det/6f56d90fe8c8fa2a97c3.pt`.
- Standard : `artefacts/neu_det/569be6025954ad50d309.pt`.
- Classique local : `artefacts/neu_det/a55273d3caa3bfa26c5b.joblib`.

Les métadonnées des autres entraînements sont conservées dans `experiment_metadata/`, sans recopier leurs checkpoints et datasets temporaires. Les résultats CSV et figures historiques conservent les expériences non retenues. Les scripts exportés sont conservés sans modification comme provenance ; l'application utilise les adaptateurs de `neu/`.

Pour reconstruire les artefacts à partir de l'archive originale :

```sh
uv run python projet/prepare_neu.py "chemin/vers/results_v31.zip"
```

Le script refuse les chemins dangereux et le remplacement d'un fichier différent.

## Validation sans images, sans entraînement

```sh
uv run python -m projet.neu.verify
uv run marimo check projet/neu_det.py
uv run marimo export html projet/neu_det.py -o projet/neu_det_validation.html
```

`local_verification.json` contient les résultats recalculés, comparés aux métriques exportées à 10⁻⁶. Les tests fonctionnels couvrent prédictions parfaites, vides, classes incorrectes, localisation incorrecte, doublons et AP mono-classe. La calibration hors pli et les seuils C03 sont également recalculés.

## Données locales

Placer le dataset original dans `donnees/NEU/`, ou définir `NEU_ROOT` vers un dossier nommé `NEU`. Les sous-dossiers internes sont conservés. Ne pas réordonner les fichiers pour forcer un accord : l'ordre des chemins intervient dans le découpage officiel.

Le bouton d'audit appelle une copie documentée des fonctions officielles de `tp_utils.py`, sans changement de leur logique. Il compare chaque identifiant au manifeste avant de permettre l'audit XML et vérifie les sélections rares à partir des objets. Le visualiseur utilise uniquement les images de validation pour les prédictions sauvegardées. Une galerie d'entraînement est disponible après audit.

**Limite actuelle :** le jeu original n'a pas été trouvé dans les dossiers examinés. L'identité exacte du découpage, les comptes XML, la concordance des images et l'inférence sur images NEU réelles ne sont pas encore vérifiés localement. Un test technique sur image synthétique ne constitue pas cette vérification.

## Entraînement optionnel — non exécuté pendant la migration

Le worker original est préservé dans `artefacts/neu_det/training_sources/fit.py`. Le lanceur exige un fichier de poids génériques dont le SHA256 correspond à l'initialisation historique : pas de téléchargement implicite, pas de réutilisation d'un modèle NEU complet pour les rares.

```sh
uv run python -m projet.neu.training --model C03 --data donnees/NEU --pretrained chemin/yolo11n.pt --output cache/replay_C03 --gpu 0 --train
```

Il faut un environnement PyTorch CUDA adapté pour ce mode ; l'environnement uv par défaut est CPU. Deux commandes avec dossiers distincts et `--gpu 0` / `--gpu 1` peuvent s'exécuter simultanément. Un cache terminé compatible est réutilisé. `neu/classical.py` conserve la fonction d'apprentissage classique, avec hard negative mining et raffinement optionnel, sans appel automatique.

## Test final — ne pas lancer pendant la migration

Le profil focused n'a pas réalisé les confirmations full. Le responsable doit statuer sur cette limite et finaliser les choix avant la commande suivante :

```sh
uv run python -m projet.neu.final_test --data donnees/NEU --freeze bd9664c8d3341ba2 --choices-finalized
```

Le lanceur vérifie le découpage exact, les poids et la partition de 600 images ; il évalue uniquement local, Standard et le modèle sélectionné, sans recalibrer. Le verrou et les prédictions sont enregistrés dans `artefacts/neu_det/final_test/`. Un résultat existant est réutilisé, et une configuration incompatible est refusée. Ne pas effacer ce verrou pour recommencer une sélection. Les résultats restent distincts de la validation. L'accès exploratoire au test en V1 doit être signalé dans le rapport.

## État du rendu

Le notebook ne produit pas le rapport final de dix pages ni le volet SKAB. Les performances affichées sont celles de la validation. Les coûts sont hypothétiques et ne représentent pas des économies démontrées en usine. Les figures proviennent des calculs sauvegardés ; aucune valeur de référence n'est substituée à une mesure.
