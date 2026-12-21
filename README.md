# Usine 4.0 — NEU-DET et SKAB

Projet d'application au deep learning, ING3 option IA, CY Tech. Enseignant : Franklin Brasa. Les noms et contributions des membres du groupe ne figurent pas dans les ressources vérifiées et ne sont pas inventés ici.

Trois problématiques : localisation des défauts de tôles NEU-DET, apprentissage avec 15 images positives du défaut rare `inclusion`, et détection d'anomalies des pompes SKAB. Les méthodes classiques sont comparées à YOLO11n et aux autoencodeurs. Les entraînements ont été réalisés sur Kaggle ; le lancement local réutilise leurs poids.

## Organisation

- `projet/neu_det.py`, `projet/skab.py` : applications Marimo en français.
- `projet/run.py` : commande commune de reproduction.
- `projet/neu/`, `projet/maintenance.py` : code réutilisable.
- `projet/notebooks/NEU_DET.ipynb`, `projet/notebooks/SKAB.ipynb` : notebooks Kaggle exécutés avec sorties.
- `projet/artefacts/neu_det/`, `projet/artefacts/skab/` : poids, configurations et résultats.
- `projet/artefacts/final_freeze.json` : choix figés avant les tests.
- `TD/` : uniquement les TD réellement complétés ; aucune copie inchangée du cours n'est présentée comme TD terminé.

## Installation et données

Python 3.12 et [uv](https://docs.astral.sh/uv/) : `uv sync --locked`.

Placer NEU-DET sans modifier ses fichiers sous `donnees/NEU/NEU-DET/`. Les CSV SKAB sont sous `donnees/SKAB/`. Un premier passage avec `--download-skab` télécharge et vérifie ceux du développement ; les exécutions suivantes fonctionnent hors connexion. Les données brutes sont ignorées par Git.

## Exécution

```sh
uv run marimo run projet/neu_det.py
uv run marimo run projet/skab.py
uv run python -m projet.run --task all
```

`--task neu` ou `--task skab` rejoue un volet. Aucun mode standard ne réentraîne un modèle. Les boutons « Lancer l'évaluation finale » sont inactifs à l'ouverture. Les résultats officiels déjà disponibles sont dans `projet/artefacts/neu_det/final_test/` et `projet/artefacts/skab_test/` ; ils ne servent pas à choisir un nouveau modèle ou seuil.

La reproduction commune locale a pris 22,53 s avec cache NEU-DET et nouvelle inférence SKAB CPU. La première inférence de sept modèles NEU-DET sur validation a pris 54,77 s. Ce ne sont pas des mesures sur une machine de l'école.

**Limites :** la comparaison SKAB de validation comporte quatre événements et l'apprentissage sain utilise un seul enregistrement. Deux images NEU-DET d'apprentissage sont identiques. Les coûts sont hypothétiques. La relecture CSV de `zshift_32` ajoute une fausse alerte sur validation, sans changement du seuil. Un accès exploratoire antérieur au test NEU-DET en V1 est documenté.

## Utilisation d'outils d'IA

Les notebooks Kaggle expérimentaux ont été conçus, développés et exécutés par l'auteur du projet. Une assistance ponctuelle d'IA a été utilisée pour résoudre des erreurs techniques. Des outils d'IA ont également contribué de façon substantielle à l'audit des artefacts, au portage Python/Marimo, à la documentation et aux contrôles automatisés. Les résultats expérimentaux proviennent des exécutions Kaggle et des calculs locaux sur les fichiers authentiques ; le groupe doit vérifier, comprendre et assumer le contenu final.
