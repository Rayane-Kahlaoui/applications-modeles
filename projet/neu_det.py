import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Usine 4.0 — NEU-DET V3.1")


@app.cell
def _():
    import sys
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(mo.notebook_dir())))
    from neu import runtime as neu
    cfg = neu.load_json('selection.json')
    predictions = neu.load_json('validation_predictions.json')
    truth = neu.load_json('ground_truth.json')
    return cfg, mo, neu, np, pd, plt, predictions, truth


@app.cell
def _(mo):
    mo.md(r"""
    # NEU-DET — inspection des tôles
    ## 1 — Contexte et objectifs
    Nous cherchons à reconnaître **le type et la boîte** de chaque défaut : crazing,
    inclusion, patches, pitted_surface, rolled-in_scale et scratches. Les étiquettes XML
    font autorité ; le nom du fichier ne décrit pas nécessairement tous ses objets.

    Nous comparons une référence sans deep learning et YOLO11n, puis étudions la robustesse,
    le coût des erreurs et le manque d'annotations pour inclusion. Les entraînements coûteux
    ont été réalisés sur Kaggle (deux T4). Ici, nous réutilisons leurs sauvegardes.

    **Tous les résultats de ce document sont de validation. Le test reste verrouillé.**
    SKAB est un volet obligatoire séparé : ce notebook ne constitue pas le projet complet.
    """)
    return


@app.cell
def _(cfg, mo, pd):
    import importlib.metadata as metadata
    import torch
    import random
    random.seed(0)
    torch.manual_seed(0)
    _versions = []
    for _package, _original in cfg['versions'].items():
        _versions.append(dict(paquet=_package, Kaggle=_original, local=metadata.version(_package)))
    mo.vstack([mo.md('## 2 — Environnement\nMode par défaut : exploration sans entraînement, sans téléchargement de poids et sans test.'),
               mo.md(f"Matériel CUDA disponible : {torch.cuda.is_available()}. Empreinte exportée : `{cfg['fingerprint']}`."),
               mo.ui.table(pd.DataFrame(_versions))])
    return


@app.cell
def _(mo, neu):
    mo.vstack([mo.md('## 3 — Chargement et exploration\nAudit historique calculé depuis les XML. Il ne remplace pas un nouvel audit des données locales.'),
               mo.ui.table(neu.table('audit.csv')),
               mo.ui.table(neu.table('geometry.csv')),
               mo.image(str(neu.ROOT/'figures/training_conflicts.png'))])
    return


@app.cell
def _(mo, neu, pd):
    partitions = neu.load_json('split.json')['splits']
    _sets = {k:set(v) for k,v in partitions.items()}
    assert not (_sets['train'] & _sets['validation'] or _sets['train'] & _sets['test'] or _sets['validation'] & _sets['test'])
    mo.vstack([mo.md('## 4 — Découpage\nLe manifeste conserve les identifiants exacts. La vérification locale par `tp.decoupage_neu()` exige les images originales ; aucune nouvelle partition aléatoire n’est créée.'),
               mo.ui.table(pd.DataFrame([dict(partition=k,images=len(v)) for k,v in partitions.items()])),
               mo.ui.table(neu.table('near_duplicates.csv'))])
    return (partitions,)


@app.cell
def _(mo, partitions):
    from neu import data as neu_data
    dataset_images = neu_data.images(neu_data.dataset_root())
    gallery_image = mo.ui.dropdown(partitions['validation'],value=partitions['validation'][0],label='Image de validation')
    show_truth = mo.ui.checkbox(value=True,label='Annotations (vert pointillé)')
    show_predictions = mo.ui.checkbox(value=True,label='Prédictions (orange)')
    mo.vstack([mo.callout('Images locales disponibles' if dataset_images else 'NEU-DET absent : définir NEU_ROOT. Les figures historiques et les métriques restent consultables.',kind='info'),gallery_image,mo.hstack([show_truth,show_predictions])])
    return (
        dataset_images,
        gallery_image,
        neu_data,
        show_predictions,
        show_truth,
    )


@app.cell
def _(mo):
    audit_button = mo.ui.run_button(label='Vérifier les XML et le découpage officiel local')
    audit_button
    return (audit_button,)


@app.cell
def _(audit_button, mo, neu_data, pd):
    mo.stop(not audit_button.value)
    audited_paths, audited_records, audit_rows, duplicate_hashes = neu_data.audit(neu_data.dataset_root())
    for _seed in (0,42,123):
        neu_data.rare_ids(audited_records,_seed)
    mo.vstack([mo.ui.table(pd.DataFrame(audit_rows)),mo.md(f'Empreintes dupliquées : {len(duplicate_hashes)}. Appartenance exacte au découpage officiel vérifiée.')])
    return audited_paths, audited_records


@app.cell
def _(mo, partitions):
    training_image = mo.ui.dropdown(partitions['train'],value=partitions['train'][0],label='Image d’entraînement')
    training_image
    return (training_image,)


@app.cell
def _(audited_paths, audited_records, neu, training_image):
    import cv2 as train_cv
    neu.plot_boxes(train_cv.imread(str(audited_paths[training_image.value])),audited_records[training_image.value][2],[])
    return


@app.cell
def _(
    confidence,
    cost_model,
    dataset_images,
    gallery_image,
    mo,
    neu,
    predictions,
    show_predictions,
    show_truth,
    truth,
):
    mo.stop(gallery_image.value not in dataset_images)
    import cv2 as gallery_cv
    _pixels = gallery_cv.imread(str(dataset_images[gallery_image.value]))
    neu.plot_boxes(_pixels,truth[gallery_image.value] if show_truth.value else [],predictions[cost_model.value][gallery_image.value] if show_predictions.value else [],confidence.value)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 — Préparation des données
    Les objets sont lus individuellement dans les XML Pascal VOC. Les coordonnées sont
    bornées aux dimensions de l'image, les boîtes dégénérées sont rejetées et les annotations
    identiques sont dédupliquées. Les calculs utilisent des coins continus $(x_1,y_1,x_2,y_2)$,
    sans ajouter un pixel aux largeurs. YOLO reçoit les centres et dimensions normalisés :
    $x_c=(x_1+x_2)/(2W)$, $y_c=(y_1+y_2)/(2H)$, $w=(x_2-x_1)/W$, $h=(y_2-y_1)/H$.
    Les images grises sont représentées sur trois canaux pour YOLO. Le protocole sélectionné
    utilise une entrée 320 et conserve les sorties dans les coordonnées originales 200 × 200.

    ## 6 — Protocole expérimental
    $IoU=|B_p\cap B_v|/|B_p\cup B_v|$. L'AP est calculée sur les scores ordonnés,
    à IoU 0,50, 0,75 et sur les dix seuils COCO 0,50–0,95.
    Le plancher de confiance est 0,001 et la limite est 100 détections.
    Pour les erreurs opérationnelles, l'appariement est un-à-un, par classe et par score
    décroissant, à IoU ≥ 0,50. Une mauvaise classe produit un faux positif et un défaut manqué.
    $P=TP/(TP+FP)$, $R=TP/(TP+FN)$ et $F_1=2TP/(2TP+FP+FN)$.
    Les métriques AP et le rappel au seuil opérationnel répondent à deux questions différentes.
    """)
    return


@app.cell
def _(mo, neu):
    mo.vstack([mo.md('## 7 — Référence sans deep learning\nUn résidu au fond local produit un masque, puis des composantes connexes proposent des régions. HOG, LBP, filtres de Gabor et statistiques alimentent un SVM linéaire. Les variantes multiscalaires, hard negatives et raffinement sont comparées ; le modèle retenu est local, sans raffinement. Une NMS par classe élimine les doublons.'),
               mo.ui.table(neu.table('proposals.csv')),
               mo.ui.table(neu.table('proposal_ranks.csv'))])
    return


@app.cell
def _(cfg, mo, neu):
    _settings = neu.load_json(cfg['models'][cfg['best']]['path'].replace('.pt','_settings.json'))
    mo.vstack([mo.md('## 8 — YOLO11n\nLe transfert part de poids génériques, avec une tête de classification et de régression de boîtes. Les augmentations et paramètres ci-dessous proviennent du cache, pas d’une recette reconstruite a posteriori. Aucun entraînement n’est appelé à l’ouverture.'),
               mo.accordion({'Configuration sélectionnée': {k:v for k,v in _settings.items() if k != 'ids'}})])
    return


@app.cell
def _(mo, neu):
    mo.vstack([mo.md('## 9 — Comparaison des expériences\nLes essais screen_C00 à screen_C04 utilisent 40 époques ; les confirmations disponibles utilisent 100 époques. Il ne faut pas attribuer leurs différences au seul choix d’augmentation. Le budget réel ci-dessous documente les expositions et les pas d’optimisation.'),
               mo.ui.table(neu.table('experiments.csv')),
               mo.ui.table(neu.table('training_budget.csv')),
               mo.image(str(neu.ROOT/'figures/training.png'))])
    return


@app.cell
def _(mo, neu):
    selected = neu.selected_model()
    mo.vstack([mo.md(f'## 10 — Sélection\nLe recalcul des contraintes retient **{selected}**. Il faut mAP propre ≥ 0,40, bruit σ10 ≥ 0,35 et flou 5×5 ≥ 0,35, puis minimiser le coût hors pli. Un meilleur score propre seul ne suffit pas.'),
               mo.ui.table(neu.table('leaderboard.csv'))])
    return (selected,)


@app.cell
def _(mo, neu):
    mo.vstack([mo.md('## 11 — Robustesse\nCes corruptions sont synthétiques : elles ne démontrent pas la robustesse sur une ligne industrielle. Les pertes absolues sont enregistrées dans la colonne drop.'),
               mo.ui.table(neu.table('robustness.csv')),
               mo.image(str(neu.ROOT/'figures/robustness.png'))])
    return


@app.cell
def _(dataset_images, gallery_image, mo, np, plt):
    mo.stop(gallery_image.value not in dataset_images)
    import cv2 as corruption_cv
    from neu.robustness import corrupt
    _original = corruption_cv.imread(str(dataset_images[gallery_image.value]))
    _fig, _axes = plt.subplots(1,4,figsize=(12,3))
    _variants = [('Original',_original)]+[(k,corrupt(_original,k,v,np.random.default_rng(42))) for k,v in [('noise',10),('blur',5),('brightness',-.3)]]
    for _ax,(_title,_image) in zip(_axes,_variants):
        _ax.imshow(_image[...,::-1])
        _ax.set_title(_title)
        _ax.axis('off')
    _fig
    return


@app.cell
def _(mo, predictions, selected):
    cost_model = mo.ui.dropdown(list(predictions),value=selected,label='Modèle de validation')
    confidence = mo.ui.slider(0,1,step=.005,value=.1,label='Seuil global exploratoire')
    mo.vstack([mo.md('## 12 — Coût et seuils\nC = 5 FP + 50 FN. Le curseur explore la validation : il ne modifie pas les seuils figés. Les règles globale, par classe et intermédiaire ont été calibrées sur quatre plis puis mesurées sur le cinquième.'),mo.hstack([cost_model,confidence])])
    return confidence, cost_model


@app.cell
def _(confidence, cost_model, mo, neu, pd, predictions, truth):
    _pred = predictions[cost_model.value]
    _counts = neu.counts(_pred,{x:truth[x] for x in _pred},confidence.value)
    mo.vstack([mo.ui.table(pd.DataFrame([_counts])),mo.md('Les coûts exploratoires et réajustés ne sont ni des coûts hors pli ni des économies industrielles démontrées.'),
               mo.accordion({'Coûts hors pli':mo.ui.table(neu.table('heldout_cost.csv')),'Coûts réajustés sur toute la validation':mo.ui.table(neu.table('validation_cost.csv'))})])
    return


@app.cell
def _(cfg, mo, neu):
    _rare = neu.table('rare_recovery.csv')
    mo.vstack([mo.md(f"## 13 — Défauts rares\nOn conserve exactement 15 images positives inclusion selon les XML, toutes les images négatives et toutes les annotations valides des images retenues. Validation et test restent inchangés. Chaque entraînement repart de poids génériques, jamais du modèle NEU complet. Stratégie officiellement retenue : **{cfg['rare_strategy']}**. R02 est le meilleur résultat moyen observé, sans confirmation indépendante supplémentaire dans ce profil."),
               mo.ui.table(_rare),mo.ui.table(_rare.groupby('strategy').ap.agg(['count','mean','std']).reset_index()),
               mo.accordion({'Images choisies et effectifs par classe':cfg['rare_draws']}),
               mo.image(str(neu.ROOT/'figures/paired_rare.png'))])
    return


@app.cell
def _(mo, neu):
    mo.vstack([mo.md('## 14 — Analyse des erreurs\nLes faux négatifs, erreurs de classe, doublons, erreurs de localisation et détections de fond sont distingués. La couverture maximale des objets est un diagnostic : contrairement aux comptes de coût, elle peut réutiliser une même proposition.'),
               mo.ui.table(neu.table('validation_class.csv')),mo.ui.table(neu.table('object_coverage.csv')),
               mo.image(str(neu.ROOT/'figures/failures.png'))])
    return


@app.cell
def _(mo, neu, plt):
    _boot = neu.table('bootstrap.csv')
    _fig, _axes = plt.subplots(1,2,figsize=(10,3))
    for _ax,_column in zip(_axes,_boot.columns):
        _ax.hist(_boot[_column],bins=15)
        _ax.axvline(0,color='black')
        _ax.set_title(_column)
    mo.vstack([mo.md(f'## 15 — Incertitude statistique\n{len(_boot)} rééchantillonnages appariés comparent C03 à Standard. Les mêmes images sont tirées pour les deux modèles. Les intervalles contenant zéro ne permettent pas de conclure à une différence de signe établi.'),
               mo.ui.table(_boot.quantile([.025,.5,.975]).reset_index()),_fig])
    return


@app.cell
def _(cfg, mo):
    upload = mo.ui.file(filetypes=['.jpg','.png','.bmp'],multiple=False,label='Image NEU-DET 200 × 200')
    detector = mo.ui.dropdown(list(cfg['models']),value=cfg['best'],label='Détecteur')
    run_inference = mo.ui.run_button(label='Exécuter l’inférence CPU')
    inference_cut = mo.ui.slider(0,1,step=.01,value=.1,label='Seuil d’affichage')
    mo.vstack([mo.md('## 16 — Inférence réelle\nLes modèles sont chargés une fois. Le changement de seuil ne relance pas le calcul. Les poids classiques et YOLO proviennent du bundle exporté. Les images d’une autre taille sont refusées pour préserver le protocole.'),upload,detector,run_inference,inference_cut])
    return detector, inference_cut, run_inference, upload


@app.cell
def _(
    dataset_images,
    detector,
    gallery_image,
    mo,
    neu,
    np,
    run_inference,
    upload,
):
    mo.stop(not run_inference.value)
    import cv2
    mo.stop(not upload.value and gallery_image.value not in dataset_images)
    inference_image = cv2.imdecode(np.frombuffer(upload.value[0].contents,dtype=np.uint8),cv2.IMREAD_COLOR) if upload.value else cv2.imread(str(dataset_images[gallery_image.value]))
    inference_rows = neu.infer(detector.value,inference_image)
    return inference_image, inference_rows


@app.cell
def _(inference_cut, inference_image, inference_rows, mo, neu, pd):
    _rows = [r for r in inference_rows if r[5]>=inference_cut.value]
    _table = pd.DataFrame(_rows,columns=['classe','xmin','ymin','xmax','ymax','confiance'])
    _table['classe'] = _table['classe'].map(dict(enumerate(neu.load_json('selection.json')['classes'])))
    mo.vstack([neu.plot_boxes(inference_image,[],_rows),mo.ui.table(_table)])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 17 — Évaluation finale sur le jeu de test
    Le lanceur figé charge les 600 images officielles et les poids existants, puis
    sauvegarde prédictions et métriques. Le bouton ci-dessous ne démarre rien à
    l'ouverture. Les seuils restent ceux de la validation. L'accès exploratoire
    antérieur au test en V1 reste une limite historique.

    ## 18 — Conclusion
    La référence locale localise certains défauts mais ses résultats sont nettement inférieurs
    à ceux des modèles YOLO sur cette validation. Le choix C03 privilégie les contraintes
    de robustesse et le coût hors pli plutôt que le seul score propre. Les défauts rares
    restent sensibles au tirage des quinze images. La localisation stricte et les défauts
    diffus restent des limites. L'incertitude appariée ne justifie pas une affirmation de
    supériorité statistique générale. Aucune décision de déploiement ne peut être démontrée
    par ces seules corruptions synthétiques et ces hypothèses de coût.
    """)
    return


@app.cell
def _(mo):
    final_button = mo.ui.run_button(label="Lancer l'évaluation finale")
    final_button
    return (final_button,)


@app.cell
def _(final_button, mo):
    mo.stop(not final_button.value)
    import subprocess as _subprocess
    import sys as _sys
    from pathlib import Path as _Path
    root = _Path(mo.notebook_dir()).parent
    if not (root / 'projet/artefacts/neu_det/final_test/metrics.json').exists():
        _subprocess.run([_sys.executable, '-m', 'projet.neu.final_test', '--data',
                        str(root / 'donnees/NEU'), '--freeze', 'bd9664c8d3341ba2',
                        '--choices-finalized'], cwd=root, check=True)
    return


@app.cell
def _(mo, neu, pd):
    path = neu.ROOT / 'final_test/metrics.json'
    if path.exists():
        _output = mo.vstack([mo.md('### Résultats officiels de test — seuils figés'),
                   mo.ui.table(pd.DataFrame(neu.load_json('final_test/metrics.json')))])
    else:
        _output = mo.md('Les résultats du test officiel ne sont pas encore disponibles.')
    _output
    return


if __name__ == "__main__":
    app.run()
