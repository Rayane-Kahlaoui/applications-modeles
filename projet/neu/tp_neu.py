# Fonctions officielles extraites sans modification de tp_utils.py (cours CY Tech).
from pathlib import Path
import numpy as np
DONNEES = Path(__file__).resolve().parents[2] / "donnees"
NEU_CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
_NEU_PREFIXES = {"cr": "crazing", "in": "inclusion", "pa": "patches", "ps": "pitted_surface",
                 "rs": "rolled-in_scale", "sc": "scratches"}


def _classe_neu(p: Path):
    nom = p.stem.lower()
    for c in NEU_CLASSES:
        if nom.startswith(c):
            return c
    return _NEU_PREFIXES.get(nom.split("_")[0])


def _neu_images():
    """Les images NEU-DET de donnees/NEU/, sans doublons, avec leur classe (indices dans NEU_CLASSES)."""
    dossier = DONNEES / "NEU"
    fichiers = sorted(p for p in dossier.rglob("*") if p.suffix.lower() in {".bmp", ".jpg", ".jpeg", ".png"})
    fichiers = [p for p in fichiers if _classe_neu(p)]
    if not fichiers:
        raise FileNotFoundError(f"Aucune image NEU trouvée dans {dossier}. Voir le README, section « Données ».")
    vus, uniques = set(), []
    for p in fichiers:  # certaines archives contiennent des doublons (train/validation)
        if p.name not in vus:
            vus.add(p.name)
            uniques.append(p)
    return uniques, [NEU_CLASSES.index(_classe_neu(p)) for p in uniques]


def _neu_parties(y, n_test_par_classe, n_val_par_classe, graine):
    """Indices de test, de validation et du reste (entraînement possible), tirés classe par classe."""
    rng = np.random.default_rng(graine)
    y_arr = np.asarray(y)
    nv = n_val_par_classe or 0
    i_te, i_va, i_reste = [], [], []
    for c in np.unique(y_arr):
        ids = rng.permutation(np.flatnonzero(y_arr == c)).tolist()
        i_te.append(ids[:n_test_par_classe])
        i_va.append(ids[n_test_par_classe:n_test_par_classe + nv])
        i_reste.append(ids[n_test_par_classe + nv:])
    return i_te, i_va, i_reste


def decoupage_neu(n_test_par_classe: int = 100, n_val_par_classe: int = 20, graine: int = 0) -> dict:
    """Découpage commun de NEU-DET, pour la classification et pour la détection.

    Renvoie un dictionnaire {nom de l'image sans extension : "train", "val" ou "test"}. Le test et la validation
    sont exactement ceux de charger_neu avec les mêmes paramètres ; toutes les autres images sont en "train"
    (charger_neu n'en prend qu'une partie, selon n_train_par_classe). À passer à voc_vers_yolo(parties=...)
    pour que le détecteur et le classifieur soient mesurés sur les mêmes images de test.
    """
    uniques, y = _neu_images()
    i_te, i_va, i_reste = _neu_parties(y, n_test_par_classe, n_val_par_classe, graine)
    parties = {}
    for nom, groupes in (("test", i_te), ("val", i_va), ("train", i_reste)):
        for r in groupes:
            for i in r:
                parties[uniques[i].stem] = nom
    return parties


