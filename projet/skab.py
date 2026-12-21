import marimo

__generated_with = "0.25.2"
app = marimo.App(app_title="Usine 4.0 — Pompes SKAB")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    import matplotlib.pyplot as plt
    bundle = Path(__file__).resolve().parent / "artefacts/skab"
    mo.md("""
    # Surveillance des pompes avec SKAB

    On cherche à repérer une anomalie en cours à partir de huit capteurs,
    pas à prédire une panne future. L'enregistrement sain est découpé
    chronologiquement : apprentissage, arrêt anticipé, calibration et validation.
    Les autres expériences sont isolées par enregistrement, jamais par fenêtre.

    La normalisation est apprise sur le bloc sain d'apprentissage. Une fenêtre
    causale se termine à l'instant scoré et ne traverse ni changement
    d'enregistrement ni interruption de plus de deux secondes.
    """)
    return bundle, mo, pd, plt


@app.cell
def _(bundle, mo):
    mo.stop(not (bundle / "config/sha256.json").is_file(), mo.callout(
        "Export Kaggle officiel absent. L'exécution locale fournie ne reproduit pas "
        "la référence Kaggle et n'est pas affichée à sa place.", kind="warn"))
    import sys
    sys.path.insert(0, str(bundle.parents[1]))
    import maintenance as skab
    skab.verify_bundle()
    return (skab,)


@app.cell
def _(bundle, mo, pd, skab):
    def table(name):
        return pd.read_csv(bundle / "tables" / name)

    mo.vstack([
        mo.md("## Protocole et résultats sauvegardés"),
        mo.accordion({"Découpage": mo.json(skab.SPLIT)}),
        mo.ui.table(table("validation.csv")),
        mo.ui.table(table("by_record.csv")),
        mo.ui.table(table("events.csv")),
        mo.md("Le F1 ponctuel, le rappel événementiel et le délai répondent à des "
              "questions différentes. Un épisode ne compte que si un nouveau "
              "déclenchement a lieu pendant l'anomalie. Les coûts sont hypothétiques."),
    ])
    return (table,)


@app.cell
def _(mo, pd):
    from pathlib import Path as _Path
    result = _Path(__file__).resolve().parent / "artefacts/skab_test/comparison.csv"
    if result.exists():
        _table = pd.read_csv(result)
        _output = mo.vstack([mo.md("## Test officiel — paramètres figés"), mo.ui.table(_table)])
    else:
        _output = mo.md("Les résultats du test officiel ne sont pas encore disponibles dans cette copie.")
    _output
    return


@app.cell
def _(bundle, mo):
    mo.accordion({path.stem: mo.image(str(path))
                  for path in sorted((bundle / "figures").glob("*.png"))})
    return


@app.cell
def _(mo, skab, table):
    scores = table("scores.csv.gz")
    recording = mo.ui.dropdown(scores.recording.unique().tolist(), value=skab.SPLIT["validation"][0], label="Expérience")
    model = mo.ui.dropdown(list(skab.SELECTION["rules"]), value=skab.SELECTION["winner"], label="Modèle")
    mo.hstack([recording, model])
    return model, recording, scores


@app.cell
def _(mo, model, recording, scores, skab):
    sample = scores[scores.recording == recording.value].reset_index(drop=True)
    rule = skab.SELECTION["rules"][model.value]
    threshold = mo.ui.number(value=rule["threshold"], label="Seuil exploratoire")
    persistence = mo.ui.slider(1, 3, value=rule["persistence"], label="Persistance")
    mo.hstack([threshold, persistence])
    return persistence, sample, threshold


@app.cell
def _(model, pd, persistence, plt, sample, skab, threshold):
    _series = sample[model.value]
    _alarm = skab.alarms(_series, threshold.value, persistence.value)
    _t = pd.to_datetime(sample.datetime)
    _fig, _ax = plt.subplots(figsize=(11, 3))
    _ax.plot(_t, _series, label=model.value)
    _ax.axhline(threshold.value, color="orange", label="Seuil exploratoire")
    _ax.fill_between(_t, 0, 1, where=sample.anomaly.astype(bool),
                     transform=_ax.get_xaxis_transform(), alpha=.15, color="red", label="Anomalie")
    _starts = skab.rising(_alarm)
    _ax.scatter(_t[_starts], _series.to_numpy()[_starts], label="Déclenchements")
    _ax.legend()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Limites et test réservé
    Un seul enregistrement sain et quatre événements de validation, sans valve2 :
    ces résultats ne démontrent pas une fiabilité en usine. Les fausses alertes et
    les délais doivent être examinés lors d'un pilote supervisé. Le test officiel
    est réservé et ne sert ni à la sélection ni à la calibration.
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
    from pathlib import Path as _RootPath
    root = _RootPath(mo.notebook_dir()).parent
    if not (root / 'projet/artefacts/skab_test/comparison.csv').exists():
        _subprocess.run([_sys.executable, '-m', 'projet.run', '--task', 'skab',
                        '--final-skab', '--download-skab'], cwd=root, check=True)
    return


if __name__ == "__main__":
    app.run()
