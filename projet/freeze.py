"""Fige les choix de développement avant toute évaluation officielle."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess

from .neu.data import audit, dataset_root, rare_ids
from .neu.runtime import ROOT as NEU, load_json, selected_model
from . import maintenance as skab


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / 'projet/artefacts/final_freeze.json'
    neu = load_json('selection.json')
    split = load_json('split.json')['splits']
    paths, records, _, hashes = audit(dataset_root())
    assert len(paths) == 1800 and len(split['test']) == 600
    assert selected_model() == 'C03' and neu['split_id'] == '074014a053d59719'
    assert all(len(rare_ids(records, seed)) == 866 for seed in (0, 42, 123))
    for path, digest in neu['weights_sha256'].items():
        assert hashlib.sha256((NEU / path).read_bytes()).hexdigest() == digest
    skab.verify_bundle()
    assert skab.SELECTION['winner'] == 'forest200_32'
    assert skab.SELECTION['neural'] == 'lstm_32'
    assert len(skab.SPLIT['reserved_test']) == 24
    assert all(not (root / 'donnees/SKAB' / x).exists() for x in skab.SPLIT['reserved_test'])
    code = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    frozen = dict(date_utc=datetime.now(timezone.utc).isoformat(), code_commit=code,
                  neu=dict(selection=neu, split=split, duplicate_hashes=hashes,
                           selected='C03', rare_selected='target2', rare_observed_best='R02'),
                  skab=dict(selection=skab.SELECTION, split=skab.SPLIT,
                            sha256=skab.config('sha256')))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf8') as stream:
        json.dump(frozen, stream, indent=2, ensure_ascii=False)
    print(destination)


if __name__ == '__main__':
    main()
