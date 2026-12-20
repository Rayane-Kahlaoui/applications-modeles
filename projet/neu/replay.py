"""Inférence CPU sur la validation uniquement, avec reprise par modèle."""
import json
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data import audit, dataset_root, rare_ids
from .runtime import load_json, table, infer, coco, counts


def main():
    start = time.perf_counter()
    output = Path('sorties/neu_validation')
    output.mkdir(parents=True, exist_ok=True)
    paths, records, rows, duplicates = audit(dataset_root())
    cfg = load_json('selection.json')
    historical = table('audit.csv')
    for row in historical.itertuples():
        assert hashlib.sha256(paths[row.image].read_bytes()).hexdigest() == row.sha, row.image
    ids = load_json('split.json')['splits']['validation']
    truth = load_json('ground_truth.json')
    for image in ids:
        assert sorted(map(tuple, truth[image])) == records[image][2], image
    selections = {str(seed): len(rare_ids(records, seed)) for seed in (0, 42, 123)}
    report = dict(images=len(paths), validation_objects=sum(len(truth[x]) for x in ids),
                  duplicate_images=duplicates, rare_training_sizes=selections,
                  **{k: sum(row[k] for row in rows) for k in ('duplicates', 'multiclass', 'disagreements')})
    (output / 'data_audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    saved = load_json('validation_predictions.json')
    reference = table('validation_metrics.csv').set_index('name')
    comparison = []
    diagnostics = []
    names = ['local', 'standard', 'texture', 'C03']
    names += [name for name in cfg['models'] if name.startswith('rare_') and name.endswith('_target2')]
    for name in names:
        cache = output / f'{name}.json'
        if cache.exists():
            payload = json.loads(cache.read_text(encoding='utf8'))
        else:
            began = time.perf_counter()
            predictions = {}
            for index, image in enumerate(ids):
                predictions[image] = infer(name, cv2.imread(str(paths[image])))
                if (index + 1) % 20 == 0:
                    print(name, index + 1, '/', len(ids), flush=True)
            payload = dict(predictions=predictions, seconds=time.perf_counter()-began)
            cache.write_text(json.dumps(payload), encoding='utf8')
        pred = payload['predictions']
        threshold = cfg['thresholds'][name]['10']
        metrics = dict(coco(pred, truth), **counts(pred, truth, threshold))
        recalculated = dict(coco(saved[name], truth), **counts(saved[name], truth, threshold))
        for key in ('map', 'map_50', 'map_75', 'precision', 'recall', 'fp', 'fn', 'cost10'):
            comparison.append(dict(model=name, metric=key, kaggle=float(reference.loc[name, key]) if key in reference else None,
                                   cached=recalculated[key], fresh=metrics[key], seconds=payload['seconds']))
        equal_counts = sum(len(pred[x]) == len(saved[name][x]) for x in ids)
        aligned = [(np.asarray(pred[x]), np.asarray(saved[name][x])) for x in ids
                   if len(pred[x]) == len(saved[name][x]) and len(pred[x])]
        coordinate_delta = max(float(np.max(np.abs(a[:, 1:5]-b[:, 1:5]))) for a,b in aligned)
        score_delta = max(float(np.max(np.abs(a[:, 5]-b[:, 5]))) for a,b in aligned)
        class_changes = sum(int(np.sum(a[:, 0] != b[:, 0])) for a,b in aligned)
        crossings = sum(int(np.sum((a[:,5] >= np.asarray(threshold)[a[:,0].astype(int)] if isinstance(threshold,list) else a[:,5]>=threshold)
                                   != (b[:,5] >= np.asarray(threshold)[b[:,0].astype(int)] if isinstance(threshold,list) else b[:,5]>=threshold)))
                        for a,b in aligned)
        diagnostics.append(dict(model=name, equal_count_images=equal_counts,
                                aligned_class_changes=class_changes, max_aligned_coordinate_delta=coordinate_delta,
                                max_aligned_score_delta=score_delta, threshold_crossings=crossings))
        pd.DataFrame(diagnostics).to_csv(output / 'prediction_differences.csv', index=False)
        print(name, metrics, 'same_detection_count_images', equal_counts, flush=True)
        pd.DataFrame(comparison).to_csv(output / 'comparison.csv', index=False)
    print('Total wall seconds:', time.perf_counter()-start, flush=True)


if __name__ == '__main__':
    main()
