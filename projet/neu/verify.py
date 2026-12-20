"""Recalcule exclusivement les prédictions de validation sauvegardées."""
import json
import hashlib
from .runtime import ROOT, load_json, table, coco, counts, selected_model


def main():
    cfg = load_json('selection.json')
    for name, expected in cfg['weights_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    assert selected_model() == cfg['best']
    truth = {'x': [[0,0,0,20,20]]}
    perfect = [0,0,0,20,20,.9]
    for rows, expected in [([perfect],1),([],0),([[1,0,0,20,20,.9]],0),([[0,25,25,30,30,.9]],0),([perfect,perfect],1)]:
        assert abs(coco({'x':rows},truth)['map']-expected)<1e-5
    assert counts({'x':[perfect,perfect]},truth,0)['fp']==1
    predictions = load_json('validation_predictions.json')
    truth = load_json('ground_truth.json')
    reference = table('validation_metrics.csv').set_index('name')
    results = []
    for name, pred in predictions.items():
        gt = {x:truth[x] for x in pred}
        actual = dict(name=name,**coco(pred,gt),**counts(pred,gt,cfg['thresholds'][name]['10']))
        for key in ['map','map_50','map_75','fp','fn','cost10']:
            assert abs(actual[key]-reference.loc[name,key])<1e-6,(name,key,actual[key],reference.loc[name,key])
        results.append(actual)
        print(name, actual['map'],actual['cost10'],flush=True)
    (ROOT/'local_verification.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    from .calibration import events, fit_rules, heldout_cost
    name=cfg['best']
    folds=load_json('folds.json')
    ids=list(predictions[name])
    held=heldout_cost(name,predictions,ids,folds,truth)
    totals=held[held.ratio=='10'].groupby('rule',sort=False)[['cost','fn','fp']].sum().sort_values(['cost','fn','fp'],kind='stable')
    exported=table('heldout_cost.csv')
    ref=exported[(exported.model==name)&(exported.ratio==10)].set_index('rule')
    for rule,row in totals.iterrows():
        assert row.cost==ref.loc[rule,'cost']
    rules=fit_rules(events(predictions[name],ids,truth))
    import numpy as np
    assert np.allclose(rules['10'][totals.index[0]],cfg['thresholds'][name]['10'],atol=1e-12)
    print('Calibration hors pli et seuils réajustés vérifiés',totals.to_dict())


if __name__ == '__main__':
    main()
