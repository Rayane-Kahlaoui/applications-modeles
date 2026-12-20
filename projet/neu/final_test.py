"""Évaluation finale explicite, distincte de toute calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
from .runtime import ROOT, load_json, infer, coco, counts, selected_model
from .data import audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--freeze',required=True,help='Empreinte de validation confirmée par le responsable')
    parser.add_argument('--choices-finalized',action='store_true',help='Confirme explicitement la fin des choix expérimentaux')
    parser.add_argument('--output',type=Path,default=ROOT/'final_test')
    args=parser.parse_args()
    cfg=load_json('selection.json')
    if not args.choices_finalized or args.freeze!=cfg['fingerprint']:
        parser.error('Choix non finalisés ou empreinte incorrecte. Ne pas utiliser le test pour sélectionner.')
    paths,records,_,_=audit(args.data)
    ids=load_json('split.json')['splits']['test']
    assert len(ids)==600
    names=list(dict.fromkeys(['local','standard',selected_model()]))
    frozen=dict(fingerprint=args.freeze,models={n:cfg['models'][n] for n in names},thresholds={n:cfg['thresholds'][n]['10'] for n in names},ids=ids)
    for spec in frozen['models'].values():
        assert hashlib.sha256((ROOT/spec['path']).read_bytes()).hexdigest()==cfg['weights_sha256'][spec['path']]
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'lock.json'
    if lock.exists():
        if json.loads(lock.read_text())!=frozen:
            raise RuntimeError('Le test a déjà été ouvert avec une autre configuration')
    else:
        with lock.open('x',encoding='utf8') as stream:
            json.dump(frozen,stream,indent=2)
    gt={x:records[x][2] for x in ids}
    reports=[]
    for name in names:
        path=args.output/f'{name}_predictions.json'
        if path.exists():
            pred=json.loads(path.read_text())
        else:
            pred={x:infer(name,cv2.imread(str(paths[x]))) for x in ids}
            path.write_text(json.dumps(pred),encoding='utf8')
        assert set(pred)==set(ids)
        reports.append(dict(name=name,**coco(pred,gt),**counts(pred,gt,frozen['thresholds'][name])))
    (args.output/'metrics.json').write_text(json.dumps(reports,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
