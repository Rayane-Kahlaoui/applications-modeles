"""Accès explicite au worker d'origine ; jamais importé par le notebook."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from .runtime import ROOT, load_json
from .data import audit, rare_ids


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--pretrained',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--train',action='store_true')
    args=parser.parse_args()
    if not args.train:
        parser.error('Entraînement désactivé : ajouter --train explicitement')
    manifest=load_json('selection.json')
    spec=manifest['models'][args.model]
    if spec['family']!='yolo':
        parser.error('Ce lanceur expose uniquement le worker YOLO exporté')
    config=load_json(spec['path'].replace('.pt','_settings.json')).copy()
    paths,records,_,_=audit(args.data)
    if args.model.startswith('rare_'):
        seed=int(args.model.split('_')[1])
        assert set(config['ids'])<=set(rare_ids(records,seed))
    import hashlib
    if hashlib.sha256(args.pretrained.read_bytes()).hexdigest()!=config['initial_hash']:
        raise ValueError('Les poids initiaux doivent être les poids génériques exacts du run original')
    config['weights']=str(args.pretrained.resolve())
    args.output.mkdir(parents=True,exist_ok=True)
    settings=args.output/'settings.json'
    if settings.exists() and json.loads(settings.read_text())!=config:
        raise ValueError('Cache incompatible : utiliser un autre dossier')
    settings.write_text(json.dumps(config),encoding='utf8')
    if (args.output/'done.json').exists():
        print('Entraînement déjà sauvegardé ; aucun nouveau calcul')
        return
    split=load_json('split.json')['splits']
    env=dict(train=split['train'],val=split['validation'],records=records,images={k:str(v.resolve()) for k,v in paths.items()},classes=manifest['classes'],seed=0,smoke=False)
    environment=args.output/'environment.json'
    environment.write_text(json.dumps(env),encoding='utf8')
    subprocess.run([sys.executable,str(ROOT/'training_sources/fit.py'),str(environment.resolve()),str(args.output.resolve())],env={**os.environ,'CUDA_VISIBLE_DEVICES':args.gpu},check=True)


if __name__=='__main__':
    main()
