"""Audit XML et contrôle strict du découpage de cours, sans évaluation du test."""
import hashlib
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from .runtime import load_json


def dataset_root():
    return Path(os.environ.get('NEU_ROOT', Path(__file__).resolve().parents[2] / 'donnees/NEU'))


def images(root):
    result = {}
    for path in sorted(Path(root).rglob('*')):
        if path.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}:
            if path.name in result and path.read_bytes() != result[path.name].read_bytes():
                raise ValueError(f'Images homonymes différentes : {path.name}')
            result.setdefault(path.name,path)
    return result


def annotation(xml, image):
    classes = load_json('selection.json')['classes']
    pixels = cv2.imread(str(image),cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f'Image illisible : {image}')
    h,w = pixels.shape
    tree = ET.parse(xml).getroot()
    rows = []
    for obj in tree.findall('object'):
        name = obj.findtext('name','').strip().lower().replace('-','_').replace(' ','_')
        name = 'rolled-in_scale' if name == 'rolled_in_scale' else name
        k = classes.index(name)
        box = obj.find('bndbox')
        a,b,c,d = [float(box.findtext(key)) for key in ['xmin','ymin','xmax','ymax']]
        if not np.isfinite([a,b,c,d]).all():
            raise ValueError(f'Coordonnées non finies : {xml}')
        a,b,c,d = max(0,a),max(0,b),min(w,c),min(h,d)
        if c<=a or d<=b:
            raise ValueError(f'Boîte invalide : {xml}')
        rows.append((k,a,b,c,d))
    if not rows:
        raise ValueError(f'Annotation vide : {xml}')
    if (int(tree.findtext('size/width')),int(tree.findtext('size/height'))) != (w,h):
        raise ValueError(f'Dimensions XML incohérentes : {xml}')
    return (w,h,sorted(set(rows))),len(rows)-len(set(rows))


def audit(root):
    from . import tp_neu as tp
    paths = images(root)
    if not paths:
        raise FileNotFoundError('NEU-DET absent : définir NEU_ROOT ou remplir donnees/NEU')
    # La copie des fonctions officielles conserve tri, déduplication et graine.
    tp.DONNEES = Path(root).parent
    if Path(root).name != 'NEU':
        raise ValueError('Le dossier attendu par tp.decoupage_neu doit être nommé NEU')
    actual = tp.decoupage_neu()
    splits = load_json('split.json')['splits']
    expected = {Path(x).stem:('val' if part=='validation' else part) for part,ids in splits.items() for x in ids}
    if actual != expected:
        changed = [x for x in set(actual)|set(expected) if actual.get(x)!=expected.get(x)]
        raise ValueError(f'Découpage différent du checkpoint : {len(changed)} identifiants ; exemples {changed[:10]}')
    xmls = {}
    for path in sorted(Path(root).rglob('*.xml')):
        stem = Path(ET.parse(path).getroot().findtext('filename') or path.stem).stem
        if stem in xmls and path.read_bytes()!=xmls[stem].read_bytes():
            raise ValueError(f'XML contradictoires : {stem}')
        xmls[stem]=path
    records, hashes, rows = {},{},[]
    classes = load_json('selection.json')['classes']
    for name in sum(splits.values(),[]):
        record,duplicates = annotation(xmls[Path(name).stem],paths[name])
        records[name]=record
        digest=hashlib.sha256(paths[name].read_bytes()).hexdigest()
        hashes.setdefault(digest,[]).append(name)
        labels=[r[0] for r in record[2]]
        filename_class=tp._classe_neu(paths[name])
        rows.append(dict(image=name,duplicates=duplicates,multiclass=int(len(set(labels))>1),disagreements=sum(classes[k]!=filename_class for k in labels),width=record[0],height=record[1],objects=len(labels)))
    return paths, records, rows, [v for v in hashes.values() if len(v)>1]


def rare_ids(records, seed):
    train=load_json('split.json')['splits']['train']
    chosen=load_json('selection.json')['rare_draws'][str(seed)]['chosen']
    positive={x for x in train if any(r[0]==1 for r in records[x][2])}
    if len(set(chosen))!=15 or not set(chosen)<=positive:
        raise ValueError('Sélection rare incompatible avec les XML')
    return [x for x in train if x not in positive]+chosen
