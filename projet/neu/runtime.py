"""Lecture des artefacts, métriques et inférence sans entraînement implicite."""
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'artefacts/neu_det'


@lru_cache(maxsize=None)
def load_json(name):
    return json.loads((ROOT / name).read_text(encoding='utf8'))


def table(name):
    return pd.read_csv(ROOT / name)


def iou(box, others):
    a = np.asarray(box)
    b = np.asarray(others).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])).prod(1)
    return intersection / np.maximum(1e-9, (a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - intersection)


def counts(predictions, truth, threshold):
    tp = fp = fn = 0
    for image, targets in truth.items():
        used = set()
        for row in sorted(predictions[image], key=lambda r: -r[5]):
            k, *box, score = row
            cut = threshold[int(k)] if isinstance(threshold, list) else threshold
            if score < cut:
                continue
            overlaps = iou(box, [t[1:] for t in targets])
            candidates = [j for j, t in enumerate(targets) if t[0] == k and j not in used and overlaps[j] >= .5]
            if candidates:
                used.add(max(candidates, key=lambda j: overlaps[j]))
                tp += 1
            else:
                fp += 1
        fn += len(targets) - len(used)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn), cost10=5*fp+50*fn)


def coco(predictions, truth):
    import torch
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    def tensors(rows, prediction=False):
        result = dict(boxes=torch.tensor([r[1:5] for r in rows], dtype=torch.float32).reshape(-1,4), labels=torch.tensor([r[0] for r in rows], dtype=torch.int64))
        if prediction:
            result['scores'] = torch.tensor([r[5] for r in rows], dtype=torch.float32)
        return result
    metric = MeanAveragePrecision(box_format='xyxy', class_metrics=True)
    ids = list(truth)
    metric.update([tensors(predictions[x], True) for x in ids], [tensors(truth[x]) for x in ids])
    result = metric.compute()
    out = {k: float(result[k]) for k in ['map','map_50','map_75','mar_100']}
    classes = load_json('selection.json')['classes']
    out.update({f'AP_{classes[int(k)]}': float(v) for k,v in zip(result['classes'].reshape(-1),result['map_per_class'].reshape(-1))})
    return out


def selected_model():
    frame = table('leaderboard.csv')
    eligible = frame[(frame.clean >= .40) & (frame.noise >= .35) & (frame.blur >= .35)]
    if eligible.empty:
        raise ValueError('Aucun modèle ne satisfait les contraintes enregistrées')
    selected = eligible.sort_values('cost').iloc[0]['name']
    if selected != load_json('selection.json')['best']:
        raise ValueError('La sélection recalculée diffère du manifeste')
    return selected


@lru_cache(maxsize=1)
def predictor():
    spec = importlib.util.spec_from_file_location('neu_export_predict', ROOT / 'predict.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=32)
def model(name):
    import joblib
    from ultralytics import YOLO
    spec = load_json('selection.json')['models'][name]
    path = ROOT / spec['path']
    if not path.is_file():
        raise FileNotFoundError(path)
    if spec['family'] == 'classical':
        return joblib.load(path)
    detector = YOLO(str(path))
    if list(detector.names.values()) != load_json('selection.json')['classes']:
        raise ValueError('Ordre des classes incompatible')
    return detector


def infer(name, image):
    import cv2
    spec = load_json('selection.json')['models'][name]
    if image.shape[:2] != (200,200):
        raise ValueError('Le protocole exporté attend une image 200 × 200 ; aucun redimensionnement silencieux.')
    if spec['family'] == 'classical':
        return predictor().classical_predict(model(name), cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    prepared = predictor().preprocess(image, spec['mode'])
    result = model(name).predict(prepared,imgsz=spec['size'],conf=.001,iou=spec.get('nms',.7),max_det=100,device='cpu',verbose=False)[0]
    return [[int(k),*b,float(s)] for b,k,s in zip(result.boxes.xyxy.tolist(),result.boxes.cls.tolist(),result.boxes.conf.tolist())]


def plot_boxes(image, truth, predictions, threshold=0):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6,6))
    ax.imshow(image[...,::-1])
    classes = load_json('selection.json')['classes']
    for rows,color,style in [(truth,'lime','--'),(predictions,'orange','-')]:
        for row in rows:
            if len(row)>5 and row[5]<threshold:
                continue
            k,a,b,c,d = row[:5]
            ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,color=color,linestyle=style))
            ax.text(a,b,classes[int(k)] + (f' {row[5]:.2f}' if len(row)>5 else ''),color=color,fontsize=8)
    ax.axis('off')
    return fig
