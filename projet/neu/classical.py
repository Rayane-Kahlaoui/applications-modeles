"""Apprentissage classique original, sans lancement automatique."""

import numpy as np

import cv2

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.svm import LinearSVC

from sklearn.linear_model import Ridge

from .runtime import predictor, iou

from tqdm import tqdm

def examples(x, kind, paths, records):
    im = cv2.imread(str(paths[x]), cv2.IMREAD_GRAYSCALE)
    gt = records[x][2]
    truth = [tuple(map(int, g[1:])) for g in gt]
    for box in truth + predictor().proposals(im, kind):
        ov = iou(box, truth)
        j = int(ov.argmax())
        a, b, d, e = box
        fraction = max(
            max(0, min(d, r) - max(a, l)) * max(0, min(e, v) - max(b, t))
            for l, t, r, v in truth
        ) / ((d - a) * (e - b))
        if ov[j] >= 0.5:
            label = gt[j][0]
        elif fraction < 0.1 and ov[j] < 0.1:
            label = 6
        else:
            continue
        yield predictor().features(im[b:e, a:d]), label, (np.array(truth[j]) - box) / 200

def classical_fit(ids, kind, rounds, refine, paths, records, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for x in tqdm(ids, desc=kind, leave=False):
        for feat, label, delta in examples(x, kind, paths, records):
            if label == 6:
                neg.append(feat)
            else:
                pos.append((feat, label, delta))
    X, y, offset = map(np.array, zip(*pos))
    if not neg:
        raise ValueError("No valid background regions. Inspect training proposals.")
    neg = np.array(neg)
    picked = rng.permutation(len(neg))[: min(len(neg), len(X))]
    for step in range(rounds + 1):
        model = make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=1, class_weight="balanced", max_iter=20000, random_state=0, dual="auto"
            ),
        )
        model.fit(np.vstack([X, neg[picked]]), np.r_[y, np.full(len(picked), 6)])
        if step == rounds:
            break
        scores = model.decision_function(neg)
        margin = scores[:, :-1].max(1) - scores[:, -1]
        margin[picked] = -np.inf
        extra = np.where(margin > 0)[0]
        picked = np.r_[picked, extra[np.argsort(-margin[extra])[: len(X) // 2]]]
    reg = (
        make_pipeline(StandardScaler(), Ridge(alpha=50)).fit(X, offset) if refine else None
    )
    return model, reg, kind