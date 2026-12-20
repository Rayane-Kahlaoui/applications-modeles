"""Calibration originale V3.1, paramètres explicites ; aucun entraînement."""

import numpy as np

import pandas as pd

from .runtime import iou

def events(pred, ids, gt):
    rows = []
    for x in ids:
        targets = gt[x]
        used = set()
        for k, a, b, d, e, s in sorted(pred[x], key=lambda p: -p[-1]):
            overlaps = iou([a, b, d, e], [t[1:] for t in targets])
            same = [j for j, t in enumerate(targets) if t[0] == k]
            eligible = [j for j in same if j not in used and overlaps[j] >= 0.5]
            j = int(overlaps.argmax()) if len(targets) else None
            if eligible:
                j = max(eligible, key=lambda j: overlaps[j])
                used.add(j)
                kind = "TP"
            elif any(overlaps[t] >= 0.5 for t in same):
                kind = "duplicate"
            elif j is None or overlaps[j] < 0.1:
                kind = "background"
            elif overlaps[j] >= 0.5:
                kind = "classification"
            elif targets[j][0] == k:
                kind = "localization"
            else:
                kind = "both"
            rows.append(
                (
                    x,
                    k,
                    s,
                    kind,
                    overlaps[j] if j is not None else 0,
                    targets[j][0] if j is not None else 6,
                    a,
                    b,
                    d,
                    e,
                )
            )
        for j, (k, *box) in enumerate(targets):
            if j not in used:
                rows.append((x, k, -1, "FN", 0, k, *box))
    return pd.DataFrame(
        rows, columns="image label score kind iou actual x1 y1 x2 y2".split()
    )

def curve(ev):
    support = int(ev.kind.isin(["TP", "FN"]).sum())
    p = ev[ev.score >= 0].sort_values("score", ascending=False, kind="stable")
    tp = (p.kind == "TP").cumsum().to_numpy()
    t = pd.DataFrame(
        dict(
            threshold=p.score.to_numpy(),
            tp=tp,
            fp=np.arange(1, len(p) + 1) - tp,
            fn=support - tp,
        )
    )
    t = t.drop_duplicates("threshold", keep="last")
    t.loc[-1] = [1.00001, 0, 0, support]
    t = t.sort_values("threshold").reset_index(drop=True)
    t["precision"] = t.tp / (t.tp + t.fp).clip(lower=1)
    t["recall"] = t.tp / max(1, support)
    t["f1"] = 2 * t.tp / (2 * t.tp + t.fp + t.fn).clip(lower=1)
    for ratio in [1, 5, 10, 20]:
        t[f"cost_{ratio}"] = 5 * (t.fp + ratio * t.fn)
    return t

def fit_rules(ev):
    tables = [curve(ev)] + [curve(ev[ev.label == k]) for k in range(6)]
    rules = {}
    for ratio in (5, 10, 20):
        cuts = []
        for t in tables:
            if cuts and t.fn.max() == 0:
                cuts.append(cuts[0])
            else:
                cuts.append(
                    float(t.sort_values([f"cost_{ratio}", "fn", "fp"]).iloc[0].threshold)
                )
        rules[str(ratio)] = {
            "global": cuts[0],
            "class": cuts[1:],
            "half": [(c + cuts[0]) / 2 for c in cuts[1:]],
        }
    return rules

def heldout_cost(name, predictions, VAL, fold_id, gt):
    ev = events(predictions[name], VAL, gt)
    rows = []
    for f in sorted(set(fold_id.values())):
        held = ev.image.map(fold_id) == f
        rules = fit_rules(ev[~held])
        ids = [x for x in VAL if fold_id[x] == f]
        part = ev[held]
        for ratio, choices in rules.items():
            for rule, cut in choices.items():
                lim = np.asarray(cut if isinstance(cut, list) else [cut] * 6)
                accepted = part.score.to_numpy() >= lim[part.label.to_numpy(dtype=int)]
                hit = part.kind.eq("TP").to_numpy()
                miss = part.kind.eq("FN").to_numpy() | (hit & ~accepted)
                false = accepted & ~hit
                counts = pd.DataFrame(
                    dict(
                        image=part.image,
                        fp=false.astype(int),
                        fn=miss.astype(int),
                        tp=(accepted & hit).astype(int),
                    )
                )
                counts = counts.groupby("image").sum().reindex(ids, fill_value=0)
                counts["cost"] = 5 * (counts.fp + int(ratio) * counts.fn)
                rows.append(
                    counts.reset_index().assign(model=name, fold=f, ratio=ratio, rule=rule)
                )
    return pd.concat(rows, ignore_index=True)