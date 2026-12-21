"""Protocole SKAB standard, porté du notebook Kaggle exécuté."""
import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, auc

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "projet/artefacts/skab"
DEVICE = "cpu"


def config(name):
    path = BUNDLE / "config" / f"{name}.json"
    if not path.is_file():
        raise SystemExit("SKAB : placer l’export Kaggle officiel dans projet/artefacts/skab.")
    return json.loads(path.read_text(encoding="utf-8"))


SPLIT = config("split")
SELECTION = config("selection")
SENSORS = SPLIT["sensors"]
WINDOWS = sorted({rule["window"] for rule in SELECTION["rules"].values()})
WARMUP = SELECTION["warmup"]
FALSE = SELECTION["cost_false"]
MISS = SELECTION["cost_miss"]
SEED = SELECTION["seed"]
EPOCHS = SELECTION["epochs_max"]


def verify_bundle():
    for name, digest in config("sha256").items():
        if hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Artefact SKAB modifié : {name}")
    board = pd.read_csv(BUNDLE / "tables/validation.csv").set_index("model")
    forest = board.loc["forest200_32"]
    # Contrôle de provenance d'après la sortie exécutée, jamais utilisé pour calculer un résultat.
    if forest["cost"] != 110 or forest["false"] != 22 or abs(forest["ap"] - 0.380) > 0.0005:
        raise ValueError("Bundle incompatible avec la sortie Kaggle officielle (Isolation Forest).")


def load_frames(root, *, download=False, final=False):
    hashes = SPLIT["sha256"]
    ids = SPLIT["reserved_test"] if final else list(hashes)
    frames = {}
    for name in ids:
        path = root / name
        if not path.exists() and download:
            with urlopen(SPLIT["source"] + name, timeout=30) as response:
                contents = response.read()
            if name in hashes and hashlib.sha256(contents).hexdigest() != hashes[name]:
                raise ValueError(f"Données SKAB différentes : {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        if name in hashes and hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Données SKAB différentes : {name}")
        frames[name] = load_record(path, name == SPLIT["normal"])
    if not final:
        normal = frames.pop(SPLIT["normal"])
        for name, (start, stop) in SPLIT["normal_ranges_half_open"].items():
            frames[name] = normal.iloc[start:stop].reset_index(drop=True)
    return frames


def load_models():
    verify_bundle()
    scaler = joblib.load(BUNDLE / SELECTION["scaler"])
    models = {}
    for name, rule in SELECTION["rules"].items():
        if rule["last_only"]:
            continue
        path = rule["path"]
        if path is None:
            models[name] = None
        elif path.endswith(".joblib"):
            models[name] = joblib.load(BUNDLE / path)
        else:
            cls = DenseAE if rule["model"] == "dense" else LSTMAE
            model = cls(rule["window"])
            model.load_state_dict(torch.load(BUNDLE / path, map_location=DEVICE, weights_only=True))
            models[name] = model.eval()
    return scaler, models


def load_record(path, healthy):
    frame = (
        pd.read_csv(path, sep=";", parse_dates=["datetime"])
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    assert not frame.datetime.isna().any() and frame.datetime.is_unique, path
    assert np.isfinite(frame[SENSORS].to_numpy(dtype=float)).all(), path
    if healthy:
        if "anomaly" in frame:
            assert frame.anomaly.eq(0).all()
        frame["anomaly"] = 0
    assert frame.anomaly.isin([0, 1]).all()
    return frame


def time_axis(df):
    sec = (df.datetime - df.datetime.iloc[0]).dt.total_seconds().to_numpy()
    gaps = np.r_[True, np.diff(sec) > 2]
    age = np.arange(len(sec)) - np.maximum.accumulate(
        np.where(gaps, np.arange(len(sec)), 0)
    )
    return sec, gaps, age


def features(x):
    return np.concatenate(
        [
            x.mean(1),
            x.std(1),
            x.min(1),
            x.max(1),
            x[:, -1],
            np.abs(np.diff(x, axis=1)).mean(1),
        ],
        axis=1,
    )


def classical_models(x):
    yield "zmax", None
    yield "zrms", None
    yield "zshift", None
    for count in ([100, 200] if PROFILE == "extended" else [200]):
        forest = IsolationForest(
            n_estimators=count, max_samples=256, random_state=SEED, n_jobs=2
        )
        yield f"forest{count}", forest.fit(features(x))
    for keep in ([90, 95, 99] if PROFILE == "extended" else [95]):
        model = PCA(n_components=keep / 100, svd_solver="full")
        yield f"pca{keep}", model.fit(x.reshape(len(x), -1))


class DenseAE(nn.Module):
    def __init__(self, size):
        super().__init__()
        d = size * len(SENSORS)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, d),
        )

    def forward(self, x):
        return self.net(x).reshape_as(x)


class LSTMAE(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.encoder = nn.LSTM(len(SENSORS), 32, batch_first=True)
        self.decoder = nn.LSTM(32, 32, batch_first=True)
        self.out = nn.Linear(32, len(SENSORS))

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        seq = h[-1].unsqueeze(1).expand(-1, x.shape[1], -1).contiguous()
        return self.out(self.decoder(seq)[0])


def train_net(cls, size, x, stop, path):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = cls(size).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=128, shuffle=True)
    hold = torch.from_numpy(stop).to(DEVICE)
    best = float("inf")
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for (batch,) in loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            loss = (model(batch) - batch).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.detach().item() * len(batch)
        model.eval()
        with torch.no_grad():
            val = (model(hold) - hold).square().mean().item()
        if not np.isfinite(val):
            raise ValueError("Perte non finie")
        log.append(dict(model=path.stem, epoch=epoch, train=loss_sum / len(x), stop=val))
        if val < best - 1e-7:
            best = val
            best_epoch = epoch
            torch.save(model.state_dict(), path)
        if epoch - best_epoch >= 6:
            break
    restored = cls(size)
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return restored.to(DEVICE).eval(), log


@torch.inference_mode()
def reconstruction(model, x):
    if isinstance(model, PCA):
        flat = x.reshape(len(x), -1)
        return model.inverse_transform(model.transform(flat)).reshape(x.shape)
    return np.concatenate(
        [model(b.to(DEVICE)).cpu().numpy() for b in torch.from_numpy(x).split(256)]
    )


def alarms(score, threshold, k):
    above = np.asarray(score) > threshold
    if k == 1:
        return above
    return (
        np.convolve(above.astype(int), np.ones(k, dtype=int), mode="full")[: len(above)]
        == k
    )


def rising(mask):
    return np.flatnonzero(mask & ~np.r_[False, mask[:-1]])


def event_ranges(y):
    return list(zip(rising(y), np.flatnonzero(y & ~np.r_[y[1:], False]) + 1))


def context(frame):
    t, gaps, age = time_axis(frame)
    y = frame.anomaly.to_numpy(bool)
    valid = age >= WARMUP
    dt = np.r_[np.diff(t), 1.0]
    dt[dt > 2] = 1.0
    return dict(t=t, y=y, valid=valid, dt=dt * valid, spans=event_ranges(y), gaps=gaps)


def measure(ctx, pred):
    t, y, valid, dt = [ctx[k] for k in ("t", "y", "valid", "dt")]
    p = pred & valid
    starts = rising(p)
    delays = []
    for a, b in ctx["spans"]:
        j = np.searchsorted(starts, a)
        delays.append(
            float(t[starts[j]] - t[a]) if j < len(starts) and starts[j] < b else np.nan
        )
    detected = int(np.isfinite(delays).sum())
    return dict(
        events=len(delays),
        missed=len(delays) - detected,
        detected=detected,
        false=len(rising(p & ~y)),
        normal_s=dt[~y].sum(),
        false_s=dt[p & ~y].sum(),
        active_s=dt[p].sum(),
        observed_s=dt.sum(),
        delays=delays,
    )


def point_metrics(y, p, s):
    tp = int((y & p).sum())
    precision = tp / max(1, p.sum())
    recall = tp / max(1, y.sum())
    both = len(np.unique(y)) == 2
    if both:
        pr, re, _ = precision_recall_curve(y, s)
    return dict(
        precision=precision,
        recall=recall,
        f1=2 * tp / max(1, p.sum() + y.sum()),
        ap=average_precision_score(y, s) if both else np.nan,
        auc_pr=auc(re, pr) if both else np.nan,
        auc_roc=roc_auc_score(y, s) if both else np.nan,
    )


def summarize(stats):
    delays = np.array([v for row in stats for v in row["delays"]])
    d = delays[np.isfinite(delays)]
    a = aggregate(stats)
    count = a["events"] or np.nan
    return dict(
        **a,
        event_recall=a["detected"] / count,
        fa_hour=a["false"] * 3600 / max(1, a["normal_s"]),
        alarm_fraction=a["active_s"] / max(1, a["observed_s"]),
        mean_s=d.mean() if len(d) else np.nan,
        median_s=np.median(d) if len(d) else np.nan,
        p90_s=np.quantile(d, 0.9) if len(d) else np.nan,
        **{f"within_{k}s": int((d <= k).sum()) / count for k in [5, 10, 30]},
    )


def windows(df, size, scaler):
    z = scaler.transform(df[SENSORS]).astype("float32")
    _, _, age = time_axis(df)
    end = np.flatnonzero(age >= size - 1)
    idx = end[:, None] + np.arange(1 - size, 1)
    assert len(end) > 0 and idx.min() >= 0 and np.array_equal(idx[:, -1], end)
    return z[idx], end


def score_frame(df, scaler, models):
    _, _, age = time_axis(df)
    score = pd.DataFrame(index=df.index)
    for size in WINDOWS:
        x, end = windows(df, size, scaler)
        for key, model in models.items():
            if not key.endswith(f"_{size}"):
                continue
            if key.startswith("zmax"):
                values = np.abs(x).max((1, 2))
            elif key.startswith("zrms"):
                values = np.sqrt((x * x).mean((1, 2)))
            elif key.startswith("zshift"):
                half = size // 2
                values = np.abs(x[:, half:].mean(1) - x[:, :half].mean(1)).max(1)
            elif key.startswith("forest"):
                values = -model.score_samples(features(x))
            else:
                error = (x - reconstruction(model, x)) ** 2
                values = error.mean((1, 2))
                if not isinstance(model, PCA):
                    score.loc[end, key + "_last"] = error[:, -1].mean(1)
            score.loc[end, key] = values
    score.loc[age < WARMUP, :] = np.nan
    assert np.isfinite(score.loc[age >= WARMUP].to_numpy()).all()
    return score


def aggregate(rows):
    totals = {
        k: sum(row[k] for row in rows)
        for k in [
            "events",
            "detected",
            "missed",
            "false",
            "normal_s",
            "false_s",
            "active_s",
            "observed_s",
        ]
    }
    delays = [d for row in rows for d in row["delays"] if np.isfinite(d)]
    totals.update(
        delay_sum=sum(delays),
        normal_alarm=totals["false_s"] / max(totals["normal_s"], 1),
        cost=FALSE * totals["false"] + MISS * totals["missed"],
    )
    return totals


def evaluate(name, ids, threshold, k, frames, scores):
    parts = []
    events = []
    stats = []
    points = []
    for r in ids:
        ctx = context(frames[r])
        v = ctx["valid"]
        s = scores[r][name].to_numpy()
        p = alarms(s, threshold, k)
        y = ctx["y"]
        z = measure(ctx, p)
        stats.append(z)
        points.append((y[v], p[v], s[v]))
        parts.append(
            dict(model=name, recording=r, **summarize([z]), **point_metrics(*points[-1]))
        )
        for (a, b), delay in zip(ctx["spans"], z["delays"]):
            events.append(
                dict(
                    model=name,
                    recording=r,
                    onset=frames[r].datetime.iloc[a],
                    end=frames[r].datetime.iloc[b - 1],
                    onset_after_gap=bool(ctx["gaps"][a]),
                    starts_during_warmup=bool(not v[a]),
                    missed=bool(np.isnan(delay)),
                    delay_s=delay,
                )
            )
    pooled = [np.concatenate(values) for values in zip(*points)]
    return (
        dict(
            model=name,
            threshold=threshold,
            persistence=k,
            **summarize(stats),
            **point_metrics(*pooled)
        ),
        parts,
        events,
    )


def replay(*, download=False, final=False):
    import time

    start = time.perf_counter()
    if final and not (ROOT / 'projet/artefacts/final_freeze.json').is_file():
        raise RuntimeError('Manifeste de gel absent')
    torch.set_num_threads(2)
    scaler, models = load_models()
    frames = load_frames(ROOT / "donnees/SKAB", download=download, final=final)
    ids = SPLIT["reserved_test" if final else "validation"]
    development = ids if final else SPLIT["calibration"] + ids
    fresh = {name: score_frame(frames[name], scaler, models) for name in development}
    out = ROOT / "sorties" / ("skab_test" if final else "skab_validation")
    out.mkdir(parents=True, exist_ok=True)
    if final:
        for recording in ids:
            pd.concat([frames[recording][['datetime', 'anomaly']], fresh[recording]], axis=1).to_csv(
                out / (recording.replace('/', '_') + '_scores.csv.gz'), index=False)
    sources = {"local": fresh}
    if not final:
        exported = pd.read_csv(BUNDLE / "tables/scores.csv.gz", parse_dates=["datetime"],
                               float_precision="round_trip")
        cached = {}
        drift = []
        for name in development:
            subset = exported[exported.recording == name].reset_index(drop=True)
            pd.testing.assert_series_equal(subset.datetime, frames[name].datetime)
            pd.testing.assert_series_equal(subset.anomaly.astype(int), frames[name].anomaly.astype(int))
            cached[name] = subset[list(SELECTION["rules"])]
            for model in cached[name]:
                a, b = cached[name][model], fresh[name][model]
                rule = SELECTION["rules"][model]
                assert a.isna().equals(b.isna()), (name, model)
                drift.append(dict(recording=name, model=model, max_score_delta=(a-b).abs().max(),
                                  changed_alerts=np.count_nonzero(
                                      alarms(a, rule["threshold"], rule["persistence"]) !=
                                      alarms(b, rule["threshold"], rule["persistence"]))))
        sources["scores sauvegardés"] = cached
        pd.DataFrame(drift).to_csv(out / "score_drift.csv", index=False)
    results, parts, events = [], [], []
    for source, scores in sources.items():
        for name, rule in SELECTION["rules"].items():
            row, records, detections = evaluate(name, ids, rule["threshold"], rule["persistence"], frames, scores)
            results.append(dict(row, source=source))
            parts.extend(dict(record, source=source) for record in records)
            events.extend(dict(event, source=source) for event in detections)
    board = pd.DataFrame(results)
    if not final:
        original = pd.read_csv(BUNDLE / "tables/validation.csv")
        reference = original.set_index("model").sort_index()
        cached_board = board[board.source == "scores sauvegardés"].set_index("model").sort_index()
        numeric = reference.select_dtypes(include="number").columns
        delta = cached_board[numeric] - reference[numeric]
        delta.to_csv(out / "cached_metric_drift.csv")
        board = pd.concat([original.assign(source="Kaggle"), board], ignore_index=True)
    board.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(parts).to_csv(out / "by_record.csv", index=False)
    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    print(f"SKAB : {time.perf_counter() - start:.2f} s — {out}")

