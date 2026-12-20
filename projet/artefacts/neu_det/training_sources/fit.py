from pathlib import Path
import cv2,json,sys,hashlib,time,shutil,os,torch
import numpy as np
from collections import Counter
from ultralytics import YOLO
cv2.setNumThreads(1)
torch.set_num_threads(1)
DEVICE=0
def native(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(type(o).__name__)


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, default=native, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preprocess(im, mode):
    if mode == "raw":
        return im
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    if mode == "pseudo":
        edge = cv2.convertScaleAbs(np.hypot(*np.gradient(g.astype(float))) * 3)
        return cv2.merge([edge, enhanced, g])
    if mode == "bilateral":
        enhanced = cv2.bilateralFilter(g, 7, 30, 30)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def corrupt(im, kind, v, rng):
    f = im.astype(float)
    if kind == "noise":
        f += rng.normal(0, v, (*im.shape[:2], 1))
    elif kind == "blur":
        return cv2.GaussianBlur(im, (int(v), int(v)), 0)
    elif kind == "brightness":
        f *= 1 + v
    elif kind == "contrast":
        f = (f - 127.5) * (1 - v) + 127.5
    return np.clip(f, 0, 255).astype("uint8")


def variants(ids, policy, rng):
    for x in ids:
        im = cv2.imread(str(images[x]))
        boxes = records[x][2]
        yield im, boxes
        labels = {b[0] for b in boxes}
        if policy in ("noise", "blur", "mixed") and rng.random() < 0.45:
            op = rng.choice(["noise", "blur"]) if policy == "mixed" else policy
            value = rng.uniform(2, 12) if op == "noise" else rng.choice([3, 5])
            yield corrupt(im, op, value, rng), boxes
        if policy == "hard" and labels.intersection([0, 4]):
            yield preprocess(im, "clahe"), boxes
        if policy == "target2" and rare_id in labels:
            for _ in range(int(policy[-1]) - 1):
                aug = corrupt(im, "contrast", rng.uniform(-0.25, 0.25), rng)
                yield corrupt(aug, "noise", rng.uniform(1, 6), rng), boxes


def materialize(root, ids, mode, policy):
    assert set(ids) <= set(TRAIN)
    for part, source in [
        ("train", variants(ids, policy, np.random.default_rng(SEED))),
        ("val", variants(VAL, "plain", np.random.default_rng(SEED))),
    ]:
        for sub in ["images", "labels"]:
            (root / sub / part).mkdir(parents=True, exist_ok=True)
        for j, (im, boxes) in enumerate(source):
            assert im.shape[:2] == (200, 200)
            path = root / "images" / part / f"{j:05}.png"
            assert cv2.imwrite(str(path), preprocess(im, mode))
            lines = [
                f"{k} {(a+d)/400:.8f} {(b+e)/400:.8f} {(d-a)/200:.8f} {(e-b)/200:.8f}"
                for k, a, b, d, e in boxes
            ]
            (root / "labels" / part / f"{j:05}.txt").write_text("\n".join(lines))
    cfg = root / "data.yaml"
    write_json(
        cfg,
        dict(
            path=root.resolve(), train="images/train", val="images/val", names=CLASS_NAMES
        ),
    )
    return cfg


def epoch_indices(ids, policy, seed, epoch):
    hard = np.array([any(b[0] in (0, 4) for b in records[x][2]) for x in ids])
    if policy in {"C01", "C02", "C04", "C05"}:
        weights = 1 + hard.astype(float)
        rng = np.random.default_rng([seed, epoch, 31])
        return rng.choice(len(ids), len(ids), replace=True, p=weights / weights.sum())
    return np.arange(len(ids))


def transform_slot(im, x, slot, cfg, epoch):
    policy = cfg["policy"]
    rng = np.random.default_rng([cfg["seed"], epoch, slot, 7])
    if policy.startswith("R") and slot >= len(cfg["ids"]) - 15:
        assert any(b[0] == rare_id for b in records[x][2])
        contrast, sigma = rng.uniform(-0.25, 0.25), rng.uniform(1, 6)
        if policy != "Rnoise":
            im = corrupt(im, "contrast", contrast, rng)
        if policy != "Rcontrast":
            im = corrupt(im, "noise", sigma, rng)
        return im
    if (
        policy in {"C02", "C04"}
        and rng.random() < 0.5
        and any(b[0] in (0, 4) for b in records[x][2])
    ):
        im = preprocess(im, "clahe")
    rng = np.random.default_rng([cfg["seed"], epoch, slot, 11])
    if policy in {"C03", "C04", "C05"} and rng.random() < 0.3:
        if rng.random() < 0.5:
            return corrupt(im, "noise", rng.uniform(2, 12), rng)
        return corrupt(im, "blur", rng.choice([3, 5]), rng)
    return im


def install_slots(trainer, cfg, folder):
    ds = trainer.train_loader.dataset
    ids = cfg["ids"]
    assert len(ds) == len(ids) and trainer.train_loader.num_workers == 0
    assert [int(Path(f).stem) for f in ds.im_files] == list(range(len(ids)))
    if not hasattr(ds, "original_fetch"):
        ds.original_fetch = ds.get_image_and_label
    epoch = int(trainer.epoch)
    draw = epoch_indices(ids, cfg["policy"], cfg["seed"], epoch)
    counts = Counter(CLASS_NAMES[b[0]] for j in draw for b in records[ids[j]][2])
    with (folder / "slots.jsonl").open("a") as out:
        out.write(
            json.dumps(dict(epoch=epoch, ids=[ids[j] for j in draw], counts=counts)) + "\n"
        )

    def fetch(index, *args, **kwargs):
        slot = int(index)
        j = int(draw[slot])
        row = ds.original_fetch(j, *args, **kwargs)
        if cfg["policy"].startswith("R") and slot >= len(ids) - 15:
            im = transform_slot(cv2.imread(row["im_file"]), ids[j], slot, cfg, epoch)
            row["img"] = cv2.resize(
                im, row["img"].shape[1::-1], interpolation=cv2.INTER_LINEAR
            )
        else:
            row["img"] = transform_slot(row["img"].copy(), ids[j], slot, cfg, epoch)
        return row

    ds.get_image_and_label = fetch


def audit_epoch(trainer, folder, start):
    ds = trainer.train_loader.dataset
    if trainer.epoch == 0:
        slots = list(range(min(12, len(ds)))) + list(range(max(0, len(ds) - 16), len(ds)))
        pairs = []
        for i in slots:
            row = ds.get_image_and_label(i)
            raw = cv2.imread(row["im_file"])
            img = row["img"]
            raw = cv2.resize(raw, (img.shape[1], img.shape[0]))
            pairs.append(cv2.resize(np.hstack([raw, img]), (200, 100)))
        cv2.imwrite(str(folder / "preview.jpg"), np.vstack(pairs))
    line = dict(
        epoch=trainer.epoch + 1,
        slots=len(ds),
        steps=trainer.observed_steps,
        seconds=time.perf_counter() - start,
    )
    with (folder / "budget.jsonl").open("a") as out:
        out.write(json.dumps(line) + "\n")


def monitor(trainer):
    trainer.observed_steps = 0

    def count(*args):
        trainer.observed_steps += 1

    trainer.optimizer.register_step_post_hook(count)


def fit_yolo(folder, ids, cfg):
    job = folder / "fit"
    root = folder / "dataset"
    for sub in [root, job]:
        if sub.exists():
            shutil.rmtree(sub)
    (folder / "slots.jsonl").unlink(missing_ok=True)
    (folder / "budget.jsonl").unlink(missing_ok=True)
    online = cfg["policy"].startswith(("C", "R"))
    data = materialize(root, ids, cfg["mode"], "plain" if online else cfg["policy"])
    args = dict(
        mosaic=0.5,
        degrees=8,
        translate=0.08,
        scale=0.25,
        fliplr=0.5,
        hsv_h=0,
        hsv_s=0,
        hsv_v=0.2,
    )
    args.update(cfg["options"])
    net = YOLO(cfg["weights"])
    if cfg["weights"].endswith(".yaml") and not SMOKE:
        net.load("yolo11n.pt")
        assert net.model.stride.tolist() == [4, 8, 16, 32]
    start = time.perf_counter()
    net.add_callback("on_train_start", monitor)
    if online:
        net.add_callback("on_train_epoch_start", lambda t: install_slots(t, cfg, folder))
    net.add_callback("on_train_epoch_end", lambda t: audit_epoch(t, folder, start))
    net.train(
        data=str(data),
        epochs=cfg["epochs"],
        imgsz=cfg["size"],
        batch=BATCH,
        workers=0 if online or SMOKE else 1,
        device=DEVICE,
        seed=cfg["seed"],
        patience=0 if online or cfg["fixed"] else 20,
        project=str(folder.resolve()),
        name="fit",
        exist_ok=True,
        plots=False,
        verbose=False,
        amp=not SMOKE,
        **args
    )
    shutil.copy2(job / "weights/best.pt", folder / "best.pt")
    shutil.copy2(job / "results.csv", folder / "history.csv")
    write_json(folder / "done.json", dict(sha=file_hash(folder / "best.pt")))
    shutil.rmtree(root)
    shutil.rmtree(job)


if __name__=="__main__":
    assert torch.cuda.device_count()==1, "Worker must see exactly one GPU"
    torch.cuda.set_device(0)
    print("Physical GPU",os.environ["CUDA_VISIBLE_DEVICES"],torch.cuda.get_device_name(0),flush=True)
    env=json.loads(Path(sys.argv[1]).read_text())
    folder=Path(sys.argv[2])
    cfg=json.loads((folder/"settings.json").read_text())
    TRAIN,VAL=env["train"],env["val"]
    records,images=env["records"],env["images"]
    CLASS_NAMES=env["classes"]
    SEED,SMOKE,BATCH=env["seed"],env["smoke"],cfg["batch"]
    rare_id=CLASS_NAMES.index("inclusion")
    assert set(cfg["ids"])<=set(TRAIN) and not set(TRAIN).intersection(VAL)
    if not SMOKE:
        assert file_hash(cfg["weights"])==cfg["initial_hash"]
    fit_yolo(folder,cfg["ids"],cfg)
