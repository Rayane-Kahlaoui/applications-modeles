from pathlib import Path
import sys,json,cv2,torch,torchvision,joblib
import numpy as np
from skimage.feature import hog,local_binary_pattern
from ensemble_boxes import weighted_boxes_fusion
from ultralytics import YOLO
DEVICE=0 if torch.cuda.is_available() else 'cpu'
def features(patch):
    p = cv2.resize(patch, (32, 32))
    lbp = local_binary_pattern(p, 8, 1, "uniform")
    hist = np.bincount(lbp.astype(int).ravel(), minlength=10) / lbp.size
    gabor = [
        cv2.filter2D(
            p.astype(np.float32), -1, cv2.getGaborKernel((9, 9), 2, a, 5, 0.5)
        ).std()
        / 255
        for a in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    ]
    return np.r_[
        hog(p, pixels_per_cell=(8, 8), cells_per_block=(2, 2)),
        hist,
        gabor,
        p.mean() / 255,
        p.std() / 255,
        patch.shape[1] / max(1, patch.shape[0]),
    ]


def proposals(im, kind):
    boxes = set()
    for kernel, threshold in (
        [(11, 5)] if kind == "local" else [(11, 5), (21, 10), (41, 13)]
    ):
        residual = cv2.absdiff(im, cv2.GaussianBlur(im, (kernel, kernel), 0))
        mask = cv2.morphologyEx(
            (residual > threshold).astype("uint8"),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        for x, y, w, h, n in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if n >= 25 and min(w, h) >= 5:
                boxes.add(tuple(map(int, (x, y, x + w, y + h))))
    if kind == "multi":
        for w, h in [
            (200, 200),
            (160, 160),
            (60, 120),
            (120, 60),
            (50, 50),
            (200, 50),
            (50, 200),
        ]:
            for x in sorted(set(range(0, 201 - w, max(16, w // 2))) | {200 - w}):
                for y in sorted(set(range(0, 201 - h, max(16, h // 2))) | {200 - h}):
                    boxes.add((x, y, x + w, y + h))
    return sorted(boxes)


def region_features(im, boxes):
    return np.stack([features(im[b:e, a:d]) for a, b, d, e in boxes])


def classical_predict(bundle, im):
    clf, reg, kind = bundle
    boxes = proposals(im, kind)
    if not boxes:
        return []
    X = region_features(im, boxes)
    logits = clf.decision_function(X)
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    rect = np.array(boxes, dtype=float)
    if reg is not None:
        rect = np.clip(rect + 200 * reg.predict(X), 0, 200)
    wh = rect[:, 2:] - rect[:, :2]
    out = []
    for j, k in enumerate(clf.classes_[:-1]):
        idx = np.where((prob[:, j] >= prob[:, -1]) & (wh.min(1) > 0))[0]
        if not len(idx):
            continue
        xywh = np.c_[rect[:, :2], wh][idx].tolist()
        keep = cv2.dnn.NMSBoxes(xywh, prob[idx, j].tolist(), 0.001, 0.4)
        for r in np.asarray(keep).reshape(-1):
            q = idx[int(r)]
            out.append([int(k), *rect[q].tolist(), float(prob[q, j])])
    return sorted(out, key=lambda a: -a[-1])[:100]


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


def infer_yolo(path, ims, size, nms=0.7, agnostic=False):
    model = YOLO(str(path))
    output = []
    for start in range(0, len(ims), 16):
        batch = ims[start : start + 16]
        for r in model.predict(
            batch,
            imgsz=size,
            conf=0.001,
            iou=nms,
            agnostic_nms=agnostic,
            max_det=100,
            device=DEVICE,
            verbose=False,
        ):
            output.append(
                [
                    [int(k), *box.tolist(), float(s)]
                    for box, k, s in zip(
                        r.boxes.xyxy.cpu().numpy(),
                        r.boxes.cls.cpu().numpy(),
                        r.boxes.conf.cpu().numpy(),
                    )
                ]
            )
    assert len(output) == len(ims)
    return output


def faster(pretrained):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    net = fasterrcnn_resnet50_fpn_v2(
        weights="DEFAULT" if pretrained else None,
        weights_backbone=None,
        min_size=320,
        max_size=320,
        box_score_thresh=0.001,
    )
    net.roi_heads.box_predictor = FastRCNNPredictor(
        net.roi_heads.box_predictor.cls_score.in_features, 7
    )
    return net.to("cuda" if torch.cuda.is_available() else "cpu")


def fr_input(im, dev):
    return torch.tensor(im[:, :, ::-1].copy(), device=dev).permute(2, 0, 1).float() / 255


@torch.inference_mode()
def fr_predict(net, ims):
    net.eval()
    out = []
    for batch in range(0, len(ims), 8):
        for r in net(
            [fr_input(im, next(net.parameters()).device) for im in ims[batch : batch + 8]]
        ):
            out.append(
                [
                    [int(k) - 1, *b, float(v)]
                    for b, k, v in zip(
                        r["boxes"].tolist(), r["labels"].tolist(), r["scores"].tolist()
                    )
                ]
            )
    return out


def fuse(groups, shape, weights=None):
    if not any(len(g) for g in groups):
        return []
    h, w = shape[:2]
    scale = np.array([w, h, w, h])
    boxes = [[np.clip(np.array(p[1:5]) / scale, 0, 1).tolist() for p in g] for g in groups]
    b, s, k = weighted_boxes_fusion(
        boxes,
        [[p[5] for p in g] for g in groups],
        [[p[0] for p in g] for g in groups],
        weights=weights,
        iou_thr=0.55,
        skip_box_thr=0.001,
    )
    return [
        [int(c), *(a * scale).tolist(), float(v)]
        for a, v, c in zip(b[:100], s[:100], k[:100])
    ]


def undo(row, operation, shape):
    k, a, b, d, e, s = row
    h, w = shape[:2]
    if operation == "h":
        a, d = w - d, w - a
    if operation == "v":
        b, e = h - e, h - b
    return [k, a, b, d, e, s]


def infer_views(spec, ims):
    base = [preprocess(im, spec["mode"]) for im in ims]
    results = []
    for op in spec.get("views", ["base"]):
        frames = [cv2.flip(im, int(op == "h")) for im in base] if op in ("h", "v") else base
        size = int(op) if op.isdigit() else spec["size"]
        raw = infer_yolo(
            spec["path"], frames, size, spec.get("nms", 0.7), spec.get("agnostic", False)
        )
        results.append(
            [[undo(p, op, im.shape) for p in rows] for rows, im in zip(raw, ims)]
        )
    if len(results) == 1:
        return results[0]
    return [fuse(group, im.shape) for group, im in zip(zip(*results), ims)]


def direct(spec, ims):
    if spec["family"] == "classical":
        clf = joblib.load(spec["path"])
        return [classical_predict(clf, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)) for im in ims]
    if spec["family"] == "fr":
        net = faster(False)
        net.load_state_dict(torch.load(spec["path"], map_location="cpu", weights_only=True))
        return fr_predict(net, ims)
    if spec["family"] == "ensemble":
        parts = [direct(child, ims) for child in spec["children"]]
        return [
            fuse(group, im.shape, spec["weights"]) for group, im in zip(zip(*parts), ims)
        ]
    return infer_views(spec, ims)


def filter_rows(pred, cut):
    return {
        x: [p for p in rows if p[-1] >= (cut[p[0]] if isinstance(cut, list) else cut)]
        for x, rows in pred.items()
    }

def resolve(spec):
    if 'path' in spec:
        spec['path']=root/spec['path']
    for child in spec.get('children',[]):
        resolve(child)

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    cfg=json.loads((root/'selection.json').read_text())
    name=sys.argv[2] if len(sys.argv)>2 else cfg['best']
    spec=cfg['models'][name]
    resolve(spec)
    im=cv2.imread(sys.argv[1])
    if im is None or im.shape[:2]!=(200,200):
        raise ValueError('Expected one NEU-DET image at 200 x 200')
    raw=direct(spec,[im])[0]
    rows=filter_rows({'x':raw},cfg['thresholds'][name]['10'])['x']
    print(json.dumps([dict(label=cfg['classes'][k],box=[x,y,r,b],score=s) for k,x,y,r,b,s in rows]))
