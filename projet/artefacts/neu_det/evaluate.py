from pathlib import Path
import json,torch,sys
from torchmetrics.detection.mean_ap import MeanAveragePrecision
root=Path(__file__).resolve().parent
CLASS_NAMES=json.loads((root/'selection.json').read_text())['classes']
def tensors(rows, prediction=False):
    out = {
        "boxes": torch.tensor([r[1:5] for r in rows], dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor([r[0] for r in rows], dtype=torch.int64),
    }
    if prediction:
        out["scores"] = torch.tensor([r[5] for r in rows], dtype=torch.float32)
    return out

def coco(pred, ids, truth=None):
    truth = truth if truth is not None else {x: records[x][2] for x in ids}
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    metric.update([tensors(pred[x], True) for x in ids], [tensors(truth[x]) for x in ids])
    r = metric.compute()
    result = {k: float(r[k]) for k in ["map", "map_50", "map_75", "mar_100"]}
    classes = r["classes"].reshape(-1)
    ap_per_class = r["map_per_class"].reshape(-1)
    result.update(
        {f"AP_{CLASS_NAMES[int(k)]}": float(v) for k, v in zip(classes, ap_per_class)}
    )
    return result

gt=json.loads((root/'ground_truth.json').read_text())
part=sys.argv[1] if len(sys.argv)>1 else 'validation'
for name,p in json.loads((root/f'{part}_predictions.json').read_text()).items():
    print(name,coco(p,list(p),gt))
