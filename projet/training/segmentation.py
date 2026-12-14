"""Train and evaluate a multilabel Severstal mask segmenter on fixed splits."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

import cv2
import mlflow
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from threadpoolctl import threadpool_limits

from projet.mlops.tracking import start_run
from projet.preprocessing.severstal import SeverstalDataset, resize_aligned
from projet.timing import benchmark_inference


# 1600x256 -> 1024x160 keeps more small-defect pixels than the old 512x96
# baseline while preserving the source aspect ratio.
SIZE = (1024, 160)
MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)


def prepare_image(image):
    """Resize the complete strip and apply ImageNet channel normalization."""
    resized = resize_aligned(image, np.zeros((1, *image.shape), dtype=np.uint8), SIZE)[0]
    tensor = torch.from_numpy(resized.copy()).float().unsqueeze(0).repeat(3, 1, 1) / 255
    return (tensor - MEAN) / STD


class SegmentationSamples(Dataset):
    def __init__(self, dataset, indices, seed):
        self.dataset, self.indices, self.seed, self.epoch = dataset, indices, seed, 0
        self.positive_images = np.zeros(4, dtype=np.int64)
        self.lost_positive_images = np.zeros(4, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = int(self.indices[index])
        sample = self.dataset[source_index]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, source_index]))
        image, masks = sample["image"], sample["masks"]
        if rng.random() < 0.5:
            image, masks = np.flip(image, axis=1), np.flip(masks, axis=2)
        image = np.clip(image.astype(np.float32) * rng.uniform(0.9, 1.1), 0, 255).astype(np.uint8)
        _, target = resize_aligned(image, masks, SIZE)
        if self.epoch == 0:
            original_positive = masks.any(axis=(1, 2))
            resized_positive = target.any(axis=(1, 2))
            self.positive_images += original_positive
            self.lost_positive_images += original_positive & ~resized_positive
        return prepare_image(image), torch.from_numpy(target.copy()).float()


def build_model(weights=None):
    model = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=4)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        backbone = {key.removeprefix("features."): value for key, value in state.items()
                    if key.startswith("features.")}
        model.backbone.load_state_dict(backbone, strict=True)
    return model


def evaluate(model, dataset, ids, thresholds, prediction_archive=None, device="cpu"):
    """Aggregate pixel and image alerts against full-resolution original masks."""
    lookup = {image_id: index for index, image_id in enumerate(dataset.ids)}
    counts = {float(t): np.zeros((4, 3), dtype=np.int64) for t in thresholds}
    alerts = {float(t): np.zeros(4, dtype=np.int64) for t in thresholds}
    model.eval()
    archive_context = zipfile.ZipFile(prediction_archive, "w", compression=zipfile.ZIP_STORED) if prediction_archive else nullcontext()
    with torch.inference_mode(), archive_context as archive:
        for number, image_id in enumerate(ids, 1):
            sample = dataset[lookup[image_id]]
            logits = model(prepare_image(sample["image"]).unsqueeze(0).to(device))["out"]
            scores = torch.sigmoid(logits)[0].cpu().numpy()
            height, width = sample["image"].shape
            scores = np.stack([cv2.resize(score, (width, height), interpolation=cv2.INTER_LINEAR)
                               for score in scores])
            truth = sample["masks"].astype(bool)
            positive = bool(truth.any())
            for threshold in thresholds:
                predicted = scores >= threshold
                if archive is not None:
                    channels = np.moveaxis(predicted.astype(np.uint8) * 255, 0, -1)
                    success, encoded = cv2.imencode(".png", channels)
                    if not success:
                        raise ValueError(f"Cannot encode prediction for {image_id}")
                    archive.writestr(f"{Path(image_id).stem}.png", encoded.tobytes())
                row = counts[float(threshold)]
                for class_id in range(4):
                    actual, prediction = truth[class_id], predicted[class_id]
                    row[class_id] += [np.count_nonzero(actual & prediction),
                                      np.count_nonzero(~actual & prediction),
                                      np.count_nonzero(actual & ~prediction)]
                alert = bool(predicted.any())
                alerts[float(threshold)][0 if positive and alert else 1 if alert else 2 if positive else 3] += 1
            if number % 100 == 0:
                print(f"segmentation: evaluated {number}/{len(ids)}", flush=True)
    results = {}
    for threshold in thresholds:
        per_class = []
        for class_id, (tp, fp, fn) in enumerate(counts[float(threshold)]):
            tp, fp, fn = int(tp), int(fp), int(fn)
            per_class.append({"class_id": class_id, "tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn,
                              "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
                              "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None})
        defined = [row["iou"] for row in per_class if row["iou"] is not None]
        results[float(threshold)] = {"threshold": float(threshold), "per_class": per_class,
                                    "mean_iou": float(np.mean(defined)) if defined else None,
                                    "image_alerts": dict(zip(("tp", "fp", "fn", "tn"),
                                                             map(int, alerts[float(threshold)])))}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="ImageNet backbone weights or saved checkpoint")
    parser.add_argument("--validation-ids", type=Path, required=True)
    parser.add_argument("--validation-id-key", default="validation_tuning_ids")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=2000)
    parser.add_argument("--validation-count", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--fixed-threshold", type=float)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--save-predictions", action="store_true", help="Save full-resolution four-channel mask predictions")
    args = parser.parse_args()
    if args.output.exists() or not args.weights.is_file() or min(args.train_count, args.validation_count, args.epochs, args.batch, args.threads) < 1 or args.seed < 0:
        parser.error("Use existing weights, a new output and positive counts")
    if args.evaluate_only and (args.fixed_threshold is None or not 0 <= args.fixed_threshold <= 1):
        parser.error("Evaluation requires a fixed threshold between 0 and 1")
    if not args.evaluate_only and args.train_count < args.batch:
        parser.error("Training requires at least one full batch")
    if args.save_predictions and not args.evaluate_only:
        parser.error("Saving masks requires evaluation with a fixed threshold")
    if args.benchmark and args.device != "cpu":
        parser.error("The CPU benchmark requires --device cpu")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    train, validation = SeverstalDataset("train"), SeverstalDataset("validation")
    train_indices = np.random.default_rng(args.seed).permutation(len(train))[:args.train_count]
    validation_ids = json.loads(args.validation_ids.read_text(encoding="utf-8"))[args.validation_id_key][:args.validation_count]
    if not validation_ids or len(set(validation_ids)) != len(validation_ids) or not set(validation_ids) <= set(validation.ids):
        raise ValueError("Validation IDs must be unique members of the validation split")
    args.output.mkdir(parents=True)
    with start_run("deeplab-mobilenet-v3-large", phase="segmentation-comparison" if args.evaluate_only else "segmentation-training", seed=args.seed) as run:
        mlflow.log_params({"weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                           "manifest_sha256": hashlib.sha256((train.root / "split.json").read_bytes()).hexdigest(),
                           "image_size": f"{SIZE[0]}x{SIZE[1]}", "device": args.device, "threads": args.threads,
                           "batch": args.batch, "epochs": args.epochs, "train_count": len(train_indices),
                           "validation_count": len(validation_ids), "mode": "evaluation" if args.evaluate_only else "training",
                           "loss": "BCEWithLogits + soft Dice", "augmentation": "horizontal flip and brightness 0.9-1.1",
                           "optimizer": "AdamW", "backbone_lr": 0.0001, "classifier_lr": 0.001,
                           "weight_decay": 0.0001, "torch_version": torch.__version__,
                           "checkpoint_metric": "macro pixel IoU at 0.5 on tuning images"})
        model = build_model(None if args.evaluate_only else args.weights).to(device)
        training_seconds = None
        history = []
        best_epoch = None
        if args.evaluate_only:
            model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        else:
            samples = SegmentationSamples(train, train_indices, args.seed)
            generator = torch.Generator().manual_seed(args.seed)
            loader = DataLoader(samples, batch_size=args.batch, shuffle=True, num_workers=0, generator=generator, drop_last=True)
            optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 0.0001},
                                           {"params": model.classifier.parameters(), "lr": 0.001}], weight_decay=0.0001)
            best_score, best_state, best_epoch = -1.0, None, 0
            start = time.perf_counter()
            for epoch in range(args.epochs):
                samples.epoch = epoch
                model.train()
                losses = []
                for images, masks in loader:
                    images, masks = images.to(device), masks.to(device)
                    optimizer.zero_grad()
                    logits = model(images)["out"]
                    probabilities = torch.sigmoid(logits)
                    intersection = (probabilities * masks).sum(dim=(0, 2, 3))
                    dice = (2 * intersection + 1) / (probabilities.sum(dim=(0, 2, 3)) + masks.sum(dim=(0, 2, 3)) + 1)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, masks) + (1 - dice.mean())
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                evaluation = evaluate(model, validation, validation_ids, [0.5], device=device)[0.5]
                score = evaluation["mean_iou"]
                history.append({"epoch": epoch + 1, "training_loss": float(np.mean(losses)),
                                "tuning_mean_iou_05": score})
                mlflow.log_metrics({"training_loss": float(np.mean(losses)), "tuning_mean_iou_05": score}, step=epoch)
                print(f"segmentation epoch {epoch + 1}/{args.epochs}: tuning mean IoU={score:.5f}", flush=True)
                if score > best_score:
                    best_score, best_epoch = score, epoch + 1
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            training_seconds = time.perf_counter() - start
            model.load_state_dict(best_state)
            torch.save(best_state, args.output / "model.pt")
            mlflow.log_metrics({"training_seconds": training_seconds, "best_epoch": best_epoch})
            for class_id in range(4):
                mlflow.log_metrics({f"class_{class_id + 1}_positive_training_images_seen": int(samples.positive_images[class_id]),
                                    f"class_{class_id + 1}_positives_lost_after_resize": int(samples.lost_positive_images[class_id])})
        thresholds = [args.fixed_threshold] if args.evaluate_only else [0.2, 0.35, 0.5, 0.65, 0.8]
        prediction_archive = args.output / "predictions.zip" if args.save_predictions else None
        candidates = evaluate(model, validation, validation_ids, thresholds, prediction_archive, device=device)
        selected = max(candidates.values(), key=lambda value: value["mean_iou"])
        mlflow.log_metric("mean_iou", selected["mean_iou"])
        for row in selected["per_class"]:
            if row["iou"] is not None:
                mlflow.log_metric(f"class_{row['class_id'] + 1}_iou", row["iou"])
        if args.benchmark:
            timing_ids = validation_ids[:100]
            decoded = [cv2.imread(str(validation.root / "images" / image_id), cv2.IMREAD_GRAYSCALE)
                       for image_id in timing_ids]
            if any(image is None for image in decoded):
                raise ValueError("A benchmark image could not be decoded")
            def predict_decoded(image):
                with torch.inference_mode():
                    scores = torch.sigmoid(model(prepare_image(image).unsqueeze(0))["out"])[0].numpy()
                height, width = image.shape
                return np.stack([cv2.resize(score, (width, height), interpolation=cv2.INTER_LINEAR)
                                 >= selected["threshold"] for score in scores])
            cv2.setNumThreads(args.threads)
            with threadpool_limits(limits=args.threads):
                timing = benchmark_inference(predict_decoded, decoded, warmup=5)
            timing.update({"sample_ids": timing_ids, "threads": args.threads, "cpu": platform.processor(),
                           "boundary": "decoded grayscale image through resize, model and full-size masks; disk excluded"})
            (args.output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
            mlflow.log_metrics({f"benchmark_{key}": timing[key] for key in
                                ("mean_seconds", "median_seconds", "p95_seconds", "max_seconds")})
            mlflow.log_artifact(str(args.output / "timing.json"))
        result = {"run_id": run.info.run_id, "train_ids": [] if args.evaluate_only else [train.ids[i] for i in train_indices],
                  "validation_ids": validation_ids, "threshold_selection": "fixed" if args.evaluate_only else "tuning mean IoU",
                  "selected": selected, "candidates": list(candidates.values()), "training_seconds": training_seconds,
                  "best_epoch": best_epoch, "history": history,
                  "positive_images_seen": None if args.evaluate_only else samples.positive_images.tolist(),
                  "positives_lost_after_resize": None if args.evaluate_only else samples.lost_positive_images.tolist()}
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        mlflow.log_artifact(str(args.output / "results.json"))
        if prediction_archive is not None:
            mlflow.log_artifact(str(prediction_archive))
        if not args.evaluate_only:
            mlflow.log_artifact(str(args.output / "model.pt"), artifact_path="model")
        mlflow.log_artifact(__file__, artifact_path="source")
        print(f"segmentation: {selected}", flush=True)


if __name__ == "__main__":
    main()
