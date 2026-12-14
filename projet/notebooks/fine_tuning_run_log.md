# Fine-tuning run log

## Run 1

### Runtime and data

- Platform: Kaggle GPU
- GPU: Tesla T4, 14.6 GiB VRAM
- Training images: 10,050
- Validation images: 1,252
- Locked test images: 1,266; not used in Run 1
- Data source: Severstal `train.csv` and `train_images`
- Training duration: up to 40 epochs

### Classification: defect vs. no defect

Best validation result:

```text
Average precision: 0.9852
```

The classifier is strong for the current binary task: deciding whether an image contains any defect. The best result occurred around epoch 11. The later early-stopping message does not mean the best model was lost; the notebook saves the best checkpoint separately.

### Four-channel segmentation

Best validation result:

```text
Mean IoU: 0.4721
```

Best per-class IoU was approximately:

| Class | IoU |
|---|---:|
| Class 1 | 0.376 |
| Class 2 | 0.270 |
| Class 3 | 0.615 |
| Class 4 | 0.627 |

The model learned classes 3 and 4 reasonably well, but classes 1 and 2 remain difficult. The weighted loss improved mean IoU substantially compared with the earlier approximately 0.094 result, but the model is not yet ready for precise production localization.

### YOLO detection

Final validation result:

```text
Precision: 0.559
Recall: 0.426
mAP50: 0.469
mAP50-95: 0.226
```

Per-class results:

| Class | mAP50 | mAP50-95 |
|---|---:|---:|
| Class 1 | 0.512 | 0.191 |
| Class 2 | 0.211 | 0.095 |
| Class 3 | 0.587 | 0.303 |
| Class 4 | 0.566 | 0.313 |

Detection is the weakest track. Recall is low, so the detector misses too many defects. Class 2 is especially unreliable, but it is also rare: the validation set contained only 31 class-2 instances.

### Run 1 conclusion

The pipeline is working and the binary classifier is already useful. The main opportunity is localization: segmentation needs better defect-pixel coverage, and detection needs higher recall. Class imbalance and the small size of some defects are the main priorities for the next experiment.

## Run 2 plan

Run 2 changes are designed to improve classes 1, 3, and 4 while leaving class 2 at its natural frequency. Class 2 will receive a dedicated experiment later so its effect can be measured separately.

### Data and sampling

- Add moderate oversampling for training images containing class 1 or class 4.
- Keep the validation split unchanged.
- Keep class 2 without special oversampling in this run.
- Use a balanced YOLO training list with repeated image paths.
- Balance the binary classifier between defective and non-defective images.

### Segmentation

- Increase resolution from `1024 x 160` to `1536 x 256`.
- Keep the four independent output channels.
- Add mask-preserving horizontal flips, small rotations, small scale changes, contrast variation, and noise.
- Continue using class-weighted BCE plus Dice loss.
- Train with a smaller GPU batch size of 2 to support the larger input.
- Continue reporting mean IoU and per-class IoU.

### Detection

- Replace YOLO11n with the larger pretrained YOLO11s model.
- Increase image size from 640 to 1024.
- Train for up to 100 epochs with patience 20.
- Train on the balanced image list.
- Continue saving validation plots and per-class metrics.

### What will determine success

Run 2 is successful if it improves localization without substantially reducing the binary classification AP. The main targets are:

- Higher segmentation mean IoU, especially for classes 1 and 4.
- Higher detection recall and mAP50-95.
- No regression in classes that already perform well.
- Better visual agreement between predicted masks/boxes and the ground-truth annotations.

Class 2 will be analyzed separately after Run 2, because its rarity makes its metric noisy and requires a targeted sampling strategy.
