# 16-Class Image Classification with a Custom MobileNet-Style CNN

Assignment 2 for CSCD 618 / DSCD 604. A MobileNetV1-style convolutional network is built and trained from scratch (no pretrained weights, no transfer learning) to classify images into 16 object categories, staying under a 4.0M trainable-parameter budget.

## Task

- **Classes (16):** airplane, bear, bicycle, bird, boat, bottle, car, cat, chair, clock, dog, elephant, keyboard, knife, oven, truck
- **Data:** 400 training images per class (5,120 train / 1,280 validation after an 80/20 split), 1,600 unlabelled test images
- **Source:** Kaggle competition `cscd-618-dscd-604-assignment-2`

## Model

A custom MobileNetV1-style architecture built from depthwise separable convolution blocks (depthwise 3x3 conv → BatchNorm → ReLU → pointwise 1x1 conv → BatchNorm → ReLU), following the standard MobileNet filter schedule (32 → 64 → 128 → 256 → 512 x5 → 1024).

- **Trainable parameters:** ~3.25M (under the 4.0M limit)
- **Input size:** 224x224x3
- **Head:** Global average pooling → Dropout(0.3) → Dense(16, softmax)

## Training

| Technique | Setting |
|---|---|
| Optimizer | Adam, initial LR 1e-3 |
| LR schedule | Cosine annealing with warm restarts, 3 cycles (boundaries at epochs 15, 45, 100) |
| Loss | Categorical cross-entropy with label smoothing (0.1) |
| Regularisation | Mixup (α=0.2) + image augmentation (rotation, shift, shear, zoom, flip, brightness/channel jitter) + dropout (0.3) |
| Epochs | 100 |

A snapshot is saved at the end of each cosine cycle (`snapshot_epoch_015.keras`, `snapshot_epoch_045.keras`, `snapshot_epoch_100.keras`), and the best model by validation accuracy is saved separately (`model_checkpoint.keras`).

## Results

- **Best validation accuracy:** 0.8313 (epoch 93)
- **Final validation accuracy:** 0.8281
- Per-cycle validation accuracy: epoch 15 → 0.5813, epoch 45 → 0.7750, epoch 100 → 0.8281

## Inference: snapshot ensemble + TTA

Test predictions average softmax outputs across two axes:
1. **Ensemble** — the best checkpoint plus the epoch 45 and epoch 100 snapshots (the weak epoch-15 snapshot is excluded).
2. **Test-time augmentation** — each test image is predicted as-is and horizontally flipped.

This gives 6 averaged prediction passes per test image.

## Repository contents

| File | Description |
|---|---|
| `22424586_assignment2.ipynb` | Full notebook: data loading, model, training, evaluation, inference |
| `model_checkpoint.keras` | Best model by validation accuracy |
| `snapshot_epoch_015.keras` / `_045` / `_100` | Cosine-cycle-end snapshots used in the ensemble |
| `submission.csv` | Final Kaggle submission (`Id`, `Prediction`) |

Model files are tracked with [Git LFS](https://git-lfs.com/). Run `git lfs install` before cloning, or `git lfs pull` afterward, to fetch the actual `.keras` files instead of pointer stubs.

## Requirements

- Python, TensorFlow/Keras 2.20
- numpy, pandas, scikit-learn, matplotlib
