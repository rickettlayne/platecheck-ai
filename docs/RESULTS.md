# PlateCheck AI — first evaluation (December 1, 2026)

Model `resnet18-head-20261201-015523-d1d65828`: ImageNet ResNet-18 (IMAGENET1K_V1),
frozen features, linear 2-class head; Adam lr 0.001, batch 16, 20 epochs, seed 42.
Trained on the owner's Mac (Python 3.13.7, torch 2.8.0, torchvision 0.23.0, CPU).
Data manifest hash `d1d65828…` (`config/photos_v3.csv`, 53 photos: 22 acceptable,
31 appearance_review after the 30% cheese-melt relabel).

| Split | Acceptable | Review |
|---|---|---|
| Train | 13 | 19 |
| Validation | 5 | 6 |
| Test (untouched) | 4 | 6 |

Threshold on the acceptable score: **0.739**, chosen on validation (balanced accuracy)
and frozen before testing.

## Held-out test set (10 photos, 10 separate egg bites)

| | Predicted acceptable | Predicted review |
|---|---|---|
| **True acceptable** | 1 | 3 |
| **True review** | 0 | 6 |

- Accuracy **70%** vs **60%** for always predicting `appearance_review`.
- Review: precision 0.67, recall **1.00**, F1 0.80. Acceptable: precision 1.00, recall **0.25**, F1 0.40.
- The model is cautious: it caught every defect but sent 3 of 4 good egg bites to review.

## Supplementary 5-fold grouped cross-validation (all 53 photos)

- ROC AUC (acceptable score) **0.84**.
- At a 0.5 cut-off: acceptable recall 0.64 (14/22), review recall 0.87 (27/31).
- A fresh head is trained per fold; the saved model and test result are unchanged.

## Scale reading from the photo (48 photos with a recorded weight)

The app reads the weight from the scale display in the same photo
(`src/scale_display.py`). Compared with the weights recorded in `config/photos_v3.csv`:

| Outcome | Photos |
|---|---|
| Read correctly, filled in automatically ("g" mark seen) | 39 |
| Read correctly, unit needs confirming (007, 008, 017, 029) | 4 |
| Misread | 0 |
| Not read, weight typed instead (004, 013, 037, 038, 052) | 5 |

So 43 of 48 (90%) were read correctly and none were wrong; the user types the
other 5. The 5 photos with no recorded weight (012, 020, 031, 034, 036) also gave no
reading. The earlier upright-only reader got 25 right and 3 wrong on the same photos.
These are the same photos used to build the reader, so expect somewhat lower accuracy
on new photos; a fixed camera position would help most.

## Limitations

- Ten test photos is very few: one photo changes accuracy by 10 points.
- Labels come from one person's visual judgment of "30% melted"; close calls exist.
- No cooking-batch IDs were recorded, so the split is per egg bite, not per batch.
- All 12 no-cheese photos were taken in one session with the same lighting and angle.
- Scores are model confidence, not calibrated probabilities.
