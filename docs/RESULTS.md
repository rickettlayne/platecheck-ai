# PlateCheck AI — evaluation (December 1, 2026, second model)

Model `resnet18-head-20261201-031554-d1d65828`: ImageNet ResNet-18 (IMAGENET1K_V1),
frozen features, linear 2-class head; Adam lr 0.001, batch 16, 20 epochs, seed 42,
±10° rotation and ±30% brightness augmentation. Trained on the owner's Mac (Python
3.13.7, torch 2.8.0, torchvision 0.23.0, CPU). Data manifest hash `d1d65828…`
(`config/photos_v3.csv`, 53 photos: 22 acceptable, 31 appearance_review).

**What changed from the first model:** the first model trained on hand-made tight crops,
but the app showed it the whole photo unless the user dragged crop sliders, so real
good egg bites scored low (the owner's 59 g test bite scored 0.32). Now
`src/autocrop.py` finds the egg bite (warm, saturated blob; median overlap 0.95 with
the reviewed crops, found in all 53 photos) and the same crop is used for training,
evaluation and the app. The head trains on train + val, and the threshold comes from
5-fold grouped cross-validation over those 43 photos instead of 11 validation photos.

| Split | Acceptable | Review |
|---|---|---|
| Train | 13 | 19 |
| Validation | 5 | 6 |
| Test (untouched) | 4 | 6 |

Threshold on the acceptable score: the model chose **0.382** (first model: 0.739). After
testing, the owner set the pass mark to **0.30** in `config/appearance-standards.json`
(`pass_threshold`), trading some missed defects for fewer good egg bites sent to review.
The owner also raised the weight limit to **55–75 g**. Results are shown at both marks.

## Held-out test set (10 photos, 10 separate egg bites)

**At the owner's 0.30 pass mark (what the app uses):** accuracy **70%** vs 60% baseline;
4 of 4 good egg bites pass; 3 of 6 defects caught (egg_012, egg_024, egg_025 pass).

**At the model's own 0.382:**

| | Predicted acceptable | Predicted review |
|---|---|---|
| **True acceptable** | 4 | 0 |
| **True review** | 2 | 4 |

- Accuracy **80%** (first model 70%) vs **60%** for always predicting `appearance_review`.
- Acceptable: precision 0.67, recall **1.00** (first model 0.25). Review: precision 1.00,
  recall **0.67** (first model 1.00). F1 0.80 for both.
- The two misses (egg_012, egg_025) were relabeled review under the 30% melt rule; their
  cheese is close to the line.
- Caveat: this is the second time these 10 test photos were scored. The change was
  driven by the owner's own new photo and the crop mismatch, not by test results.

## Supplementary 5-fold grouped cross-validation (all 53 photos)

- ROC AUC (acceptable score) **0.91** (first model 0.84).
- At the owner's 0.30 pass mark: **19 of 22** good egg bites pass, **23 of 31** defects caught.
- At the model's 0.382: **16 of 22** good egg bites pass, **25 of 31** defects caught.
- At a 0.5 cut-off: acceptable recall 0.73 (16/22), review recall 0.87 (27/31).
- A fresh head is trained per fold; the saved model and test result are unchanged.

## Scale reading from the photo (48 photos with a recorded weight)

The app reads the weight from the scale display in the same photo
(`src/scale_display.py`). Compared with the weights recorded in `config/photos_v3.csv`:

| Outcome | Photos |
|---|---|
| Read correctly and filled in automatically | 46 |
| Misread | 0 |
| Not read, weight typed instead (004, 013) | 2 |

So 46 of 48 (96%) were read correctly and none were wrong; the user types the
other 2. An earlier version missed egg_038 (77 g) because a cool shadow at the photo's
edge was bigger than the display's glow; the reader now tries the few largest glows. The earlier upright-only reader got 25 right and 3 wrong on the same photos.
These are the same photos used to build the reader, so expect somewhat lower accuracy
on new photos; a fixed camera position would help most.

## Limitations

- Ten test photos is very few: one photo changes accuracy by 10 points.
- Labels come from one person's visual judgment of "30% melted"; close calls exist.
- No cooking-batch IDs were recorded, so the split is per egg bite, not per batch.
- All 12 no-cheese photos were taken in one session with the same lighting and angle.
- Scores are model confidence, not calibrated probabilities.
