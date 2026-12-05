# PlateCheck AI study guide

December 1, 2026 · Rickett Layne. Live copy: https://claude.ai/artifact/ARSW3GCzaZL8ffpyNT8Zaz

## The project in one minute

PlateCheck AI checks one egg bite from one photo and answers PASS or REVIEW. It runs two checks. A deep learning model judges appearance (is the cheese there and melted enough). A rule checks weight (55 to 75 g, target 60).

- **Problem:** on a busy line, portions drift (food cost) and presentation drifts (missing or unmelted cheese). Without a tool, the check is by eye.
- **Standard from the owner:** 55 to 75 g, and cheese on top at least about 30% melted. Partly melted cheese is fine.
- **How it works:** snap the egg bite on the scale. The app finds and crops the egg bite, scores its appearance with a ResNet-18, reads the grams off the scale display in the same photo, and combines both into PASS, REVIEW (with reasons) or NOT READY.
- **Results:** 70% accuracy on 10 untouched test photos at the owner's 0.30 pass mark (60% baseline). All 4 good egg bites pass, 3 of 6 defects caught. Cross-validation over all 53 photos: AUC 0.91. The scale reader got 46 of 48 weights right and none wrong.
- **One sentence to remember:** "The model was the easy part; the data and the standard were the real work."

Blurb for the forum post: *PlateCheck AI is a student proof of concept for Kitchens + Kocktails that checks an egg bite's appearance and portion weight from a single photo. A frozen ResNet-18 with a small trained head scores the cheese against the owner's standard, and a custom display reader takes the grams from the scale in the same shot. On untouched test photos every good egg bite passed, and cross-validation gave an AUC of 0.91.*

## The AI used

The core is **transfer learning**: a network already trained on millions of images turns each photo into numbers, and only a tiny layer on top is trained on the 53 egg-bite photos.

1. **Automatic crop** (`src/autocrop.py`). Not deep learning. It converts the photo to HSV colour, keeps warm, saturated pixels (the egg bite and cheese), and takes the largest blob plus a margin. The cut-off adapts to each photo (the larger of 0.28 and the median saturation plus 0.22). It found the egg bite in all 53 photos, with a median overlap (IoU) of 0.95 against crops reviewed by hand. Why it matters: the scale display never reaches the model, and the same crop is used in training and in the app.
2. **Preprocessing.** Fix phone rotation (EXIF), resize to 224 × 224, normalize with ImageNet's mean and standard deviation, because that is what the network was trained on.
3. **ResNet-18 backbone, frozen.** An 18-layer convolutional network from He et al. (2016), pretrained on ImageNet (1.2 million images, 1,000 classes). Convolution layers learn edges, then textures, then parts. "Residual" means each block adds its input back to its output (skip connections), which lets deep networks train. We remove its last layer and keep the 512 numbers before it (the feature vector). **Frozen** means its weights never change (`requires_grad = False`). With 53 photos, training all 11 million weights would just memorize them.
4. **The trained head.** One linear layer, 512 inputs to 2 outputs (acceptable, needs review). That is 1,026 weights. Loss is class-weighted cross-entropy, so the larger "review" class does not dominate. Optimizer Adam, learning rate 0.001, batch 16, 20 epochs, seed 42. Augmentation: random ±10° rotation and ±30% brightness, so the head sees small variations.
5. **Softmax score.** Softmax turns the 2 outputs into numbers that add up to 1. The app's "appearance score" is the acceptable probability. It is model confidence, not a calibrated probability.
6. **Threshold (pass mark).** A score at or above the pass mark is Acceptable. The model chose 0.382 by 5-fold grouped cross-validation on the 43 train + validation photos. After testing, the owner set **0.30** in `config/appearance-standards.json`, so fewer good egg bites are held up.
7. **Likely cause** (`src/explain.py`). The model only knows good versus review, not why. To give a hint, the app compares the photo's 512 features with every train + validation photo by cosine similarity (the angle between vectors) and reports what the closest flagged photos were flagged for: missing cheese or cheese not melted enough. It is a nearest-neighbour hint, not a diagnosis. It matched the right cause for 31 of 31 flagged photos (leave-one-out).
8. **Scale reader** (`src/scale_display.py`). Classic computer vision, not deep learning. It finds the blue-lit display, tries the 4 largest glows and all 4 rotations, and decodes seven-segment digits by checking which segments are lit, with a vote. The small lit mark under the digits is the unit "g", not a decimal point. 46 of 48 right, 0 wrong; 2 not read, so the user types them. On a Mac, Apple Vision text recognition is a fallback.
9. **Decision** (`src/decision.py`). PASS only when appearance is acceptable AND weight is 55 to 75 g. Anything else is REVIEW with reasons. If the model or standards are missing, NOT READY, never a guessed PASS.

Why not train from scratch or fine-tune everything? Too few photos. Freezing keeps the model from overfitting, trains in about a minute on a Mac CPU, and is the standard approach for small datasets (PyTorch transfer-learning tutorial).

## Data and labeling

The dataset is 53 real egg-bite photos taken on the kitchen scale: 22 acceptable and 31 needs review. The photos stay on your Mac and are never uploaded to GitHub; `config/photos_v3.csv` lists each file, its label, weight and split.

1. **First 41 photos.** Only 5 were defects, too few to learn from.
2. **12 more photos with no cheese**, taken on purpose, raising review examples.
3. **A written rule.** Unmelted cheese had been labeled both ways. The owner set the rule: cheese at least about 30% melted is acceptable; missing or less melted is review. 16 photos were relabeled, and each change is logged in the CSV.
4. **Split by egg bite.** 32 train, 11 validation, 10 test. Photos of the same egg bite, or identical images (same file hash), never land in two splits; a test checks this. This is called a **grouped split** and it stops leakage.
5. **The test set is held out.** The 10 test photos are never used for training or for choosing the pass mark.

**Pitfalls to mention:**

- **Small data.** 10 test photos means each photo is 10 points of accuracy.
- **One labeler.** "30% melted" is a judgment call; egg_012 and egg_025 are close to the line.
- **Lighting bias.** All 12 no-cheese photos were shot in one session with the same light and angle, so the model could partly learn the session rather than the cheese.
- **No batch IDs.** Splits are per egg bite, not per cooking batch.
- **Leakage from the scale.** The display shows the weight in every photo; the auto-crop keeps it out of the model.
- **Test reuse.** The 10 test photos were scored by both models. The second model was driven by a crop mismatch found in the app, not by test results, but it is still worth stating.

## Metrics, with this project's numbers

The headline is 70% test accuracy at the owner's 0.30 pass mark, against a 60% baseline, with AUC 0.91 in cross-validation. Treat "acceptable" as the positive class unless you say otherwise.

**Confusion matrix, 10 test photos, pass mark 0.30** (rows are the truth, columns the prediction):

| | Predicted acceptable | Predicted review |
| --- | --- | --- |
| True acceptable (4) | 4 | 0 |
| True review (6) | 3 | 3 |

The 3 defects that slipped through are egg_012, egg_024 and egg_025, all borderline cheese. At the model's own 0.382, one more is caught: 4 and 0, then 2 and 4.

| Metric | Plain meaning | Formula | At 0.30 | At 0.382 |
| --- | --- | --- | --- | --- |
| Accuracy | Share of photos judged right | correct ÷ all | 7/10 = 70% | 8/10 = 80% |
| Baseline | Always say the most common class (review) | 6 ÷ 10 | 60% | 60% |
| Recall, acceptable | Of good egg bites, how many pass | 4 ÷ 4 | 100% | 100% |
| Recall, review | Of defects, how many were caught | caught ÷ 6 | 50% | 67% |
| Precision, acceptable | Of photos passed, how many were really good | 4 ÷ passed | 4/7 = 57% | 4/6 = 67% |
| Precision, review | Of photos flagged, how many were really defects | 3 ÷ 3 | 100% | 100% |
| F1 | Balance of precision and recall (harmonic mean) | 2PR ÷ (P + R) | 0.73 acc / 0.67 rev | 0.80 / 0.80 |

**Why a baseline?** Accuracy alone can fool you. With 6 of 10 test photos in review, a model that always says review scores 60% while catching nothing useful. Ours must beat that.

**Precision versus recall trade-off.** Lowering the pass mark from 0.382 to 0.30 passes more egg bites. Good ones are never held up (acceptable recall stays 100%), but one more defect slips (review recall falls from 67% to 50%). This is a business choice the owner made, and it is one number in a config file.

**Cross-validation (supplementary).** The 53 photos are split into 5 groups (folds), keeping each egg bite in one fold. A fresh head trains on 4 folds and scores the 5th, five times, so every photo is scored by a model that never saw it. At 0.30: 19 of 22 good pass, 23 of 31 defects caught. At 0.382: 16 of 22 and 25 of 31. The first model's AUC was 0.84.

**ROC AUC = 0.91.** The ROC curve plots good-passed against defects-passed at every possible pass mark. The area under it (AUC) is the chance that a random good egg bite scores higher than a random defect: 91%. 0.5 is coin-flipping, 1.0 is perfect. It does not depend on the pass mark.

**Scale reader.** 46 of 48 weights read right (96%), 0 wrong, 2 left for typing. These are the photos the reader was built on, so new photos may do somewhat worse.

## Code tour

The app is `app.py` (Streamlit); everything it calls lives in `src/`, and the owner's settings live in `config/`.

| File | What it does | Key names to know |
| --- | --- | --- |
| `app.py` | Main page: upload photo, auto-crop, read weight, Check Egg Bite, show badge and reasons, save the check | `read_scale()`, `verdict_badge` |
| `pages/1_Evaluation.py` | Evaluation page: model date, pass mark, test metrics, confusion matrix, cross-validation, saved checks | `confusion_html` |
| `src/autocrop.py` | Finds the egg bite by warm colour and crops to it | `find_egg_bite`, `food_mask` |
| `src/dataset.py` | Reads the photo list, makes grouped splits, applies the crop and transforms | `model_crop`, `load_crops` |
| `src/model.py` | Loads ResNet-18 + head, scores a photo, applies the pass mark | `AppearanceModel`, `owner_pass_threshold` |
| `src/train.py` | Extracts features, trains the head, picks the threshold by cross-validation, saves `models/` | `fit_head`, `cv_threshold` |
| `src/evaluate.py` | Scores the 10 test photos once, writes metrics and plots | `results/evaluation/metrics.json` |
| `src/crossval.py` | 5-fold grouped cross-validation over all 53 photos | `results/evaluation/crossval.json` |
| `src/explain.py` | Likely cause from the most similar flagged photos | `likely_cause`, `band`, `models/references.json` |
| `src/scale_display.py` | Seven-segment reader for the scale display | `read_scale_grams` |
| `src/photo_weight.py` | Tries the readers in order, with Apple Vision as a Mac fallback | `read_weight_candidates` |
| `src/weight_check.py` | 55 to 75 g range check | `config/weight-standards.json` |
| `src/decision.py` | Combines both checks into PASS / REVIEW / NOT READY with reasons | |
| `src/records.py` | Appends each check to `results/predictions.csv` | `FIELDS` |
| `src/ui.py` | Kitchens + Kocktails look, sidebar, badge, phone QR code | `sidebar`, `phone_link` |
| `src/phone.py` | Finds the Mac's Wi-Fi address and draws the QR code | `network_url`, `qr_png` |
| `scripts/start.py` | Starts the app and prints the QR code in Terminal | |
| `tests/` | 46 automated tests (3 need the photos) | |

**The flow of one check:** photo → `find_egg_bite` crops it → `AppearanceModel.predict` gives the score → compare with 0.30 → `read_weight_candidates` gives grams → weight check → `decision` → badge on screen, row in `predictions.csv`.

**Commands to know:**

- Run the app: `.venv/bin/python -m streamlit run app.py`, or `.venv/bin/python scripts/start.py` for the phone QR code.
- Retrain: `python -m src.train`, then `python -m src.evaluate`, `python -m src.crossval`, `python -m src.explain`.
- Tests: `python -m unittest discover -s tests`.
- Change the pass mark: edit `pass_threshold` in `config/appearance-standards.json`. Change the weight range: `config/weight-standards.json`.

## Speaking notes for every slide

Aim for about one minute a slide (13 slides, 12 to 14 minutes with the demo). Each slide's full script is in its speaker notes; these are the points to hit.

1. **Cover.** Name, course, instructor. Two questions about an egg bite: does it look right, does it weigh right. A student proof of concept for Kitchens + Kocktails, not a deployed system.
2. **Problem and motivation.** Uneven portions cost money; uneven presentation changes the product; without a tool, the only check is a rushed look by eye with nothing to measure against. The owner's standard: 60 g target, 55 to 75 g, cheese at least about 30% melted.
3. **The solution.** One photo, two tests, one answer. Test A is appearance (deep learning); Test B is weight (a rule). PASS needs both; REVIEW if either fails. NOT READY instead of guessing.
4. **The data.** 53 real photos, 22 acceptable and 31 review. 12 no-cheese photos added because there were only 5 defects. Relabeled to the 30% rule. Grouped split 32 / 11 / 10.
5. **Architecture.** Too few photos to train from scratch, so transfer learning. Frozen ResNet-18 gives 512 features (frozen = its learned weights are locked and never change); only a 512 → 2 linear head is trained. Threshold from cross-validation (0.38); owner set 0.30. Trains in about a minute.
6. **Walkthrough (live demo).** Mention the phone QR code in the sidebar. Upload a photo: auto-crop, weight fills in from the scale, Check Egg Bite, big check or X, plain-language reason. Demo photos: egg_039 (73 g, PASS), egg_038 (77 g, REVIEW for weight), egg_050 (64 g, REVIEW for missing cheese), egg_053 (50 g, fails both).
7. **Results.** 70% on 10 untouched photos vs 60% baseline. All 4 good pass, 3 of 6 defects caught. At the model's 0.38 it would be 80%. One photo is 10 points, so it is a signal, not proof.
8. **Cross-validation.** AUC 0.91 over all 53 photos: pick one good and one bad egg bite at random, and 91% of the time the good one scores higher. 19 of 22 good pass, 23 of 31 defects caught at 0.30.
9. **Challenges.** Too few defects (another batch had to be cooked to test with), a fuzzy standard, the scale display leaking the answer, reading the scale ("g" looks like a decimal point), crop mismatch, tiny test set, lighting, environment.
10. **Solutions.** More defect photos, a written rule, automatic crop, leak-proof splits, display reader that turns the display 4 ways with NumPy's rot90 (46 of 48, 0 wrong), training on the Mac with 46 tests.
11. **Future enhancements.** Hundreds more photos across shifts, batch IDs, fine-tune top layers, pick the threshold from real costs. Fixed camera over the pass, several items, more menu items, shift reports.
12. **References.** Libraries and tools only: PyTorch, torchvision, scikit-learn, Streamlit and others; AI coding assistants used; code on GitHub.
13. **Course reflection.** Learned: combining computer vision with other kinds of AI in one system opens up nearly unlimited opportunities. Surprised: how easy it was to build with Claude when you know where you want to go, planning an idea all the way to execution while allowing changes. Next: train PlateCheck on more food products, with a better camera and a connected scale that sends the weight automatically; also a RAG system for biblical content, a free website of vetted, foundational teaching material. Thank the class, take questions.

## Likely instructor questions

**Why transfer learning instead of training a CNN from scratch?** 53 photos is far too few for 11 million weights; the network would memorize them. ImageNet features already capture colour, texture and shape, so a linear head is enough.

**Why freeze the backbone instead of fine-tuning?** Fewer trainable weights (1,026) means less overfitting and fast CPU training. Fine-tuning the top layers is a future step once there are more photos.

**Why ResNet-18 and not a bigger model?** It is small, fast on a CPU, well understood, and with so little data a bigger backbone would not clearly help. Comparing newer backbones is future work.

**What does the score mean?** The softmax probability of "acceptable". It is confidence, not a guarantee, and not calibrated.

**How did you choose the threshold?** 5-fold grouped cross-validation on the train + validation photos chose 0.382. The owner then chose 0.30 after testing, trading some missed defects for fewer good egg bites held up. The test set was never used to choose it.

**Isn't 70% low?** It beats the 60% baseline, passes every good egg bite and catches the clear defects; misses are borderline cheese. With 10 test photos, each photo is 10 points, so cross-validation (AUC 0.91) is the steadier number.

**How do you know the model isn't reading the scale or the background?** The auto-crop removes the scale display before the model sees the photo, and splits are grouped so one egg bite never appears in both training and test. The no-cheese photos sharing one lighting session is a known risk I named.

**What is data leakage and how did you prevent it?** Information from the test set reaching training. Prevented with grouped splits by egg bite and file hash (tested in code), a frozen threshold, and the scale display cropped out.

**How does the app know why an egg bite failed?** It doesn't, from the model. It finds the most similar flagged training photos by cosine similarity of features and reports their cause. A hint, not a diagnosis.

**Is the weight reading deep learning?** No. It is classic computer vision: find the lit display, try rotations, decode seven-segment digits. Weight is a rule, not something to learn.

**What would you do with more time?** More photos across shifts and lighting, batch IDs, fine-tuning, a fixed camera, a threshold set by the cost of each mistake, and a fresh untouched test set.

**What did you use AI assistants for?** Coding help (Codex, Claude). The decisions, photos, labels and standard came from me and the owner, and every result was checked with tests and held-out data.

**What happens if the model file is missing?** NOT READY, never a guessed PASS.
